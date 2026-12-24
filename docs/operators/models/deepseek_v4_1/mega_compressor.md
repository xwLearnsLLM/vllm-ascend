# mega_compressor

DeepSeek V4.1 C2 压缩与 QLI 索引前处理融合算子：单次调用完成 QW 后处理、Compressor 压缩与归一化、Index K 与 long KV 的 RoPE 及缓存写回。

**支持模型：**
- DeepseekV4.1-flash

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Atlas A2 系列产品 | √ |
| Atlas A3 系列产品 | √ |
| Ascend950 系列 | × |

## 接口

```python
from flashinfer.deepseek_v4_1 import mega_compressor

q, q_descale, weights = mega_compressor(
    x,
    qr,
    wq_b_nz,
    wq_b_scale,
    w_w,
    rope_sin,
    rope_cos,
    wkv,
    wgate,
    state_cache,
    norm_weight,
    w_k,
    norm_weight_k,
    cache_index,
    index_kv_cache,
    index_kv_descale_cache,
    long_kv_cache,
    state_block_table,
    cu_seqlens=None,
    seqused=None,
    start_pos=None,
    ape=None,
    cmp_ratio=2,
    coff=1,
    cache_mode=2,
    grad_enabled=False,
    softmax_scale=128 ** -0.5,
    norm_eps=1e-6,
    *,
    backend=None,
    kernel_id=None,
)
```

## 功能说明

### 计算公式

以下公式按逻辑形状描述。$b(\cdot)$ 表示对应中间结果逐元素的 BF16 物化，$\odot$ 表示逐元素乘法；ND/NZ 仅改变物理存储，不改变数学关系。令 $\rho(\cdot)$ 表示保留前部元素、仅对最后 $DR$ 维按相邻奇偶对执行 RoPE。

**Query 与头权重。** 对 `qr` 逐 token 动态量化，得到 INT8 矩阵 $A$ 和每行的反量化系数 $s_a$。$W_q$ 为 `wq_b_nz` 的逻辑矩阵，$s_w$ 为 `wq_b_scale`，两组系数分别按行和列广播：

$$
Q_0=\operatorname{reshape}_{T,NH,D}\left(
b\left((A W_q)\odot(s_a s_w^T)\right)\right),\qquad
(q,q_{\mathrm{descale}})=\operatorname{Quant}_Q(b(\rho(Q_0)))
$$

$$
\mathrm{weights}=\operatorname{FP32}\left(b(XW_w^T)\right)
\cdot\frac{\mathrm{softmax\_scale}}{\sqrt{NH}}
$$

`Quant_Q` 对每个 token 的每个头独立量化：Q 的反量化系数为该头绝对值最大值除以 $Q_{\max}$，下限为 $2^{-24}$，存为 FP16；Q 除以该系数后取整并截断到 $[-Q_{\max},Q_{\max}]$。`weights` 是缩放后的投影结果，算子内不对它做 Softmax。

**压缩与归一化。** 令 $V=XW_{kv}^T$、$G=XW_{gate}^T+APE$，位置偏置按逻辑位置模 $CR$ 选取，缺省为零。每组 $CR$ 个 token，可从 `state_cache` 补齐历史行。令 $I_t$ 为在 token $t$ 处完成的压缩组，按通道池化：

$$
P_{t,d}=\sum_{i\in I_t}\frac{\exp(G_{i,d})}{\sum_{j\in I_t}\exp(G_{j,d})}V_{i,d},
\qquad
\operatorname{RMS}(z,\gamma,\epsilon)=
\frac{z\odot\gamma}{\sqrt{\operatorname{mean}_{d}(z_d^2)+\epsilon}}
$$

$$
L_t=b\left(\operatorname{RMS}(b(P_t),\mathrm{norm\_weight},10^{-6})\right)
$$

$L$ 为内部 `latent[T,DC]`。池化结果先舍入到 BF16，再按完整 $DC$ 维计算均方值。未完成压缩组和 padding 对应的行置零。

**索引 K 与 long KV。** K 投影读取未旋转的 $L$，按 $D$ 维归一化后执行 RoPE 和逐行 INT8 量化。long KV 单独对 $L$ 的副本执行 RoPE：

$$
K_0=b\left(\operatorname{RMS}(b(LW_k^T),\mathrm{norm\_weight\_k},\mathrm{norm\_eps})\right)
$$

$$
(K_8,s_K)=\operatorname{Quant}_K(\rho(K_0)),\qquad
K_{\mathrm{long}}=b(\rho(L))
$$

对 `cache_index[t] = [p, s]` 的有效行，分别将 $K_8[t]$、$s_K[t]$ 和 $K_{\mathrm{long}}[t]$ 写入三个目标缓存的同一物理槽 $(p,s)$。`[-1, -1]` 同时跳过这三次写入，不影响 Q、头权重或压缩状态的计算。

**伪代码如下：**

```text
def mega_compressor(x, qr, wq_b_nz, wq_b_scale, w_w, rope_sin, rope_cos,
                    wkv, wgate, state_cache, norm_weight, w_k, norm_weight_k,
                    cache_index, index_kv_cache, index_kv_descale_cache,
                    long_kv_cache, state_block_table, cu_seqlens=None,
                    seqused=None, start_pos=None, ape=None, cmp_ratio=2,
                    coff=1, cache_mode=2, grad_enabled=False,
                    softmax_scale=128 ** -0.5, norm_eps=1e-6, *,
                    backend=None, kernel_id=None):
    A, s_a = quant_qr_per_token(qr)
    Q_0 = b((A @ wq_b) * (s_a @ wq_b_scale[None, :]))
    q, q_descale = quant_q(b(rope_tail(Q_0, rope_sin, rope_cos)))
    weights = fp32(b(x @ w_w.T)) * softmax_scale / sqrt(NH)
    V = x @ wkv.T
    G = x @ wgate.T + ape
    P = grouped_softmax_pool(V, G, state_cache, state_block_table)
    L = b(rmsnorm(b(P), norm_weight, 1e-6))
    K_0 = b(rmsnorm(b(L @ w_k.T), norm_weight_k, norm_eps))
    K_8, s_K = quant_k(rope_tail(K_0, rope_sin, rope_cos))
    K_long = b(rope_tail(L, rope_sin, rope_cos))
    write_caches(cache_index, K_8, s_K, K_long)
    return q, q_descale, weights
```

## 符号与常量

| 符号 | 含义 | 取值 |
| --- | --- | --- |
| `T` | 输入 token 总数（含 padding） | `1 ≤ T ≤ 1048576`；`T=0` 时返回空输出 |
| `B` | 请求数 | `1 ≤ B ≤ 4096` |
| `H` | hidden size | 常量 `5120` |
| `R` | `qr` 与 `wq_b_nz` 的输入宽度 | 常量 `1280` |
| `U` | `wq_b_nz` 输出宽度 | 常量 `4096` |
| `NH` | 索引头数 | 常量 `32` |
| `D` | 每头维度 | `U/NH = 128` |
| `DC` | 压缩维度 | 常量 `512` |
| `DR` | RoPE 维度 | 常量 `64` |
| `CR` | 压缩组大小 `cmp_ratio` | 常量 `2` |
| `NSTATE` | `state_cache` 每槽宽度 | `2*DC = 1024` |
| `N` | `state_cache` 物理块数 | `N ≥ B` |
| `BS` | `state_cache` 每块槽位数 | `2 ≤ BS ≤ 1024` |
| `P` | 目标 KV 缓存物理块数 | 正整数 |
| `S` | 目标 KV 缓存每块槽位数 | 正整数 |
| `CI` | `cache_index` 每行条目数 | 常量 `2` |
| `$Q_{\max}$` | INT8 量化上限 | 常量 `127` |

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `x` | `[T, H]` | bfloat16 | ND | Compressor 和头权重投影共用的隐藏状态 |
| `qr` | `[T, R]` | bfloat16 | ND | 低秩 Query，算子内逐行量化 |
| `wq_b_nz` | `[R, U]`（逻辑） | int8 | FRACTAL_NZ | 预量化 Query 投影权重 |
| `wq_b_scale` | `[U]` | float32 | ND | 与 `wq_b_nz` 配套的逐输出通道反量化系数 |
| `w_w` | `[NH, H]` | bfloat16 | ND | 各索引头的权重投影矩阵 |
| `rope_sin` | `[T, DR]` | float32 | ND | 交错 RoPE 正弦表 |
| `rope_cos` | `[T, DR]` | float32 | ND | 交错 RoPE 余弦表 |
| `wkv` | `[DC, H]` | bfloat16 | ND | 压缩 KV 投影权重 |
| `wgate` | `[DC, H]` | bfloat16 | ND | 压缩 Gate 投影权重 |
| `state_cache` | `[N, BS, NSTATE]` | float32 | ND / strided | 前后各 `DC` 列保存 KV 和 Gate；原地更新 |
| `norm_weight` | `[DC]` | bfloat16 | ND | 压缩后整行 RMSNorm 权重 |
| `w_k` | `[D, DC]` | bfloat16 | ND | 未旋转 latent 到索引 K 的投影权重 |
| `norm_weight_k` | `[D]` | bfloat16 / float32 | ND | K 投影后的 RMSNorm 权重 |
| `cache_index` | `[T, CI]` | int32 | ND | 每行给出 `[物理块号, 块内槽号]`，`[-1,-1]` 跳写 |
| `index_kv_cache` | `[P, S, D]` 或 `[P, S, 1, D]` | int8 | ND / strided | 量化后的索引 K，原地更新 |
| `index_kv_descale_cache` | `[P, S, 1]` 或 `[P, S, 1, 1]` | float16 | ND / strided | 每个索引 K 的反量化系数，原地更新 |
| `long_kv_cache` | `[P, S, DC]` 或 `[P, S, 1, DC]` | bfloat16 | ND / strided | 前 `DC-DR` 维保留 latent，后 `DR` 维执行 RoPE；原地更新 |
| `state_block_table` | `[B]` | int32 | ND | 每个请求对应的环形状态物理块号，`0` 有效，块号不得重复 |
| `cu_seqlens` | `[B+1]`（可选，默认 `None`） | int32 | ND | 非空 TH 必传，首项 `0`、末项 `T`，单调不减 |
| `seqused` | `[B]`（可选，默认 `None`） | int32 | ND | 每个请求参与压缩的有效长度，默认取相邻累计长度之差 |
| `start_pos` | `[B]`（可选，默认 `None`） | int32 | ND | 各请求的非负逻辑起始位置，默认 `0` |
| `ape` | `[CR, DC]`（可选，默认 `None`） | float32 | ND | 压缩组内位置偏置 |

### 输出

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `q` | `[T, NH, D]` | int8 | ND | 旋转并逐头量化的 Query |
| `q_descale` | `[T, NH]` | float16 | ND | 每个 token、每个头的 Query 反量化系数 |
| `weights` | `[T, NH]` | float32 | ND | 缩放后的索引头权重 |

### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `cmp_ratio` | int64 | `2` | 仅支持 `2` |
| `coff` | int64 | `1` | 仅支持 `1` |
| `cache_mode` | int64 | `2` | 仅支持 `2`（环形缓存） |
| `grad_enabled` | bool | `False` | 仅支持 `False` |
| `softmax_scale` | float64 | `128 ** -0.5` | 非有限值或超出 float32 范围报错 |
| `norm_eps` | float64 | `1e-6` | 正数且可表示为有限 float32 |
| `backend` | str | `None` | 仅限关键字；指定执行后端 |
| `kernel_id` | str | `None` | 仅限关键字；指定完整 Kernel ID |

## 约束说明

- 所有张量必须位于同一 NPU；除 `state_cache` 与三个目标缓存允许块/槽步长视图外，其余输入必须连续且使用物理 ND 格式。
- `x` 必须为 `[T, H]`、数据类型 bfloat16；其余非缓存张量的形状和 dtype 必须与上表一致，所有参数张量不得为空。
- `cmp_ratio=2`、`coff=1`、`cache_mode=2`、`grad_enabled=False`；`softmax_scale` 与 `norm_eps` 必须为可表示为有限 float32 的数，且 `norm_eps > 0`。
- 非空调用要求 `1 ≤ B ≤ 4096`、`1 ≤ T ≤ 1048576`；`T=0` 时 Python 入口返回首维为 `0` 的三个空 Tensor，不启动 kernel，也不更新缓存。
- `state_cache` 必须为 `[N, BS, NSTATE]`、float32，`N ≥ B`，`2 ≤ BS ≤ 1024`，`stride(1..2) == (NSTATE, 1)` 且 `stride(0) ≥ BS*NSTATE`，各块不重叠。
- `cu_seqlens` 必须为 `[B+1]`、int32，从 `0` 单调递增到 `T`；`seqused`、`start_pos` 提供时必须为 `[B]`、int32 且非负。
- `wq_b_nz` 必须携带物理 FRACTAL_NZ 布局；其余缓存以外的张量按 ND 读取。
- 三个目标缓存的 `P`、`S` 必须一致，允许使用不同的块和槽步长，末轴连续且各槽不能重叠；`cache_index` 中有效的 `[p, s]` 必须落在 `[0, P) × [0, S)` 内，`[-1, -1]` 表示跳过写回。
- `state_block_table` 必须为 `[B]`、int32；每个请求应分配 `[0, N)` 内的独立状态块。
