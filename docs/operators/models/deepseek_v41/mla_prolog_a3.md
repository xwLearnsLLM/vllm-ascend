# MlaProlog

MLA prolog 融合算子。一次 launch 完成 Q/KV 双投影、双 RMSNorm、Q 侧动态
INT8 量化、INT8 GEMM、partial RoPE，并把 KV 行原地 scatter 到分页 `kv_cache`。

**支持模型：**
- DeepseekV41-flash

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Atlas A2 系列产品 | √ |
| Atlas A3 系列产品 | √ |
| Ascend950 系列 | × |

## 接口

```python
from flashinfer.deepseek_v41 import mla_prolog_a3

q_out, qr_out = mla_prolog_a3(
    x, w_qa, w_qb, w_kv,
    norm_weight_qa, norm_weight_kv,
    rope_sin, rope_cos, cache_index, kv_cache,
    q_out=None, qr_out=None,
    *,
    rms_norm_eps=1e-6,
    q_head_num=64,
    w_qb_dscale=None,
    backend=None,
    kernel_id=None,
)
```


## 功能说明

### 计算公式

以下公式按逻辑形状描述。$b(\cdot)$ 表示对应中间结果逐元素的 BF16 物化，$\odot$ 表示逐元素乘法；ND/NZ 只改变权重物理存储，不改变数学关系。

对长度为 $L$ 的向量 $z$，RMSNorm 定义为：

$$
\operatorname{RMSNorm}(z;\gamma,\epsilon)
=b\left(z\odot\gamma\left(\frac{1}{L}\sum_{j=0}^{L-1}z_j^2+\epsilon\right)^{-1/2}\right).
$$

两路 RMSNorm 共用 `rms_norm_eps` 给出的 $\epsilon$，分别使用 `norm_weight_qa` 和 `norm_weight_kv` 作为 $\gamma$。

**Q 下投影与归一化。** 对输入 $X\in\mathbb{R}^{T\times5120}$ 和 $W_{qa}\in\mathbb{R}^{1280\times5120}$：

$$
A=b\left(XW_{qa}^{T}\right),\qquad
Q_r=\operatorname{RMSNorm}(A;\mathrm{norm\_weight\_qa},\epsilon).
$$

$Q_r$ 同时作为第二个输出 `qr_out` 和后续动态量化的输入，形状为 $[T,1280]$，不按 Q head 数切分。

**逐 token 动态 INT8 量化。** 对第 $t$ 行 $Q_{r,t}$，令

$$
m_t=\max_{0\le i<1280}|Q_{r,t,i}|,\qquad s_{a,t}=\frac{m_t}{127}.
$$

当 $m_t>0$ 时：

$$
A^q_{t,i}=\operatorname{clip}\left(\operatorname{round}\left(\frac{Q_{r,t,i}}{s_{a,t}}\right),-127,127\right);
$$

当 $m_t=0$ 时，该行的 $s_{a,t}$ 和所有 $A^q_{t,i}$ 均为 0。$A^q$ 为 INT8，$s_a$ 为逐 token 反量化系数。

**INT8 Q-B 投影。** 将 packed NZ `w_qb` 还原为逻辑权重
$W_{qb}\in\mathbb{Z}^{1280\times512N}$，将 `w_qb_dscale` 记为 $s_w\in\mathbb{R}^{512N}$。对输出通道 $0\le n<512N$：

$$
Q_{0,t,n}=b\left(s_{a,t}s_{w,n}\sum_{i=0}^{1279}A^q_{t,i}W_{qb,i,n}\right).
$$

INT8 乘加形成整数累加结果，再乘逐 token 系数 $s_a$ 和逐输出通道系数 $s_w$。将 $Q_0\in\mathbb{R}^{T\times512N}$ 按每 512 个输出通道为一个 head 重排为 $\tilde Q_0\in\mathbb{R}^{T\times N\times512}$，记其中第 $t$ 个 token、第 $k$ 个 head 的 512 维向量为 $\tilde Q_{0,t,k}$（$0\le k<N$）。

**Partial RoPE。** 对每个向量的最后 64 维，以相邻偶、奇通道为一对。前 448 维保持不变；对 $0\le j<32$，令 $c_{t,j}=\mathrm{rope\_cos}_{t,2j}$、$s_{t,j}=\mathrm{rope\_sin}_{t,2j}$，则：

$$
\begin{aligned}
\rho_t(z)_{448+2j}&=b\left(z_{448+2j}c_{t,j}-z_{448+2j+1}s_{t,j}\right),\\
\rho_t(z)_{448+2j+1}&=b\left(z_{448+2j}s_{t,j}+z_{448+2j+1}c_{t,j}\right).
\end{aligned}
$$

对每个 Q head 分别执行，得到 $q_{\mathrm{output}}\in\mathbb{R}^{T\times N\times512}$：

$$
q_{\mathrm{output},t,k}=\rho_t(\tilde Q_{0,t,k}),\qquad 0\le k<N.
$$

**KV 投影与 cache 更新。** 对 $W_{kv}\in\mathbb{R}^{512\times5120}$：

$$
V_0=b\left(XW_{kv}^{T}\right),\qquad
V=\operatorname{RMSNorm}(V_0;\mathrm{norm\_weight\_kv},\epsilon),\qquad
K_t=\rho_t(V_t).
$$

若 `cache_index[t] = [p, s]`，则原地写入：

$$
\mathrm{kv\_cache}[p,s,0,:]\leftarrow K_t.
$$

未被 `cache_index` 寻址的 cache 行保持原值。

**伪代码如下：**

```text
def mla_prolog_a3(x, w_qa, w_qb, w_kv, norm_weight_qa, norm_weight_kv,
                  rope_sin, rope_cos, cache_index, kv_cache,
                  q_out=None, qr_out=None, *,
                  rms_norm_eps=1e-6, q_head_num=64, w_qb_dscale=None,
                  backend=None, kernel_id=None):
    qr_out = rmsnorm(x @ w_qa^T).to(bf16)
    q8, s_a = quant_int8(qr_out)
    q_out = (q8 @ w_qb) * s_a * w_qb_dscale
    q_out = rope(q_out).to(bf16)
    kv = rmsnorm(x @ w_kv^T).to(bf16)
    kv = rope(kv)
    kv_cache = scatter_update(kv)

    return q_out, qr_out
```

## 符号与常量


| 符号 | 含义 | 取值 |
| --- | --- | --- |
| `T` | token 总数 | 由 `x.shape[0]` 推导，`1 ≤ T ≤ 65536` |
| `N` | 本地 Q head 数，即属性 `q_head_num` | 整数 `1 ≤ N ≤ 64` |
| `block_num` | 物理 KV block 的总数量 | 变量 |
| `block_size` | 每个 block 能容纳的 token 数量| 变量 |
| `H` | 隐藏层维度 | 常量 `5120` |
| `R` | Query 压缩维度（Q-LoRA） | 常量 `1280` |
| `Hckv` | KV 压缩维度 | 常量 `512` |
| `D` | 每头 NoPE 维度 | 常量 `448` |
| `Dr` | 每头 RoPE 维度 | 常量 `64` |
| `U` | Q 上投影输出宽度 | `N × 512` |

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `x` | `[T, H]` | BF16 | ND | token block，`1 ≤ T ≤ 65536` |
| `w_qa` | `[R, H] / [R/16, H/16, 16, 16]` | BF16 | ND / NZ | Q-LoRA A 权重；前者为 ND 逻辑形状，后者为 NZ 物理形状 |
| `w_qb` | `[U/32, R/16, 16, 32]` | INT8 | NZ | Q-LoRA B 权重，逻辑形状 `[R, U]` |
| `w_kv` | `[Hckv, H] / [Hckv/16, H/16, 16, 16]` | BF16 | ND / NZ | KV 投影权重；前者为 ND 逻辑形状，后者为 NZ 物理形状 |
| `norm_weight_qa` | `[R]` | BF16 | ND | Q 分支 RMSNorm affine weight |
| `norm_weight_kv` | `[Hckv]` | BF16 | ND | KV 分支 RMSNorm affine weight |
| `rope_sin` | `[T, 1, 1, Dr]` | FP32 | ND | partial RoPE sin，偶奇相邻值相等 |
| `rope_cos` | `[T, 1, 1, Dr]` | FP32 | ND | partial RoPE cos，偶奇相邻值相等 |
| `cache_index` | `[T, 2]` | INT32 | ND | 每行 `(page, slot)`，page ∈ [0, block_num)，slot ∈ [0,block_size) |
| `kv_cache` | `[block_num, block_size, 1, Hckv]` | BF16 | ND | 分页 KV cache，命中行被原地更新 |
| `w_qb_dscale` | `[U]` | BF16 | ND | INT8 权重的 per-output-channel 反量化 scale |

### 输出

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `q_out` | `[T, N, D + Dr]` | BF16 | ND | Q 输出，每头最后 `Dr` 维已做 RoPE |
| `qr_out` | `[T, R]` | BF16 | ND | Q 下投影的 RMSNorm 结果 $Q_r$ |


### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `rms_norm_eps` | float64 | `1e-6` | 有限且严格大于 0 |
| `q_head_num` | int64 | `64` | 整数 `1 ≤ q_head_num ≤ 64` |

## 公共约束与边界

- 输入、输出必须位于同一 NPU。
- 输入、输出必须连续。
- NZ 权重必须具有合法的 FRACTAL_NZ 物理布局。
- `w_qb_dscale` 在实际调用中必须提供，取值非负且全部有限。
