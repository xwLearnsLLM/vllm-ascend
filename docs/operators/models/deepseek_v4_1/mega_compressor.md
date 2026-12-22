# MegaCompressor

## 产品支持情况

| 项目 | 内容 |
| --- | --- |
| 算子名 | MegaCompressor，Python 入口 `flashinfer.deepseek_v4_1.mega_compressor` |
| 使用模型 | DeepSeek V4.1，C2 压缩与 QLI 索引前处理 |
| 类型 | FlashInfer 新增融合算子 |
| 适配平台 | Ascend A2/A3 |
| 主要适配点 | 1. 将 IndexerPrologueQW、Compressor、IndexerPrologueK 和 long KV 的 RoPE、写缓存合并到单个设备 Kernel。<br>2. 接收调用方预量化的 INT8 NZ 权重，返回 `q`、`q_descale` 和 FP32 `weights`。<br>3. 原地更新四个缓存，压缩中间量 `latent` 不对外返回。 |

当前非空输入仅支持 BF16 TH 推理，隐藏维度 5120，压缩维度 512，索引头数 32，每头 128 维。`cmp_ratio=2`、`coff=1`、`cache_mode=2`、`grad_enabled=False`。

A2 和 A3 使用同一套 arch22 内核，对应的 Kernel ID 为 `ascendc/deepseek_v4_1/mega_compressor/native/Ascend910B` 和 `ascendc/deepseek_v4_1/mega_compressor/native/Ascend910C`。两个目标均声明 `GraphCapability.CAPTURE_SAFE`。QW 后处理、压缩计算、索引 K 计算和 Tiling 均在本算子目录内实现。Python 入口独立完成参数校验，精度测试使用本算子自带的 PyTorch 参考实现。

## 功能说明

**Query 与头权重。** 对 `qr` 逐 token 动态量化，得到 INT8 矩阵 $A$ 和每行的反量化系数 $s_a$。$W_q$ 为 `wq_b_nz` 的逻辑矩阵，$s_w$ 为 `wq_b_scale`，两组系数分别按行和列广播。令 $b(\cdot)$ 表示舍入到 BF16，$\rho(\cdot)$ 表示保留前部元素、仅对最后 64 维按相邻奇偶对执行 RoPE。

$$
Q_0=\operatorname{reshape}_{T,32,128}\left(
b\left((A W_q)\odot(s_a s_w^T)\right)\right),\qquad
(q,q_{\mathrm{descale}})=\operatorname{Quant}_Q(b(\rho(Q_0)))
$$

$$
\mathrm{weights}=\operatorname{FP32}\left(b(XW_w^T)\right)
\cdot\frac{\mathrm{softmax\_scale}}{\sqrt{32}}
$$

`Quant` 对每个 token 的每个头独立量化。Q 的反量化系数为该头绝对值最大值除以 127，下限为 $2^{-24}$，存为 FP16。Q 除以该系数后取整并截断到 `[-127,127]`。`weights` 是缩放后的投影结果，算子内不对它做 Softmax。

**压缩与归一化。** 令 $V=XW_{kv}^T$、$G=XW_{gate}^T+APE$，位置偏置按逻辑位置模 2 选取，缺省为零。每组两个 token，可从 `state_cache` 补齐历史行。令 $I_t$ 为在 token $t$ 处完成的压缩组，按通道池化：

$$
P_{t,d}=\sum_{i\in I_t}\frac{\exp(G_{i,d})}{\sum_{j\in I_t}\exp(G_{j,d})}V_{i,d},
\qquad
\operatorname{RMS}(z,\gamma,\epsilon)=
\frac{z\odot\gamma}{\sqrt{\operatorname{mean}_{d}(z_d^2)+\epsilon}}
$$

$$
L_t=b\left(\operatorname{RMS}(b(P_t),\mathrm{norm\_weight},10^{-6})\right)
$$

$L$ 为内部 `latent[T,512]`。池化结果先舍入到 BF16，再按完整 512 维计算 FP32 均方值。未完成压缩组和 padding 对应的行置零。

**索引 K 与 long KV。** K 投影读取未旋转的 $L$，按 128 维归一化后执行 RoPE 和逐行 INT8 量化。long KV 单独对 $L$ 的副本执行 RoPE。

$$
K_0=b\left(\operatorname{RMS}(b(LW_k^T),\mathrm{norm\_weight\_k},\mathrm{norm\_eps})\right)
$$

$$
(K_8,s_K)=\operatorname{Quant}_K(\rho(K_0)),\qquad
K_{\mathrm{long}}=b(\rho(L))
$$

对 `cache_index[t]=[p,s]` 的有效行，分别将 $K_8[t]$、$s_K[t]$ 和 $K_{\mathrm{long}}[t]$ 写入三个目标缓存的同一物理槽 `(p,s)`。`[-1,-1]` 同时跳过这三次写入，不影响 Q、头权重或压缩状态的计算。

## 函数原型与参数说明

以下为 FlashInfer DeepSeek 模型接口的 Python 调用示例，对应 Torch 注册入口 `torch.ops.flashinfer.mega_compressor`。

```python
import flashinfer

q, q_descale, weights = flashinfer.deepseek_v4_1.mega_compressor(
    x, qr, wq_b_nz, wq_b_scale, w_w, rope_sin, rope_cos,
    wkv, wgate, state_cache, norm_weight, w_k, norm_weight_k,
    cache_index, index_kv_cache, index_kv_descale_cache, long_kv_cache,
    state_block_table, cu_seqlens=cu_seqlens, seqused=seqused,
    start_pos=start_pos, ape=None, cmp_ratio=2, coff=1, cache_mode=2,
    grad_enabled=False, softmax_scale=128 ** -0.5, norm_eps=1e-6,
    backend=None, kernel_id=None,
)
```

`B` 为请求数，`T` 为所有请求本轮输入的 token 总数（含 padding）。`N`、`BS` 为压缩状态物理块数和环形容量，`P`、`S` 为目标 KV 缓存的物理块数和每块槽数。两套地址空间相互独立。非空调用要求 `1≤B≤4096`、`1≤T≤1048576`。

| 参数 | 来源算子 | 参数类型 | 数据类型 | Shape / 默认值 | 说明 |
| --- | --- | --- | --- | --- | --- |
| `x` | `compressor`<br>`index_prolog_qw` | Tensor | BF16 | `[T,5120]` | Compressor 和头权重投影共用的隐藏状态 |
| `qr` | `index_prolog_qw` | Tensor | BF16 | `[T,1280]` | 低秩 Query，算子内逐行量化 |
| `wq_b_nz` | `index_prolog_qw` | Tensor | INT8 | 逻辑 `[1280,4096]` | 预量化 Query 投影权重，物理格式必须为 FRACTAL_NZ |
| `wq_b_scale` | `index_prolog_qw` | Tensor | FP32 | `[4096]` | 与 `wq_b_nz` 一一配套的逐输出通道反量化系数 |
| `w_w` | `index_prolog_qw` | Tensor | BF16 | `[32,5120]` | 各索引头的权重投影矩阵 |
| `rope_sin` | `index_prolog_qw`<br>`index_prolog_kv` | Tensor | FP32 | `[T,64]` | 交错 RoPE 正弦表 |
| `rope_cos` | `index_prolog_qw`<br>`index_prolog_kv` | Tensor | FP32 | `[T,64]` | 交错 RoPE 余弦表 |
| `wkv` | `compressor` | Tensor | BF16 | `[512,5120]` | 压缩 KV 投影权重 |
| `wgate` | `compressor` | Tensor | BF16 | `[512,5120]` | 压缩 Gate 投影权重 |
| `state_cache` | `compressor` | Tensor | FP32 | `[N,BS,1024]` | 前后各 512 列保存 KV 和 Gate，`2≤BS≤1024`，仅第 0 轴可非连续 |
| `norm_weight` | `compressor` | Tensor | BF16 | `[512]` | 压缩后整行 RMSNorm 权重，epsilon 固定为 `1e-6` |
| `w_k` | `index_prolog_kv` | Tensor | BF16 | `[128,512]` | 未旋转 latent 到索引 K 的投影权重 |
| `norm_weight_k` | `index_prolog_kv` | Tensor | BF16、FP32 | `[128]` | K 投影后的 RMSNorm 权重 |
| `cache_index` | `index_prolog_kv` | Tensor | INT32 | `[T,2]` | 每行给出 `[物理块号,块内槽号]`，`[-1,-1]` 跳写 |
| `index_kv_cache` | `index_prolog_kv` | Tensor | INT8 | `[P,S,128]` 或 `[P,S,1,128]` | 量化后的索引 K |
| `index_kv_descale_cache` | `index_prolog_kv` | Tensor | FP16 | `[P,S,1]` 或 `[P,S,1,1]` | 每个索引 K 的反量化系数 |
| `long_kv_cache` | `index_prolog_kv` | Tensor | BF16 | `[P,S,512]` 或 `[P,S,1,512]` | 前 448 维保留 latent，后 64 维执行 RoPE |
| `state_block_table` | `compressor` | Tensor | INT32 | `[B]` | 每个请求对应的环形状态物理块号，0 有效，块号不得重复 |
| `cu_seqlens` | `compressor` | Optional Tensor | INT32 | `[B+1]`，默认 `None` | 非空 TH 必传，首项 0、末项 T，单调不减 |
| `seqused` | `compressor` | Optional Tensor | INT32 | `[B]`，默认 `None` | 每个请求参与压缩的有效长度，默认取相邻累计长度之差 |
| `start_pos` | `compressor` | Optional Tensor | INT32 | `[B]`，默认 `None` | 各请求的非负逻辑起始位置，默认 0 |
| `ape` | `compressor` | Optional Tensor | FP32 | `[2,512]`，默认 `None` | 压缩组内位置偏置 |
| `cmp_ratio` | `compressor` | attr | int | 默认 `2` | 当前仅支持每 2 个 token 压缩为一组 |
| `coff` | `compressor` | attr | int | 默认 `1` | 投影宽度系数 |
| `cache_mode` | `compressor` | attr | int | 默认 `2` | 环形缓存 |
| `grad_enabled` | `compressor` | attr | bool | 默认 `False` | 当前仅支持推理 |
| `softmax_scale` | `index_prolog_qw` | attr | float | 默认 `128 ** -0.5` | 有限值，头权重投影还会乘以 `32 ** -0.5` |
| `norm_eps` | `index_prolog_kv` | attr | float | 默认 `1e-6` | 有限正数，仅作用于 128 维 K 分支 |
| `backend` | FlashInfer | attr | str 或 None | 默认 `None` | 仅限关键字。指定执行后端，如 `"ascendc"`，默认遵循框架配置 |
| `kernel_id` | FlashInfer | attr | str 或 None | 默认 `None` | 仅限关键字。指定完整 Kernel ID，优先于后端选择，默认由框架调度 |
| `q` | `index_prolog_qw` | output | INT8 | `[T,32,128]` | 旋转并逐头量化的 Query |
| `q_descale` | `index_prolog_qw` | output | FP16 | `[T,32]` | 对应每个 token、每个头的 Query 反量化系数 |
| `weights` | `index_prolog_qw` | output | FP32 | `[T,32]` | 缩放后的索引头权重 |

调用方应为每个请求分配 `[0,N)` 内的独立状态块。三个目标缓存的 `P`、`S` 必须一致，允许使用不同的块和槽步长，末轴连续且各槽不能重叠。有效写地址须在 `[0,P) × [0,S)` 内且同次调用不重复。是否写入由 `cache_index` 决定，不能依靠 `latent` 为零自动跳写。

例如单请求 `T=6`、`start_pos=[0]`、`seqused=[6]`，若仅保存完成的三个压缩组，可传 `cache_index=[[-1,-1],[0,0],[-1,-1],[0,1],[-1,-1],[0,2]]`。此时三个目标缓存只更新块 0 的槽 0、1、2，三个返回值仍各有 6 行。`T=0` 时 Python 入口返回首维为 0 的三个空 Tensor，不启动设备 Kernel，也不更新缓存。

对接 QLI 时需核对下游的 `weights` 类型；已验证环境的 QLI 只接受 FP16，调用侧需显式转换，MegaCompressor 的公开返回类型仍为 FP32。
