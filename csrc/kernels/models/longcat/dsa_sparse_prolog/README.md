# DsaSparseProlog

DsaSparseProlog 用于 DeepSeek Sparse Attention（DSA）模块吸收模式下的前向预处理。一次调用返回多头 Query、压缩 KV、各头共享的 Key 位置分量，以及供 Indexer 和反向计算使用的中间量。

## 产品支持情况

|产品      | 是否支持 |
|:----------------------------|:-----------:|
|<term>Ascend 950PR&950DT系列产品</term>|      ×     |
|<term>Atlas A3系列产品</term>|      √     |
|<term>Atlas A2系列产品</term>|      √     |
|<term>Atlas 200I/500 A2推理产品</term>|      ×     |
|<term>Atlas推理系列产品</term>|      ×     |
|<term>Atlas训练系列产品</term>|      ×     |

## 功能说明

### 算子功能

算子对每个 token 的隐藏状态 `token_x` 做两路投影。

- **Query 路径**先下投影并做 RMSNorm，得到各头共享的 `qr`，供 Indexer 和 Query 上投影使用。上投影后按头拆分，每头的两部分乘以相同的缩放因子。前一部分直接输出为 `q_nope`，后一部分经过旋转位置编码（RoPE）后输出为 `q_pe`。
- **KV 路径**将联合投影结果拆成压缩 KV 和单头 Key 位置分量。压缩 KV 经 RMSNorm 和缩放后输出为 `ct_kv`。Key 位置分量只做 RoPE，输出为 `k_pe`，所有 Query 头共享。

两路还分别返回 RMSNorm 前的向量 `q_m`、`ckv_m` 和归一化系数 `q_rstd`、`ckv_rstd`，供反向计算使用。

### 计算公式

记第 $t$ 个 token 的输入为 $x_t$，输入维度为 $H_e$，Query 和 KV 的压缩维度分别为 $H_{cq}$ 和 $H_{ckv}$。$W_{dq}$、$W_{uq,qr}$、$W_{dkv,kr}$ 分别对应 `weight_dq`、`weight_uq_qr`、`weight_dkv_kr`。下式按逻辑形状计算，省略中间结果的类型转换。

**RMSNorm** 沿末轴独立计算。对长度为 $L$ 的向量 $z$，先在均方值上加 $\epsilon$，再取平方根的倒数，得到归一化系数 $r_\epsilon(z)$。$\odot$ 表示逐元素乘法。

$$
r_\epsilon(z)=\left(\frac{1}{L}\sum_{j=0}^{L-1}z_j^2+\epsilon\right)^{-1/2},
\qquad
\mathrm{RMSNorm}(z,\gamma,\epsilon)=r_\epsilon(z)\,(z\odot\gamma).
$$

**Query 路径** 中的 $\gamma_q$ 和 $\epsilon_q$ 分别对应 `rmsnorm_gamma_cq` 和 `rmsnorm_epsilon_cq`。将上投影结果重排为 $N$ 个头，第 $n$ 个头的前 $D$ 维记为 $u_{t,n}$，后 $D_r$ 维记为 $v_{t,n}$。缩放因子 $\alpha_q$ 在上投影后生效，`qr` 保留未缩放的归一化结果。

$$
\begin{aligned}
\mathrm{q\_m}_t &= x_t W_{dq},\\
\mathrm{q\_rstd}_t &= r_{\epsilon_q}(\mathrm{q\_m}_t),\\
\mathrm{qr}_t &= \mathrm{RMSNorm}(\mathrm{q\_m}_t,\gamma_q,\epsilon_q),\\
\left[u_t,v_t\right] &= \mathrm{reshape}_{N\times(D+D_r)}(\mathrm{qr}_t W_{uq,qr}),\\
\mathrm{q\_nope}_{t,n} &= \alpha_q u_{t,n},\\
\mathrm{q\_pe}_{t,n} &= \mathrm{RoPE}_t(\alpha_q v_{t,n}).
\end{aligned}
$$

**KV 路径** 将联合投影结果的前 $H_{ckv}$ 维保留为 `ckv_m`，后 $D_r$ 维记为 $k_t$。$\gamma_{kv}$ 和 $\epsilon_{kv}$ 分别对应 `rmsnorm_gamma_ckv` 和 `rmsnorm_epsilon_ckv`。缩放因子 $\alpha_{kv}$ 仅作用于压缩 KV。

$$
\begin{aligned}
[\mathrm{ckv\_m}_t,k_t] &= x_t W_{dkv,kr},\\
\mathrm{ckv\_rstd}_t &= r_{\epsilon_{kv}}(\mathrm{ckv\_m}_t),\\
\mathrm{ct\_kv}_t &= \alpha_{kv}\,\mathrm{RMSNorm}(\mathrm{ckv\_m}_t,\gamma_{kv},\epsilon_{kv}),\\
\mathrm{k\_pe}_{t,0} &= \mathrm{RoPE}_t(k_t).
\end{aligned}
$$

**缩放因子** 由[主机端分块逻辑](op_host/arch22/dsa_sparse_prolog_tiling.cpp)独立确定。每路参数大于 `1e-6` 时直接使用传入值，小于等于 `1e-6` 时按下表推导。要保持原尺度，请将对应参数设为 `1.0`。

| 参数 | 自动推导值 | 缩放对象 |
| --- | --- | --- |
| `mla_scale_q_lora` | $\alpha_q=\sqrt{H_e/H_{cq}}$ | `q_nope` 和旋转前的 Query 位置分量 |
| `mla_scale_kv_lora` | $\alpha_{kv}=\sqrt{H_e/H_{ckv}}$ | 归一化后的压缩 KV |

**旋转位置编码** 将相邻的偶、奇通道配对，旋转后的两个分量分别写入输出的前、后半区。令 $h=D_r/2$，$c$ 和 $s$ 分别表示 `rope_cos` 和 `rope_sin`。对 $0\le j<h$ 有

$$
\begin{aligned}
\mathrm{RoPE}_t(z)_j &= z_{2j}c_{t,j}-z_{2j+1}s_{t,j},\\
\mathrm{RoPE}_t(z)_{j+h} &= z_{2j}s_{t,j+h}+z_{2j+1}c_{t,j+h}.
\end{aligned}
$$

## 参数说明

以下参数对应 [`flashinfer.longcat.dsa_sparse_prolog`](../../../../../flashinfer/operators/models/longcat/dsa_sparse_prolog/operator.py)。表中 `...` 表示 `(T,)` 或 `(B, S)`。`T` 为 token 总数，`B` 为批大小，`S` 为序列长度。将批次维与序列维合并时，`T = B × S`。所有输出保留 `token_x` 的前导维度。

- `He` 是输入隐藏层维度，`Hcq` 和 `Hckv` 分别是 Query 和 KV 的压缩维度。
- `N` 是 Query 头数，`D` 是每头的非位置编码维度，`Dr` 是 RoPE 维度。Query 上投影的输出宽度为 `U = N × (D + Dr)`。

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| `token_x` | 输入 | 两路投影共用的隐藏状态，形状为 `(T, He)` 或 `(B, S, He)`。 | BF16 / FP16 | ND |
| `weight_dq` | 输入 | Query 下投影权重，逻辑形状为 `(He, Hcq)`。 | BF16 / FP16 | ND / FRACTAL_NZ |
| `weight_uq_qr` | 输入 | Query 上投影权重，逻辑形状为 `(Hcq, U)`。每头依次占 `D` 列和 `Dr` 列。 | BF16 / FP16 | ND / FRACTAL_NZ |
| `weight_dkv_kr` | 输入 | 压缩 KV 和 Key 位置分量的联合投影权重，逻辑形状为 `(He, Hckv + Dr)`。 | BF16 / FP16 | ND / FRACTAL_NZ |
| `rmsnorm_gamma_cq` | 输入 | Query 的 RMSNorm 权重，形状为 `(Hcq,)`。 | BF16 / FP16 | ND |
| `rmsnorm_gamma_ckv` | 输入 | 压缩 KV 的 RMSNorm 权重，形状为 `(Hckv,)`。 | BF16 / FP16 | ND |
| `rope_sin` | 输入 | 各头共享的正弦表，形状为 `(..., Dr)`。 | BF16 / FP16 | ND |
| `rope_cos` | 输入 | 各头共享的余弦表，形状为 `(..., Dr)`。 | BF16 / FP16 | ND |
| `rmsnorm_epsilon_cq` | 属性 | Query 的 RMSNorm 稳定项，默认 `1e-5`。 | float | — |
| `rmsnorm_epsilon_ckv` | 属性 | 压缩 KV 的 RMSNorm 稳定项，默认 `1e-5`。 | float | — |
| `mla_scale_q_lora` | 属性 | Query 上投影后两个分量的缩放因子，默认 `0.0`，自动推导。 | float | — |
| `mla_scale_kv_lora` | 属性 | 压缩 KV 归一化后的缩放因子，默认 `0.0`，自动推导。 | float | — |
| `qk_nope_head_dim` | 属性 | 每头的非位置编码维度 `D`，默认 `128`。 | int | — |
| `is_type_demotion` | 属性 | 默认 `False`。设为 `True` 时，部分 RMSNorm 和非融合 RoPE 中间结果按输入类型舍入，以贴近 PyTorch 分步计算的精度。 | bool | — |
| `apply_rope_fusion` | 属性 | 默认 `False`。设为 `True` 时，Query 和 Key 均采用融合 RoPE 路径。 | bool | — |
| `out` | 属性 | 按返回顺序提供全部 9 个输出缓冲区。默认值为 `None`，由框架分配缓冲区。 | Tensor 元组或列表 | ND |
| `backend` | 属性 | 指定后端，如 `"ascendc"`。默认 `None`，由框架选择。 | str / Backend | — |
| `kernel_id` | 属性 | 指定与设备匹配的 [Kernel ID](../../../../../docs/operators/models/longcat/dsa_sparse_prolog.md#实现)，默认 `None`。 | str | — |
| `q_nope` | 输出 | 缩放后的 Query 非位置编码分量，形状为 `(..., N, D)`。 | BF16 / FP16 | ND |
| `q_pe` | 输出 | 经缩放和 RoPE 的 Query 位置分量，形状为 `(..., N, Dr)`。 | BF16 / FP16 | ND |
| `ct_kv` | 输出 | 归一化并缩放后的压缩 KV，形状为 `(..., Hckv)`。 | BF16 / FP16 | ND |
| `k_pe` | 输出 | 经 RoPE 的单头 Key 位置分量，形状为 `(..., 1, Dr)`。 | BF16 / FP16 | ND |
| `qr` | 输出 | Query 下投影归一化结果，形状为 `(..., Hcq)`。 | BF16 / FP16 | ND |
| `q_m` | 输出 | Query 归一化前的下投影结果，形状为 `(..., Hcq)`。 | BF16 / FP16 | ND |
| `q_rstd` | 输出 | 每个 token 的 Query 归一化系数，形状为 `(..., 1)`。 | FP32 | ND |
| `ckv_m` | 输出 | 归一化前的压缩 KV，形状为 `(..., Hckv)`。 | BF16 / FP16 | ND |
| `ckv_rstd` | 输出 | 每个 token 的压缩 KV 归一化系数，形状为 `(..., 1)`。 | FP32 | ND |

接口按表中输出的顺序返回九元组 `(q_nope, q_pe, ct_kv, k_pe, qr, q_m, q_rstd, ckv_m, ckv_rstd)`。

## 约束说明

- 不支持非连续输入。8 个输入张量和通过 `out` 提供的 9 个输出缓冲区均须连续。若切片或转置产生了非连续输入，请先调用 `.contiguous()`。
- 所有输入均为非空张量。`rope_sin` 与 `rope_cos` 的形状必须相同，前导维度须与 `token_x` 逐维一致。三维输入需为每个批次提供位置编码表。
- `weight_dq` 的输出宽度须等于 `rmsnorm_gamma_cq` 的长度。`weight_dkv_kr` 的输出宽度须等于 `rmsnorm_gamma_ckv` 的长度加 `Dr`。`weight_uq_qr` 的输出宽度 `U` 须能被 `D + Dr` 整除，算子据此推导 `N = U / (D + Dr)`。
- 三个权重须使用相同的存储格式和矩阵方向。对逻辑形状为 `(K, O)` 的权重，ND 可按 `(K, O)` 传入，也可将三者全部转置并连续化为 `(O, K)`。按 `(K, O)` 转为 FRACTAL_NZ（格式 29）时，物理形状为 `(O/16, K/16, 16, 16)`，`K` 和 `O` 均须为 16 的倍数。

### 维度范围

[Ascend C 后端](../../../../../flashinfer/ascendc/models/longcat/dsa_sparse_prolog/implementation.py)声明的各维度均为正整数。下表列出接口上限，实际组合还须满足内核分块、数据对齐和片上缓冲区容量限制。

| 维度 | 上限 |
| --- | ---: |
| `T`、`S` | 1048576 |
| `B` | 4096 |
| `He` | 16384 |
| `Hcq`、`Hckv` | 8192 |
| `N` | 256 |
| `D` | 1024 |
| `Dr` | 512 |
| 二维权重的每一维 | 32768 |
| 四维 NZ 权重的前两维 | 4096 |

当前 arch22 实现还依赖以下分块和对齐条件。

- [矩阵乘](op_kernel/arch22/service_matmul.h)沿归约维整块读取。两路下投影的 `He` 应为 512 的倍数。Query 上投影沿 `Hcq` 预加载两个长度为 256 的分块，因此 `Hcq` 应为 256 的倍数且至少为 512。
- [向量计算](op_kernel/arch22/kernel_dsa_sparse_prolog_vec_s1_cub_s2.h)按 32 字节搬运数据，`D`、`Dr` 和 `Hckv` 均按 16 个元素对齐。`k_pe` 复用压缩 KV 的输出队列，`Dr` 不应超过 `Hckv`。

### 数据类型与运行条件

- 所有张量须位于同一张 NPU 上。8 个输入统一使用 `torch.bfloat16` 或 `torch.float16`。除 `q_rstd` 和 `ckv_rstd` 固定为 `torch.float32` 外，其余输出与输入类型一致。
- 两个 `rmsnorm_epsilon_*` 的取值范围均为 `[0, 1]`。两个缩放参数须为 FP32 可表示的有限数。
- 传入 `out` 时，各缓冲区须符合[参数说明](#参数说明)中对应输出的形状、类型和格式。输出之间及输出与输入之间的存储区域不得重叠。
- 当前实现不支持图捕获。运行时需要与目标 SoC 匹配的 AOT 算子包和 ACLNN 桥，缺包时不会自动触发 JIT 编译。

## 调用说明

### 环境与源码构建

加载 CANN 环境并安装匹配的 PyTorch 和 torch_npu。已安装[对应芯片的预编译 wheel](../../../../../docs/getting-started.md#安装与导入)时，可直接运行下方 Python 示例。

从源码构建时，先按[编译、产物与交付](../../../../../docs/ascendc_aot.md#源码环境准备)准备依赖，再在仓库根目录执行以下命令。示例以 A2 为目标，A3 请将 Kernel ID 末尾的 `Ascend910B` 替换为 `Ascend910C`。

```bash
python -B -m flashinfer.operators generate
python -B -m flashinfer.operators check
python -B -m flashinfer.operators build \
  --kernel-id ascendc/longcat/dsa_sparse_prolog/native/Ascend910B \
  --output-dir build/dsa-sparse-prolog-aot
python -B -m flashinfer.aclnn.build --output-dir build/aclnn
export FLASHINFER_AOT_PATHS="$PWD/build/dsa-sparse-prolog-aot"
export FLASHINFER_ACLNN_ADAPTER_PATH="$PWD/build/aclnn"
```

### Python 调用示例

下例使用两个长度为 64 的序列、BF16 输入和 ND 权重。每个位置的 32 个角度沿末轴重复两次，生成 64 维正弦表和余弦表。省略两个缩放参数后，算子自动推导出 $\alpha_q=\sqrt{8192/1536}$ 和 $\alpha_{kv}=4$。

```python
import torch
import torch_npu
import flashinfer

torch.npu.set_device(0)
torch.npu.config.allow_internal_format = True
torch.manual_seed(0)
B, S = 2, 64
He, Hcq, Hckv = 8192, 1536, 512
N, D, Dr = 64, 128, 64


def nd(x):
    return torch_npu.npu_format_cast(x.contiguous().to(device="npu:0", dtype=torch.bfloat16), 2)


def weight(k, o):
    return nd(torch.randn(k, o) * 0.02)


inv_freq = 10000.0 ** (-torch.arange(0, Dr, 2).float() / Dr)
angles = torch.outer(torch.arange(S).float(), inv_freq).repeat(1, 2)
angles = angles.unsqueeze(0).expand(B, -1, -1)

outputs = flashinfer.longcat.dsa_sparse_prolog(
    token_x=nd(torch.randn(B, S, He)),
    weight_dq=weight(He, Hcq),
    weight_uq_qr=weight(Hcq, N * (D + Dr)),
    weight_dkv_kr=weight(He, Hckv + Dr),
    rmsnorm_gamma_cq=nd(torch.ones(Hcq)),
    rmsnorm_gamma_ckv=nd(torch.ones(Hckv)),
    rope_sin=nd(angles.sin()),
    rope_cos=nd(angles.cos()),
    rmsnorm_epsilon_cq=1e-6,
    rmsnorm_epsilon_ckv=1e-6,
    qk_nope_head_dim=D,
    is_type_demotion=True,
    backend="ascendc",
)
q_nope, q_pe, ct_kv, k_pe, qr, q_m, q_rstd, ckv_m, ckv_rstd = outputs
assert q_nope.shape == (B, S, N, D) and q_pe.shape == (B, S, N, Dr)
assert ct_kv.shape == ckv_m.shape == (B, S, Hckv)
assert k_pe.shape == (B, S, 1, Dr)
assert qr.shape == q_m.shape == (B, S, Hcq)
assert q_rstd.shape == ckv_rstd.shape == (B, S, 1)
assert q_rstd.dtype == ckv_rstd.dtype == torch.float32
```

### 数值验证

在源码环境中，以下命令复用上面构建的算子包和 ACLNN 桥，运行[本算子的测试脚本](../../../../../tests/operators/models/longcat/test_dsa_sparse_prolog.py)，逐项比较 9 个输出与 [PyTorch 参考结果](../../../../../flashinfer/operators/models/longcat/dsa_sparse_prolog/cases.py)。

```bash
FLASHINFER_OPERATOR_TEST_RELEASE="$PWD/build/dsa-sparse-prolog-aot" \
FLASHINFER_OPERATOR_TEST_ADAPTER="$PWD/build/aclnn" \
python -B -m pytest -q tests/operators/models/longcat/test_dsa_sparse_prolog.py
```
