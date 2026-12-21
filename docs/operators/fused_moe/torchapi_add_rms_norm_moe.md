# add_rms_norm_moe

## 产品支持情况

- <term>Atlas A3系列产品</term>：支持
- <term>Atlas A2系列产品</term>：支持

## 功能说明

`add_rms_norm_moe` 用于单卡 混合专家模型（Mixture of Experts，MoE）的前向计算。该接口对注意力输出与输入残差求和并执行均方根归一化（RMSNorm），将归一化结果分别输入路由专家和共享专家，返回两个分支的合并结果及归一化前的残差和。

### 计算公式

设 $T$ 为 token 数，$H$ 为隐藏层维度，$I$ 为专家中间层维度，$E$ 为路由专家数，$K$ 为 `top_k`。下标 $t$、$h$、$e$ 分别表示 token、隐藏通道和专家编号，均从 0 开始。以下公式采用行向量表示单个 token，$\odot$ 表示逐元素乘法，$B(\cdot)$ 表示转换为 BFLOAT16。

**1. 残差相加与均方根归一化**

设 $A$、$R$、$\gamma$ 分别为 `attention_out`、`residual_in`、`norm_gamma`，$\varepsilon$ 为 `epsilon`。对每个 token 沿隐藏层维度计算均方值。

$$
\begin{aligned}
S_{t,h} &= A_{t,h}+R_{t,h},\\
\mathrm{residual\_out}_{t,h} &= B(S_{t,h}),\\
X_{t,h} &= B\left(\frac{S_{t,h}\gamma_h}
{\sqrt{\frac{1}{H}\sum_{j=0}^{H-1}S_{t,j}^{2}+\varepsilon}}\right).
\end{aligned}
$$

$X$ 为路由计算、路由专家和共享专家共用的归一化结果。公式描述数学运算关系，中间结果的舍入可能引入浮点误差。

**2. 专家选择与路由概率计算**

设 $W_r$ 为 `router_weight`。按路由得分从大到小选取 $K$ 个专家，得分相同时优先选择编号较小的专家。记第 $i$ 个选中专家的编号为 $e_{t,i}$，仅对选中专家的得分进行 Softmax 归一化。

$$
\begin{aligned}
L_t &= X_t W_r^{\mathsf T},\qquad
(e_{t,0},\ldots,e_{t,K-1})=\operatorname{TopKIndices}(L_t,K),\\
p_{t,i} &= \frac{\exp(L_{t,e_{t,i}}-m_t)}
{\sum_{j=0}^{K-1}\exp(L_{t,e_{t,j}}-m_t)},\qquad
m_t=\max_{0\le j<K}L_{t,e_{t,j}}.
\end{aligned}
$$

路由得分 $L_t$ 和路由概率 $p_{t,i}$ 采用 FLOAT32 精度计算。共享专家不参与 TopK 选择。

**3. 路由专家计算**

路由专家采用 A8W4 量化。设 $v$ 为长度为 $D$ 的输入行，$W$ 为逻辑形状为 $(D,N)$ 的有符号 INT4 权重，$s_n$ 为第 $n$ 个输出通道的权重缩放因子。量化矩阵乘的数学表达式为

$$
\begin{aligned}
a(v)&=\frac{\max_{0\le j<D}|v_j|}{127},\\
q_j(v)&=\begin{cases}
\operatorname{round}(v_j/a(v)), & a(v)>0,\\
0, & a(v)=0,
\end{cases}\\
\mathcal{Q}(v,W,s)_n&=a(v)\,s_n\sum_{j=0}^{D-1}q_j(v)W_{j,n}.
\end{aligned}
$$

记 $\operatorname{SiLU}(z)=z\odot\sigma(z)$，其中 $\sigma(z)=1/(1+\exp(-z))$。对于选中的专家 $e$，将第一次投影的输出沿最后一维等分为 Gate 和 Up 两部分。对 SwiGLU 的输出重新按行量化后执行第二次投影。

$$
\begin{aligned}
[G_{t,e},U_{t,e}] &= \mathcal{Q}(X_t,W^{(1)}_e,s^{(1)}_e),\\
V_{t,e} &= \operatorname{SiLU}(G_{t,e})\odot U_{t,e},\\
F_{t,e} &= B\left(\mathcal{Q}(V_{t,e},W^{(2)}_e,s^{(2)}_e)\right),\\
Y^{\mathrm{routed}}_t &= B\left(\sum_{i=0}^{K-1} B(p_{t,i})\,F_{t,e_{t,i}}\right).
\end{aligned}
$$

$W^{(1)}_e$、$W^{(2)}_e$ 分别为专家 $e$ 的 GateUp 和 Down 权重。路由概率转换为 BFLOAT16 后参与加权，按选中专家的顺序以 FLOAT32 累加。

**4. 共享专家计算与输出合并**

设 $W_{gu}$、$W_d$、$W_g$ 分别为 `shared_gate_up_weight`、`shared_down_weight`、`shared_gate_weight`。共享专家处理所有 token。每个 token 对应一个门控系数 $\alpha_t$，该系数作用于共享专家输出的全部 $H$ 个通道。

$$
\begin{aligned}
[G_t^s,U_t^s] &= B(X_t W_{gu}^{\mathsf T}),\\
V_t^s &= B\left(\operatorname{SiLU}(G_t^s)\odot U_t^s\right),\\
\alpha_t &= B\left(\sigma(B(X_t W_g^{\mathsf T}))\right),\\
Y^{\mathrm{shared}}_t &= B\left(\alpha_t\, B(V_t^s W_d^{\mathsf T})\right),\\
y_t &= B\left(Y^{\mathrm{routed}}_t+Y^{\mathrm{shared}}_t\right).
\end{aligned}
$$

## 函数原型

```python
flashinfer.fused_moe.add_rms_norm_moe(
    attention_out, residual_in, norm_gamma, router_weight,
    expert_gate_up_weight, expert_gate_up_scale, expert_gate_up_assist,
    expert_down_weight, expert_down_scale, expert_down_assist,
    shared_gate_up_weight, shared_down_weight, shared_gate_weight,
    top_k, epsilon=1e-6, *, out=None, backend=None, kernel_id=None,
) -> tuple[torch.Tensor, torch.Tensor]
```

该接口也可通过 `flashinfer.add_rms_norm_moe` 调用。

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度（shape） |
| --- | --- | --- | --- | --- | --- |
| `attention_out` | Tensor | 必选 | 注意力子层的输出，对应公式中的 $A$。第 $t$ 行为第 $t$ 个 token 的隐藏状态，与 `residual_in` 的对应行逐元素相加。 | `torch.bfloat16` | `(T, H)` |
| `residual_in` | Tensor | 必选 | 输入残差，对应公式中的 $R$。形状和 token 排列顺序须与 `attention_out` 一致。相加结果用于 RMSNorm，同时作为 `residual_out` 返回。 | `torch.bfloat16` | `(T, H)` |
| `norm_gamma` | Tensor | 必选 | RMSNorm 的缩放权重，对应公式中的 $\gamma$。第 $h$ 个元素作用于归一化结果的第 $h$ 个隐藏通道，所有 token 共用该权重。 | `torch.bfloat16` | `(H,)` |
| `router_weight` | Tensor | 必选 | 路由投影权重，对应公式中的 $W_r$。第 $e$ 行与归一化结果的内积为专家 $e$ 的路由得分。行号须与两组路由专家权重的专家编号一致。 | `torch.bfloat16` | `(E, H)` |
| `expert_gate_up_weight` | Tensor | 必选 | 路由专家的 GateUp 投影权重，对应 $W^{(1)}$，逻辑形状为 `(E, H, 2I)`。前 $I$ 个输出通道对应 Gate，后 $I$ 个输出通道对应 Up。权重按有符号 INT4 打包。 | `torch.int32` | `(E, 2I/64, H/16, 16, 8)` |
| `expert_gate_up_scale` | Tensor | 必选 | GateUp 投影的权重缩放因子，对应 $s^{(1)}$。`[e, n]` 表示专家 $e$ 的第 $n$ 个输出通道的缩放因子，按 Gate、Up 的顺序排列，与归一化结果的逐行量化因子共同用于反量化。 | `torch.int64` | `(E, 2I)` |
| `expert_gate_up_assist` | Tensor | 必选 | GateUp 投影的反量化补偿值。`[e, n]` 由 `expert_gate_up_weight` 中对应通道沿 $H$ 维的权重之和及 `expert_gate_up_scale[e, n]` 计算得到。 | `torch.float32` | `(E, 2I)` |
| `expert_down_weight` | Tensor | 必选 | 路由专家的 Down 投影权重，对应 $W^{(2)}$，逻辑形状为 `(E, I, H)`。将重新量化后的 SwiGLU 输出映射至 $H$ 维。权重按有符号 INT4 打包。 | `torch.int32` | `(E, H/64, I/16, 16, 8)` |
| `expert_down_scale` | Tensor | 必选 | Down 投影的权重缩放因子，对应 $s^{(2)}$。`[e, h]` 表示专家 $e$ 的第 $h$ 个输出通道的缩放因子，与 SwiGLU 输出的逐行量化因子共同用于反量化。 | `torch.int64` | `(E, H)` |
| `expert_down_assist` | Tensor | 必选 | Down 投影的反量化补偿值。`[e, h]` 由 `expert_down_weight` 中对应通道沿 $I$ 维的权重之和及 `expert_down_scale[e, h]` 计算得到。 | `torch.float32` | `(E, H)` |
| `shared_gate_up_weight` | Tensor | 必选 | 共享专家的 GateUp 投影权重，对应 $W_{gu}$。前 $I$ 行为 Gate 权重，后 $I$ 行为 Up 权重。两组投影结果经 SwiGLU 得到 $I$ 维中间激活。 | `torch.bfloat16` | `(2I, H)` |
| `shared_down_weight` | Tensor | 必选 | 共享专家的 Down 投影权重，对应 $W_d$。第 $h$ 行将 $I$ 维中间激活映射至第 $h$ 个隐藏通道，投影结果再乘以共享专家门控系数。 | `torch.bfloat16` | `(H, I)` |
| `shared_gate_weight` | Tensor | 必选 | 共享专家的门控权重，对应 $W_g$。与每个 token 的归一化结果进行内积运算，经 Sigmoid 得到标量门控系数。该权重独立于 SwiGLU 中的 Gate 权重。 | `torch.bfloat16` | `(1, H)` |
| `top_k` | int | 必选 | 每个 token 选择的路由专家数，对应 $K$，取值为 `8` 或 `10`。共享专家不计入该数量。 | — | — |
| `epsilon` | float | 可选 | RMSNorm 计算中加在均方值上的常数，对应 $\varepsilon$，用于提高数值稳定性。取值为 FLOAT32 可表示的有限正数，默认值为 `1e-6`。 | — | — |
| `out` | tuple 或 list | 可选 | 按 `(y, residual_out)` 顺序指定的两个输出 Tensor。指定时，计算结果写入对应的存储空间并返回。默认值为 `None`，由框架分配输出。 | `torch.bfloat16` | 两个 `(T, H)` |
| `backend` | str 或 Backend | 可选 | 指定计算后端。取值为 `"ascendc"` 时选择 Ascend C 后端。默认值为 `None`，由框架自动选择。 | — | — |
| `kernel_id` | str | 可选 | 指定当前设备对应的内核标识。指定后，设备型号、输入参数及 `backend` 须与该实现匹配。默认值为 `None`，由框架自动选择。 | — | — |

## 返回值说明

返回由两个 Tensor 组成的元组 `(y, residual_out)`。两个输出均保持输入 token 的排列顺序。

| 返回值 | 描述 | 数据类型 | 维度（shape） |
| --- | --- | --- | --- |
| `y` | 选中路由专家输出的加权和与门控后的共享专家输出之和。 | `torch.bfloat16` | `(T, H)` |
| `residual_out` | `attention_out` 与 `residual_in` 的逐元素相加结果，未执行 RMSNorm。 | `torch.bfloat16` | `(T, H)` |

## 约束说明

### 输入与输出

- 所有 Tensor 须位于同一 NPU 上，采用连续的 ND 存储格式。指定 `out` 时，两个输出之间、输出与输入之间的存储空间不得重叠。
- 同一专家在 `router_weight`、路由专家权重、缩放因子和反量化补偿值中的第一维下标须保持一致。
- 路由专家和共享专家须使用相同的中间层维度 $I$。

| 符号 | 含义 | 取值范围 |
| --- | --- | --- |
| $T$ | 输入 token 数 | $1 \le T \le 32768$ |
| $H$ | 隐藏层维度 | 2048、4096 |
| $I$ | 专家中间层维度 | 512、1024 |
| $E$ | 路由专家数 | 256、512 |
| $K$ | 每个 token 选择的路由专家数 | 8、10 |

### 路由专家权重格式

`expert_gate_up_weight` 和 `expert_down_weight` 采用非转置 FRACTAL_NZ 排布。Torch 接口通过五维 INT32 Tensor 传入已打包的权重。参数表中的维度为打包后的物理形状。

设单个专家的逻辑权重矩阵形状为 $(D,N)$。GateUp 投影的 $(D,N)$ 为 $(H,2I)$，Down 投影的 $(D,N)$ 为 $(I,H)$。每个 INT32 从低位到高位依次存储同一输入通道上 8 个连续输出通道的有符号 INT4 权重，取值范围为 `[-8, 7]`。

逻辑权重 `W[e, j, n]` 对应的 INT32 元素下标为 `(e, n // 64, j // 16, j % 16, (n % 64) // 8)`，在该元素中的起始位为 `4 * (n % 8)`。位编号从最低位 0 开始。

### 缩放因子与反量化补偿值

每个专家的每个输出通道对应一个 FLOAT32 权重缩放因子。`expert_gate_up_scale` 和 `expert_down_scale` 使用 INT64 存储，低 32 位为缩放因子的 FLOAT32 二进制表示，高 32 位为 0。例如，缩放因子 `1.0` 对应的存储值为 `0x000000003F800000`。

设 $s_{e,n}$ 为解码后的缩放因子，$W_{e,j,n}$ 为打包前的有符号 INT4 权重。反量化补偿值按下式计算。

$$
\mathrm{assist}_{e,n}=8\,s_{e,n}\sum_{j=0}^{D-1}W_{e,j,n}.
$$

`expert_gate_up_assist` 沿输入维度 $H$ 求和，`expert_down_assist` 沿输入维度 $I$ 求和。两个参数均按对应权重的输出通道顺序排列。补偿值用于反量化，计算 $\mathcal{Q}$ 时无需额外叠加该值。

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/fused_moe/add_rms_norm_moe/catlass/op_package/Ascend910B` | aot | 允许 |
| `ascendc/fused_moe/add_rms_norm_moe/catlass/op_package/Ascend910C` | aot | 允许 |

## 调用示例

以下示例使用全零专家权重调用接口并检查输出形状。

```python
import torch
import torch_npu
from flashinfer.fused_moe import add_rms_norm_moe

T, H, I, E = 8, 2048, 512, 256

def zeros(shape, dtype=torch.bfloat16):
    return torch_npu.npu_format_cast(torch.zeros(shape, dtype=dtype, device="npu"), 2)

def unit_scale(shape):
    bits = torch.ones(shape, dtype=torch.float32).view(torch.int32)
    return torch_npu.npu_format_cast(bits.to(torch.int64).npu(), 2)

inputs = (
    zeros((T, H)), zeros((T, H)), zeros((H,)), zeros((E, H)),
    zeros((E, 2 * I // 64, H // 16, 16, 8), torch.int32),
    unit_scale((E, 2 * I)), zeros((E, 2 * I), torch.float32),
    zeros((E, H // 64, I // 16, 16, 8), torch.int32),
    unit_scale((E, H)), zeros((E, H), torch.float32),
    zeros((2 * I, H)), zeros((H, I)), zeros((1, H)),
)
y, residual_out = add_rms_norm_moe(*inputs, top_k=8)
torch.npu.synchronize()
assert y.shape == residual_out.shape == (T, H)
```

## 图模式

Atlas A2 系列产品和 Atlas A3 系列产品均支持 NPUGraph 图捕获与重放。使用与设备型号匹配的 AOT 算子包。图捕获前须以 `out=(y, residual_out)` 执行一次预热，捕获时须传入同一组输出缓冲区。重放期间允许原地更新输入数据。输入或输出的存储地址、形状、数据类型，以及 `top_k` 或 `epsilon` 发生变化时，须重新捕获。

具体用法参见 [NPUGraph 调用示例](add_rms_norm_moe.md#图模式)。
