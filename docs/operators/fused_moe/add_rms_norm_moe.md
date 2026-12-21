# add_rms_norm_moe

单卡混合专家模型（MoE）前向融合算子。将注意力输出与输入残差相加并执行均方根归一化（RMSNorm），随后计算路由专家和共享专家的输出，返回两个分支的合并结果及归一化前的残差和。

**支持模型：**

- Qwen 系列中符合下述维度、共享专家结构及 A8W4 量化约束的 MoE 模型

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Atlas A2 系列产品 | √ |
| Atlas A3 系列产品 | √ |

## 接口

```python
from flashinfer.fused_moe import add_rms_norm_moe

y, residual_out = add_rms_norm_moe(
    attention_out,
    residual_in,
    norm_gamma,
    router_weight,
    expert_gate_up_weight,
    expert_gate_up_scale,
    expert_gate_up_assist,
    expert_down_weight,
    expert_down_scale,
    expert_down_assist,
    shared_gate_up_weight,
    shared_down_weight,
    shared_gate_weight,
    top_k=top_k,
    epsilon=1e-6,
    out=None,
    backend=None,
    kernel_id=None,
)
```

该接口也可通过 `flashinfer.add_rms_norm_moe` 调用。算子还注册为 `torch.ops.flashinfer.add_rms_norm_moe`。关键字参数 `out`、`backend` 和 `kernel_id` 的说明参见 [公共入口约定](../README.md#公共入口约定)。

Torch 参数、量化权重约束和调用示例见 [Torch 接口文档](torchapi_add_rms_norm_moe.md)。

## 功能说明

### 计算公式

设 $T$ 为 token 数，$H$ 为隐藏层维度，$I$ 为专家中间层维度，$E$ 为路由专家数，$K$ 为 `top_k`。下标 $t$、$h$、$e$ 分别表示 token、隐藏通道和专家编号，均从 0 开始。以下公式采用行向量表示单个 token，$\odot$ 表示逐元素乘法，$B(\cdot)$ 表示转换为 BFLOAT16。

**步骤 1：残差相加与均方根归一化**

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

**步骤 2：专家选择与路由概率计算**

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

**步骤 3：路由专家计算**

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

**步骤 4：共享专家计算与输出合并**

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

**伪代码如下：**

以下以单个 token 为例。`bf16` 表示转换为 BF16，`qlinear` 表示按行量化激活、与 INT4 权重相乘并按输出通道反量化的运算 $\mathcal{Q}$。

```python
def forward_token(t):
    s = fp32(attention_out[t]) + fp32(residual_in[t])
    x = bf16(s * rsqrt(mean(s ** 2) + epsilon) * fp32(norm_gamma))
    logits = fp32(router_weight) @ fp32(x)
    ids = topk_indices(logits, top_k, tie_break="lower_index")
    probs = softmax(logits[ids])

    routed = zeros_like(x, dtype=float32)
    for e, p in zip(ids, probs):
        gate, up = split(qlinear(x, expert_gate_up_weight[e], expert_gate_up_scale[e]), 2)
        hidden = silu(gate) * up
        down = bf16(qlinear(hidden, expert_down_weight[e], expert_down_scale[e]))
        routed += fp32(bf16(p)) * fp32(down)

    gate, up = split(bf16(shared_gate_up_weight @ x), 2)
    hidden = bf16(silu(gate) * up)
    alpha = bf16(sigmoid(bf16(shared_gate_weight @ x)))
    shared = bf16(alpha * bf16(shared_down_weight @ hidden))
    return bf16(bf16(routed) + shared), bf16(s)
```

## 符号与常量

| 符号 | 含义 | 取值 |
| --- | --- | --- |
| $T$ | 输入 token 数 | $1 \le T \le 32768$ |
| $H$ | 隐藏层维度 | 2048、4096 |
| $I$ | 专家中间层维度 | 512、1024 |
| $E$ | 路由专家数 | 256、512 |
| $K$ | 每个 token 选择的路由专家数 | 8、10 |

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `attention_out` | `[T, H]` | BF16 | ND | 必选；注意力子层的输出，对应公式中的 $A$。第 $t$ 行为第 $t$ 个 token 的隐藏状态，与 `residual_in` 的对应行逐元素相加。 |
| `residual_in` | `[T, H]` | BF16 | ND | 必选；输入残差，对应公式中的 $R$。形状和 token 排列顺序须与 `attention_out` 一致。相加结果用于 RMSNorm，同时作为 `residual_out` 返回。 |
| `norm_gamma` | `[H]` | BF16 | ND | 必选；RMSNorm 的缩放权重，对应公式中的 $\gamma$。第 $h$ 个元素作用于归一化结果的第 $h$ 个隐藏通道，所有 token 共用该权重。 |
| `router_weight` | `[E, H]` | BF16 | ND | 必选；路由投影权重，对应公式中的 $W_r$。第 $e$ 行与归一化结果的内积为专家 $e$ 的路由得分。行号须与两组路由专家权重的专家编号一致。 |
| `expert_gate_up_weight` | `[E, 2I/64, H/16, 16, 8]` | int32 | ND（NZ 排布） | 必选；路由专家的 GateUp 投影权重，对应 $W^{(1)}$，逻辑形状为 `(E, H, 2I)`。前 $I$ 个输出通道对应 Gate，后 $I$ 个输出通道对应 Up。权重按有符号 INT4 打包。 |
| `expert_gate_up_scale` | `[E, 2I]` | int64 | ND | 必选；GateUp 投影的权重缩放因子，对应 $s^{(1)}$。`[e, n]` 表示专家 $e$ 的第 $n$ 个输出通道的缩放因子，按 Gate、Up 的顺序排列，与归一化结果的逐行量化因子共同用于反量化。 |
| `expert_gate_up_assist` | `[E, 2I]` | float32 | ND | 必选；GateUp 投影的反量化补偿值。`[e, n]` 由 `expert_gate_up_weight` 中对应通道沿 $H$ 维的权重之和及 `expert_gate_up_scale[e, n]` 计算得到。 |
| `expert_down_weight` | `[E, H/64, I/16, 16, 8]` | int32 | ND（NZ 排布） | 必选；路由专家的 Down 投影权重，对应 $W^{(2)}$，逻辑形状为 `(E, I, H)`。将重新量化后的 SwiGLU 输出映射至 $H$ 维。权重按有符号 INT4 打包。 |
| `expert_down_scale` | `[E, H]` | int64 | ND | 必选；Down 投影的权重缩放因子，对应 $s^{(2)}$。`[e, h]` 表示专家 $e$ 的第 $h$ 个输出通道的缩放因子，与 SwiGLU 输出的逐行量化因子共同用于反量化。 |
| `expert_down_assist` | `[E, H]` | float32 | ND | 必选；Down 投影的反量化补偿值。`[e, h]` 由 `expert_down_weight` 中对应通道沿 $I$ 维的权重之和及 `expert_down_scale[e, h]` 计算得到。 |
| `shared_gate_up_weight` | `[2I, H]` | BF16 | ND | 必选；共享专家的 GateUp 投影权重，对应 $W_{gu}$。前 $I$ 行为 Gate 权重，后 $I$ 行为 Up 权重。两组投影结果经 SwiGLU 得到 $I$ 维中间激活。 |
| `shared_down_weight` | `[H, I]` | BF16 | ND | 必选；共享专家的 Down 投影权重，对应 $W_d$。第 $h$ 行将 $I$ 维中间激活映射至第 $h$ 个隐藏通道，投影结果再乘以共享专家门控系数。 |
| `shared_gate_weight` | `[1, H]` | BF16 | ND | 必选；共享专家的门控权重，对应 $W_g$。与每个 token 的归一化结果进行内积运算，经 Sigmoid 得到标量门控系数。该权重独立于 SwiGLU 中的 Gate 权重。 |

### 输出

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `y` | `[T, H]` | BF16 | ND | 路由专家输出的加权和与门控后的共享专家输出之和。 |
| `residual_out` | `[T, H]` | BF16 | ND | `attention_out` 与 `residual_in` 逐元素相加得到的残差，未执行 RMSNorm。 |

返回二元组 `(y, residual_out)`，两个输出均保持输入 token 的排列顺序。传入 `out` 时，结果写入预分配的张量并返回。

### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `top_k` | int | 必选 | 每个 token 选择的路由专家数 $K$，取值为 `8` 或 `10`，不包含共享专家。 |
| `epsilon` | float | `1e-6` | RMSNorm 中加在均方值上的常数 $\varepsilon$，用于提高数值稳定性。须为 float32 可表示的有限正数。 |
| `out` | tuple 或 list | `None` | 按 `(y, residual_out)` 顺序传入两个预分配张量，形状和数据类型须与输出一致。未传入时由框架分配。 |
| `backend` | str 或 Backend | `None` | 指定 `"ascendc"` 时选择 Ascend C 后端，默认由框架自动选择。 |
| `kernel_id` | str | `None` | 指定的内核须与设备型号、输入参数及 `backend` 匹配，默认由框架自动选择。 |

## 公共约束与边界

- 所有 Tensor 须位于同一 NPU 上，采用连续的 ND 存储格式。指定 `out` 时，两个输出之间、输出与输入之间的存储空间不得重叠。
- 同一专家在 `router_weight`、路由专家权重、缩放因子和反量化补偿值中的第一维下标须保持一致。
- 路由专家和共享专家须使用相同的中间层维度 $I$。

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

原生 ACLNN 接口使用 UINT64 存储权重缩放因子，位布局与 Torch 接口一致。

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/fused_moe/add_rms_norm_moe/catlass/op_package/Ascend910B` | aot | 允许 |
| `ascendc/fused_moe/add_rms_norm_moe/catlass/op_package/Ascend910C` | aot | 允许 |

以上实现均使用 `ascendc` 后端。使用 ACLNN 接口时，FRACTAL_NZ 权重描述符的存储形状应与参数表中的五维物理形状一致。

## 图模式

Atlas A2 系列产品和 Atlas A3 系列产品均支持 NPUGraph 图捕获与重放。捕获前须使用 AOT 算子包调用一次该接口完成预热。图内调用须传入 `out=(y, residual_out)`。捕获和重放使用同一份输入、权重和输出存储。输入内容可通过原地写入更新，shape、dtype、地址、`top_k` 或 `epsilon` 变化时需要重新捕获。

```python
outputs = (y, residual_out)
options = {"top_k": 8, "epsilon": 1e-6, "out": outputs}
add_rms_norm_moe(*inputs, **options)
torch.npu.synchronize()

graph = torch.npu.NPUGraph()
stream = torch.npu.Stream()
with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=False):
    add_rms_norm_moe(*inputs, **options)

inputs[0].copy_(next_attention)
graph.replay()
torch.npu.synchronize()
```

## 精度与性能验证

精度用例及容差定义见 [cases.py](../../../flashinfer/operators/fused_moe/add_rms_norm_moe/cases.py)。[精度测试脚本](../../../tests/operators/test_add_rms_norm_moe.py) 通过公开接口执行这些用例。运行方法见 [测试目录说明](../../../tests/README.md#怎么跑)。

测试依赖 AOT 算子包和 [ACLNN Torch 适配库](../../ascendc_aot.md#原生桥与-wheel)。精度测试使用独立 CPU 参考，覆盖共享专家、带符号 INT4 的路由专家、同值路由、TopK 8 和 10。分别比较融合结果和残差。

```bash
export FLASHINFER_AOT_PATHS="$PWD/build/add-rms-norm-moe-aot"
python -B -m flashinfer.operators.testing add_rms_norm_moe matrix \
  --kernel-id ascendc/fused_moe/add_rms_norm_moe/catlass/op_package/Ascend910B
TASK_QUEUE_ENABLE=0 python -B -m examples.benchmark_add_rms_norm_moe \
  --tokens 4 8 8192 32768 --warmup 4 --samples 11
```

性能测试在同一设备上使用相同的输入、NZ 权重和量化缩放因子，对比融合算子与 TorchNPU/ACLNN 分解实现。测试在计时前完成输出校验、输入生成、权重打包和首次加载。使用 NPU Event 采样，交替执行两种实现，并记录各次耗时及中位数。默认用例中，`T=8192` 对应 `H=4096`，其余用例的 `H=2048`。
