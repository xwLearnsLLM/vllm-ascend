# mega_gate

DeepSeek 混合专家模型（MoE）的门控路由算子，完成门控投影、专家评分、路由选择、权重归一化、共享专家追加及物理副本映射。

**支持模型**

- DeepSeekV4.1-flash

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Atlas A2 系列产品 | √ |
| Atlas A3 系列产品 | √ |
| Ascend 950PR/950DT 系列产品 | √ |

## 接口

通过 `flashinfer.deepseek_v4_1.mega_gate` 调用，也可直接导入 `mega_gate`。

```python
from flashinfer.deepseek_v4_1 import mega_gate

topk_idx, topk_weights = mega_gate(
    x,
    weight,
    num_topk,
    use_shared_as_routed,
    num_shared_experts,
    routed_scaling_factor,
    ep_rank,
    scoring_func="sqrtsoftplus",
    mask=None,
    bias=None,
    image_bias=None,
    image_token_mask=None,
    fix_routing_mask=None,
    to_physical_map=None,
    logical_count=None,
    unmapped_topk_idx=None,
    force_random=None,
    out=None,
    backend=None,
    kernel_id=None,
)
```

## 功能说明

各维度的含义和取值范围见[符号与常量](#符号与常量)。

### 计算公式

设 $X$ 和 $W$ 分别为输入 `x` 和 `weight`，$r$ 为 token 索引，$i$ 为路由专家索引，$j$ 为输出列索引，均从 0 开始。根据[路由优先级](#路由优先级)确定每个 token 的处理方式。常规路由、图像路由和固定路由按以下步骤计算。

**步骤 1　门控投影与专家评分**

$$
\begin{aligned}
Z &= XW^{\mathsf T}, \quad Z_{r,i}=\sum_{k=0}^{K-1}X_{r,k}W_{i,k}, \\
s_{r,i} &= \sqrt{\operatorname{Softplus}(Z_{r,i})}
         = \sqrt{\ln(1+\exp(Z_{r,i}))}.
\end{aligned}
$$

**步骤 2　选择路由专家**

设 $b$ 和 $b^{\mathrm{img}}$ 分别为 `bias` 和 `image_bias`。未传入 `bias` 时，$b$ 为零向量。图像路由使用图像偏置替代普通偏置。

$$
a_{r,i} =
\begin{cases}
s_{r,i}+b^{\mathrm{img}}_i, & \text{图像路由},\\
s_{r,i}+b_i, & \text{常规路由}.
\end{cases}
$$

设 $U^{\mathrm{in}}$ 为调用前 `unmapped_topk_idx` 中的逻辑专家索引。$I_r$ 按输出顺序记录选中的 T 个路由专家索引。固定路由直接使用指定的索引，跳过排序。

$$
I_r =
\begin{cases}
U^{\mathrm{in}}_{r,:}, & \text{固定路由},\\
\operatorname{TopKIndices}(a_{r,:},T), & \text{常规路由或图像路由}.
\end{cases}
$$

**步骤 3　计算路由权重并追加共享专家**

设 $\alpha$ 为 `routed_scaling_factor`。取选中专家未加偏置的得分 $q_{r,j}=s_{r,I_{r,j}}$，其中 $0\le j < T$。令 $L_{r,j}$ 为映射前的逻辑专家索引，$w_{r,j}$ 为对应权重。

$$
L_{r,j} =
\begin{cases}
I_{r,j}, & 0\le j < T,\\
N+j-T, & T\le j < P.
\end{cases}
$$

$$
w_{r,j} =
\begin{cases}
\displaystyle\alpha\frac{q_{r,j}}{\sum_{\ell=0}^{T-1}q_{r,\ell}+10^{-20}}, & 0\le j < T,\\
1, & T\le j < P.
\end{cases}
$$

偏置仅参与专家选择。共享专家不参与路由权重的归一化和缩放。

**步骤 4　确定输出专家索引**

设 $F$ 为 `to_physical_map`，$c$ 为 `logical_count`，$e$ 为 `ep_rank`。对每个输出位置，令 $h=L_{r,j}$。启用物理映射时，根据 token 索引、进程编号及专家的有效副本数选择副本。

$$
\begin{aligned}
\mathrm{topk\_idx}_{r,j} &=
\begin{cases}
F_{h,\,(23333 \cdot r+e)\bmod c_h}, & \text{启用物理映射},\\
h, & \text{未启用物理映射},
\end{cases}\\
\mathrm{topk\_weights}_{r,j} &= w_{r,j}.
\end{aligned}
$$

传入 `unmapped_topk_idx` 时，将 $I_r$ 写回该张量的第 $r$ 行，不包含共享专家索引。

**无效 token 和随机路由**

无效 token 和随机路由 token 按以下规则生成全部 P 个输出。设 $R_r$ 为从[随机路由候选范围](#随机路由)中不放回抽取的 P 个索引，$u_{r,j}$ 为满足 $0 < u_{r,j} < 1$ 的伪随机权重。

$$
(\mathrm{topk\_idx}_{r,j},\mathrm{topk\_weights}_{r,j}) =
\begin{cases}
(-1,0), & \text{无效 token},\\
(R_{r,j},u_{r,j}), & \text{随机路由}.
\end{cases}
$$

### 路由优先级

各掩码可同时传入。对每个 token 按下表从上到下依次判断，仅执行首个满足条件的分支。

| 优先级 | 生效条件 | 处理方式 |
| --- | --- | --- |
| 1 | `mask[r] == False` | 对应行的专家索引全部置为 -1，权重全部置为 0。 |
| 2 | `force_random[r] == True` | 执行[随机路由](#随机路由)，跳过固定路由和基于得分的专家选择。 |
| 3 | `fix_routing_mask[r] == True` | 按 `unmapped_topk_idx[r]` 指定的顺序计算路由专家权重。 |
| 4 | `image_token_mask[r] == True` | 使用图像偏置选择路由专家。 |
| 5 | 其余情况 | 按常规路由选择专家。 |

传入 `unmapped_topk_idx` 时，无效 token 和随机路由 token 对应的 T 个逻辑专家索引均写为 -1。

### 随机路由

对满足随机路由条件的 token，从候选索引范围内不放回地抽取 P 个索引。同一 token 的输出索引互不重复，不同 token 可选中相同的专家。

| 物理映射 | 候选索引范围 | 输出含义 |
| --- | --- | --- |
| 未启用 | `[0, N + S)` | 逻辑专家索引。 |
| 已启用 | `[0, sum(logical_count))` | 物理专家索引。直接从该连续区间抽取，不再通过 `to_physical_map` 查表。 |

随机路由为全部 P 个位置生成权重，取值范围为 `(0, 1)`。权重不参与归一化，也不受 `routed_scaling_factor` 影响。启用共享专家时，随机路由仍直接生成 P 个结果，不单独追加权重为 1 的共享专家。

### 路由伪代码

下列伪代码中，`topk_indices` 返回得分最高的 T 个专家索引，`random_route` 按[随机路由](#随机路由)规则返回索引和权重。

```text
T = num_topk
S = num_shared_experts if use_shared_as_routed else 0
P, E = T + S, N + S
topk_idx, topk_weights = out if out is not None else allocate_outputs(M, P)
score = sqrt(softplus(x @ weight.T))

for r in range(M):
    if mask is not None and not mask[r]:
        topk_idx[r], topk_weights[r] = -1, 0
        logical = [-1] * T
    elif force_random is not None and force_random[r]:
        count = E if logical_count is None else sum(logical_count)
        topk_idx[r], topk_weights[r] = random_route(r, ep_rank, count, P)
        logical = [-1] * T
    else:
        if fix_routing_mask is not None and fix_routing_mask[r]:
            logical = copy(unmapped_topk_idx[r])
        else:
            b = image_bias if image_token_mask is not None and image_token_mask[r] else bias
            logical = topk_indices(score[r] if b is None else score[r] + b, T)
        q = score[r, logical]
        topk_weights[r, :T] = q / (sum(q) + 1e-20) * routed_scaling_factor
        topk_weights[r, T:] = 1
        for j, h in enumerate(concat(logical, range(N, E))):
            if to_physical_map is None:
                topk_idx[r, j] = h
            else:
                replica = (23333 * r + ep_rank) % logical_count[h]
                topk_idx[r, j] = to_physical_map[h, replica]
    if unmapped_topk_idx is not None:
        unmapped_topk_idx[r] = logical

return topk_idx, topk_weights
```

## 符号与常量

| 符号 | 含义 | 取值 |
| --- | --- | --- |
| `M` | token 数 | 由 `x.shape[0]` 推导，`0 ≤ M ≤ 1048576` |
| `K` | 隐藏层维度 | 128 的正整数倍，且不超过 2147483647 |
| `N` | 路由专家数 | 4 的倍数，`4 ≤ N ≤ 512` |
| `T` | 每个 token 选取的路由专家数 | `1 ≤ T ≤ min(N, 32)` |
| `S` | 追加的共享专家数 | `use_shared_as_routed=False` 时为 0。否则为 1 或 2 |
| `P` | 每个 token 的输出专家数 | `P = T + S ≤ 32` |
| `E` | 逻辑专家总数 | `E = N + S` |
| `D` | 每个逻辑专家预留的副本数 | 正整数，由 `to_physical_map` 第二维推导 |

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `x` | `[M, K]` | BF16 | ND | 必选。输入 token 特征矩阵 |
| `weight` | `[N, K]` | BF16 | ND | 必选。门控投影权重矩阵，每行对应一个路由专家 |
| `mask` | `[M]` | bool | ND | 可选。token 有效性掩码，`True` 表示有效，未传入时所有 token 均有效 |
| `bias` | `[N]` | float32 | ND | 可选。普通 token 的专家排序偏置 |
| `image_bias` | `[N]` | float32 | ND | 可选。图像 token 的专家排序偏置 |
| `image_token_mask` | `[M]` | bool | ND | 可选。图像 token 掩码，`True` 表示对应 token 为图像 token |
| `fix_routing_mask` | `[M]` | bool | ND | 可选。固定路由掩码，`True` 时使用 `unmapped_topk_idx` 中预先指定的逻辑专家索引，按当前得分重新计算权重 |
| `to_physical_map` | `[E, D]` | int32 | ND | 可选。逻辑专家到物理专家的映射表 |
| `logical_count` | `[E]` | int32 | ND | 可选。各逻辑专家的有效副本数，取值范围为 `[1, D]` |
| `unmapped_topk_idx` | `[M, T]` | int64 | ND | 可选。可读写张量，固定路由时提供输入索引，计算完成后原地写回映射前的路由专家索引（不含共享专家） |
| `force_random` | `[M]` | bool | ND | 可选。随机路由掩码，`True` 表示随机选取 `P` 个互不重复的专家索引并生成随机权重 |

### 输出

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `topk_idx` | `[M, P]` | int64 | ND | 选中的专家索引。启用物理映射时返回物理索引，否则返回逻辑索引 |
| `topk_weights` | `[M, P]` | float32 | ND | 与 `topk_idx` 中各元素一一对应的专家权重 |

返回二元组 `(topk_idx, topk_weights)`。传入 `out` 时，结果写入预分配的张量并返回这两个张量。`M=0` 时两个输出均为形状 `(0, P)` 的空张量。

### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `num_topk` | int | 必选 | 每个 token 选取的路由专家数 `T`，不包含共享专家 |
| `use_shared_as_routed` | bool | 必选 | 是否将共享专家追加到路由结果中 |
| `num_shared_experts` | int | 必选 | 共享专家数。`use_shared_as_routed=False` 时忽略，`S` 取 0 |
| `routed_scaling_factor` | float | 必选 | 路由专家归一化权重的缩放系数，需为 float32 范围内有限数 |
| `ep_rank` | int | 必选 | 专家并行组内进程编号，非负整数，用于选择专家副本和生成随机数 |
| `scoring_func` | str | `"sqrtsoftplus"` | 仅支持 `"sqrtsoftplus"` |

### 可选输出与实现选择

| 参数 | Python 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `out` | tuple 或 list | `None` | 按 `(topk_idx, topk_weights)` 顺序提供两个预分配张量，形状和数据类型见[输出](#输出)。 |
| `backend` | str 或 Backend | `None` | 指定执行后端，仅支持关键字传参。 |
| `kernel_id` | str | `None` | 指定算子实现，仅支持关键字传参，取值见[实现](#实现)。 |

可选输入张量的默认值均为 `None`。`backend` 和 `kernel_id` 的使用方式见[公共入口约定](../../README.md#公共入口约定)。

## 公共约束与边界

- 输入、输出必须位于同一 NPU 并使用 ND 格式。除 `unmapped_topk_idx` 外，所有张量必须连续存储。
- `unmapped_topk_idx` 的列步长必须为 1。`M > 1` 时行步长必须大于等于 `T`。
- `1 ≤ T ≤ min(N, 32)` 且 `T + S ≤ 32`。当 `use_shared_as_routed=True` 时，`S` 取 1 或 2，`T` 须能被 `S` 整除，`N` 须能被 `T/S` 整除。
- `image_bias` 和 `image_token_mask` 须同时传入或同时省略。`to_physical_map` 和 `logical_count` 须同时传入或同时省略，且 `D` 为正整数。
- 传入 `fix_routing_mask` 时须同时传入 `unmapped_topk_idx`。固定路由对应行须预先填入 `T` 个有效逻辑专家索引，取值范围为 `[0, N)`。

## 调用示例

### 追加共享专家并预分配输出

```python
import torch
import torch_npu
import flashinfer

x = torch.randn(32, 512, device="npu", dtype=torch.bfloat16)
weight = torch.randn(128, 512, device="npu", dtype=torch.bfloat16)
logical = torch.empty(32, 4, device="npu", dtype=torch.int64)
out = (
    torch.empty(32, 6, device="npu", dtype=torch.int64),
    torch.empty(32, 6, device="npu", dtype=torch.float32),
)
ids, weights = flashinfer.deepseek_v4_1.mega_gate(
    x, weight, num_topk=4, use_shared_as_routed=True,
    num_shared_experts=2, routed_scaling_factor=1.5, ep_rank=0,
    unmapped_topk_idx=logical, out=out,
)
print(ids.shape, weights.shape)  # torch.Size([32, 6]) torch.Size([32, 6])
```

### 同时使用有效性掩码、随机路由和固定路由

以下示例中，4 个 token 分别执行无效行处理、随机路由、固定路由和常规路由。每个有效 token 选择 2 个路由专家，不启用共享专家和物理映射。

```python
import torch
import torch_npu
import flashinfer

x = torch.zeros((4, 128), dtype=torch.bfloat16, device="npu")
weight = torch.zeros((4, 128), dtype=torch.bfloat16, device="npu")
bias = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float32, device="npu")
mask = torch.tensor([False, True, True, True], device="npu")
random_mask = torch.tensor([True, True, False, False], device="npu")
fixed_mask = torch.tensor([True, True, True, False], device="npu")
logical = torch.tensor([[1, 0], [1, 0], [1, 0], [1, 0]], dtype=torch.int64, device="npu")

ids, weights = flashinfer.deepseek_v4_1.mega_gate(
    x, weight, num_topk=2, use_shared_as_routed=False,
    num_shared_experts=0, routed_scaling_factor=1.5, ep_rank=0,
    mask=mask, bias=bias, fix_routing_mask=fixed_mask,
    unmapped_topk_idx=logical, force_random=random_mask,
)
print(ids, weights, logical)
```

所有专家的门控投影均为 0，未加偏置的得分相等。常规路由按偏置选择专家 3 和 2，固定路由保留指定的专家 1 和 0。两种路由中每个入选专家的权重均为 `1.5 / 2 = 0.75`。

| token 索引 | 生效分支 | `ids` | `weights` | 调用后的 `logical` |
| --- | --- | --- | --- | --- |
| 0 | 无效行 | `[-1, -1]` | `[0, 0]` | `[-1, -1]` |
| 1 | 随机路由 | `[0, 4)` 内两个不同的整数 | 两个取值在 `(0, 1)` 内的权重 | `[-1, -1]` |
| 2 | 固定路由 | `[1, 0]` | `[0.75, 0.75]` | `[1, 0]` |
| 3 | 常规路由 | `[3, 2]` | `[0.75, 0.75]` | `[3, 2]` |

## 确定性计算

通过 `torch.use_deterministic_algorithms(True)` 启用确定性计算。多个专家的排序分数相同时，不保证按专家索引顺序返回。

随机路由的伪随机序列由 `ep_rank`、当前输入中的 token 行号和输出专家数 P 确定，不受 `torch.manual_seed()` 控制。在同一设备和同一算子版本下，上述参数及候选索引范围相同时，重复调用可得到相同的随机路由结果。调整批次划分后，同一 token 的行号可能发生变化，随机路由结果也可能随之变化。

## 实现

| 后端 | 编译方式 | kernel ID |
| --- | --- | --- |
| ascendc | AOT | `ascendc/deepseek_v4_1/mega_gate/native/Ascend910B` |
| ascendc | AOT | `ascendc/deepseek_v4_1/mega_gate/native/Ascend910C` |
| ascendc | AOT | `ascendc/deepseek_v4_1/mega_gate/native/Ascend950` |
