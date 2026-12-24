# mega_gate

DeepSeek 混合专家模型（MoE）的门控路由算子，完成门控投影、专家评分、路由选择、权重归一化、共享专家追加及物理副本映射。

**支持模型：**
- DeepseekV4.1-flash

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Atlas A2 系列产品 | × |
| Atlas A3 系列产品 | × |
| Ascend950 系列 | √ |

## 接口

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
    *,
    backend=None,
    kernel_id=None,
)
```

## 功能说明

### 计算公式

以下公式按逻辑形状描述。$b(\cdot)$ 表示对应中间结果逐元素的 BF16 物化，$\odot$ 表示逐元素乘法；ND/NZ 仅改变物理存储，不改变数学关系。

设 $X$ 和 $W$ 分别为输入 `x` 和 `weight`，$r$ 为 token 索引，$i$ 为路由专家索引，$j$ 为输出列索引，均从 0 开始。根据路由优先级确定每个 token 的处理方式。常规路由、图像路由和固定路由按以下步骤计算。

**门控投影与专家评分。**

$$
\begin{aligned}
Z &= XW^{\mathsf T}, \quad Z_{r,i}=\sum_{k=0}^{K-1}X_{r,k}W_{i,k}, \\
s_{r,i} &= \sqrt{\operatorname{Softplus}(Z_{r,i})}
         = \sqrt{\ln(1+\exp(Z_{r,i}))}.
\end{aligned}
$$

**选择路由专家。** 设 $\beta$ 和 $\beta^{\mathrm{img}}$ 分别为 `bias` 和 `image_bias`；未传入 `bias` 时，$\beta$ 为零向量。图像路由使用图像偏置替代普通偏置。

$$
a_{r,i} =
\begin{cases}
s_{r,i}+\beta^{\mathrm{img}}_i, & \text{图像路由},\\
s_{r,i}+\beta_i, & \text{常规路由}.
\end{cases}
$$

设 $U^{\mathrm{in}}$ 为调用前 `unmapped_topk_idx` 中的逻辑专家索引。$I_r$ 按输出顺序记录选中的 $T$ 个路由专家索引。固定路由直接使用指定的索引，跳过排序。

$$
I_r =
\begin{cases}
U^{\mathrm{in}}_{r,:}, & \text{固定路由},\\
\operatorname{TopKIndices}(a_{r,:},T), & \text{常规路由或图像路由}.
\end{cases}
$$

**路由优先级。** 各掩码可同时传入。对每个 token 按下表从上到下依次判断，仅执行首个满足条件的分支。

| 优先级 | 生效条件 | 处理方式 |
| --- | --- | --- |
| 1 | `mask[r] == False` | 对应行的专家索引全部置为 `-1`，权重全部置为 `0`。 |
| 2 | `force_random[r] == True` | 执行随机路由，跳过固定路由和基于得分的专家选择。 |
| 3 | `fix_routing_mask[r] == True` | 按 `unmapped_topk_idx[r]` 指定的顺序计算路由专家权重。 |
| 4 | `image_token_mask[r] == True` | 使用图像偏置选择路由专家。 |
| 5 | 其余情况 | 按常规路由选择专家。 |

传入 `unmapped_topk_idx` 时，无效 token 和随机路由 token 对应的 $T$ 个逻辑专家索引均写为 `-1`。

**计算路由权重并追加共享专家。** 设 $\alpha$ 为 `routed_scaling_factor`。取选中专家未加偏置的得分 $q_{r,j}=s_{r,I_{r,j}}$，其中 $0\le j < T$。令 $L_{r,j}$ 为映射前的逻辑专家索引，$w_{r,j}$ 为对应权重。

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

**确定输出专家索引。** 设 $F$ 为 `to_physical_map`，$c$ 为 `logical_count`，$e$ 为 `ep_rank`。对每个输出位置，令 $h=L_{r,j}$。启用物理映射时，根据 token 索引、进程编号及专家的有效副本数选择副本。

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

**无效 token 和随机路由。** 设 $R_r$ 为从随机路由候选范围中不放回抽取的 $P$ 个索引，$u_{r,j}$ 为满足 $0 < u_{r,j} < 1$ 的伪随机权重。

$$
(\mathrm{topk\_idx}_{r,j},\mathrm{topk\_weights}_{r,j}) =
\begin{cases}
(-1,0), & \text{无效 token},\\
(R_{r,j},u_{r,j}), & \text{随机路由}.
\end{cases}
$$

对满足随机路由条件的 token，从候选索引范围内不放回地抽取 $P$ 个索引。同一 token 的输出索引互不重复，不同 token 可选中相同的专家。候选范围如下：

| 物理映射 | 候选索引范围 | 输出含义 |
| --- | --- | --- |
| 未启用 | `[0, N + S)` | 逻辑专家索引。 |
| 已启用 | `[0, sum(logical_count))` | 物理专家索引。直接从该连续区间抽取，不再通过 `to_physical_map` 查表。 |

随机路由为全部 $P$ 个位置生成权重，取值范围为 `(0, 1)`。权重不参与归一化，也不受 `routed_scaling_factor` 影响。启用共享专家时，随机路由仍直接生成 $P$ 个结果，不单独追加权重为 1 的共享专家。

**伪代码如下：**

```text
def mega_gate(x, weight, num_topk, use_shared_as_routed, num_shared_experts,
              routed_scaling_factor, ep_rank, scoring_func="sqrtsoftplus",
              mask=None, bias=None, image_bias=None, image_token_mask=None,
              fix_routing_mask=None, to_physical_map=None, logical_count=None,
              unmapped_topk_idx=None, force_random=None, out=None, *,
              backend=None, kernel_id=None):
    T = num_topk
    S = num_shared_experts if use_shared_as_routed else 0
    P, E = T + S, N + S
    topk_idx = empty(M, P)
    topk_weights = empty(M, P)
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
                bias_value = image_bias if image_token_mask is not None and image_token_mask[r] else bias
                logical = topk_indices(score[r] if bias_value is None else score[r] + bias_value, T)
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
| `K` | 隐藏层维度 | 正整数且为 `128` 的倍数，不超过 `2147483647` |
| `N` | 路由专家数 | 4 的倍数，`4 ≤ N ≤ 512` |
| `T` | 每个 token 选取的路由专家数 | `1 ≤ T ≤ min(N, 32)` |
| `S` | 追加的共享专家数 | `use_shared_as_routed=False` 时为 0；否则为 `1` 或 `2` |
| `P` | 每个 token 的输出专家数 | `P = T + S ≤ 32` |
| `E` | 逻辑专家总数 | `E = N + S` |
| `D` | 每个逻辑专家预留的副本数 | 正整数，由 `to_physical_map` 第二维推导 |

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `x` | `[M, K]` | bfloat16 | ND | 必选。输入 token 特征矩阵 |
| `weight` | `[N, K]` | bfloat16 | ND | 必选。门控投影权重矩阵，每行对应一个路由专家 |
| `mask` | `[M]` | bool | ND | 可选。token 有效性掩码，`True` 表示有效；未传入时所有 token 均有效 |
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
| `num_topk` | int64 | 必选 | 每个 token 选取的路由专家数 `T`，不包含共享专家 |
| `use_shared_as_routed` | bool | 必选 | 是否将共享专家追加到路由结果中 |
| `num_shared_experts` | int64 | 必选 | 共享专家数。`use_shared_as_routed=False` 时忽略，`S` 取 0 |
| `routed_scaling_factor` | float64 | 必选 | 路由专家归一化权重的缩放系数，需为有限数且绝对值不超过 float32 范围 |
| `ep_rank` | int64 | 必选 | 专家并行组内进程编号，非负整数，用于选择专家副本和生成随机数 |
| `scoring_func` | str | `"sqrtsoftplus"` | 仅支持 `"sqrtsoftplus"` |
| `out` | tuple / list | `None` | 按 `(topk_idx, topk_weights)` 顺序提供两个预分配张量，形状和数据类型须与输出表一致 |
| `backend` | str | `None` | 仅限关键字 |
| `kernel_id` | str | `None` | 仅限关键字 |

## 约束说明

- 仅支持 Ascend950 系列产品，其他 SoC 调用会报错。
- 输入、输出必须位于同一 NPU 并使用 ND 格式。除 `unmapped_topk_idx` 外，所有张量必须连续存储。
- `unmapped_topk_idx` 的列步长必须为 1；`M > 1` 时行步长必须大于等于 `T`。
- `M` 须在 `[0, 1048576]`，`K` 须为正整数且为 `128` 的倍数、不超过 `2147483647`，`N` 须为 4 的倍数且满足 `4 ≤ N ≤ 512`。
- `1 ≤ T ≤ min(N, 32)` 且 `T + S ≤ 32`。当 `use_shared_as_routed=True` 时，`S` 取 `1` 或 `2`，`T` 须能被 `S` 整除，`N` 须能被 `T/S` 整除。
- `routed_scaling_factor` 须为有限数且绝对值不超过 float32 范围；`ep_rank` 须为非负整数；`scoring_func` 仅支持 `"sqrtsoftplus"`。
- `image_bias` 和 `image_token_mask` 须同时传入或同时省略；`to_physical_map` 和 `logical_count` 须同时传入或同时省略；`to_physical_map` 必须为秩 2 且列数至少为 1。
- 传入 `fix_routing_mask` 时须同时传入 `unmapped_topk_idx`。固定路由对应行须预先填入 `T` 个有效逻辑专家索引，取值范围为 `[0, N)`。
- 可选输入张量未传入时为 `None`；各输入张量的 dtype 与形状必须与参数表一致。
