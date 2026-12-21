# lightning_indexer

Lightning Indexer 用于 LongCat 模型稀疏注意力的索引生成。一次调用返回每个 query token 的 TopK 个相关 KV 块索引与可选分数。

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

为每个 query token 从全部 key 中选取 TopK 个相关块，输出稀疏索引与可选分数，供后续 Sparse Attention 消费。计算流程：头加权 ReLU 点积得到 token 级相关性分数，经因果掩码、KV 块聚合（`kv_block_len`）与 sink/滑窗强制保留（`init_num`/`local_num`）后做 TopK。

计算公式（token `t` 对应 Index Query $Q_{index}\in\mathbb{R}^{g\times d}$，上下文 Index Key $K_{index}\in\mathbb{R}^{S_k\times d}$，逐头权重 $W\in\mathbb{R}^{g\times 1}$；$g$ 为 GQA group size，$d=128$，$S_k$ 为上下文长度）：

$$
Indices=\text{Top-}k\Big\{[1]_{1\times g}@\big[(W@[1]_{1\times S_k})\odot\text{ReLU}(Q_{index}@K_{index}^{\top})\big]\Big\}
$$

主要计算过程为：

1. **位置级打分**：query 与 key 逐 head 点积经 ReLU 过滤，按权重沿 head 维加权求和（FP32 累积），得到 token 级相关性分数：

   $$
   s[j]=\sum_{h=1}^{g} w_{h}\cdot\text{ReLU}\left(q_{h}^{\top}k_j\right)
   $$

2. **因果掩码**（`sparse_mode=3`，默认）：右下对齐下三角，token 只能看到前 $S_k - S_q + t + 1$ 个 key。右下对齐下**仅对角块部分可见**，其块平均随后被标记分覆写（见步骤 4），掩蔽部分不影响输出；**完全被掩蔽的块**不参与 TopK，索引输出为 `-1`。

3. **KV 块聚合**（`kv_block_len > 1` 时执行）：记 KV 块粒度 $B_k=\text{kv\_block\_len}$，块 `b` 覆盖 KV 位置区间 $[b\cdot B_k,\ (b+1)\cdot B_k)$。相邻 $B_k$ 个位置的分数（含掩蔽位）等权平均得到**块平均分** $\bar{s}[b]$，此后步骤 4/5 均在块分数域执行：

   $$
   \bar{s}[b]=\frac{1}{B_k}\sum_{j=b\cdot B_k}^{(b+1)\cdot B_k-1} s[j]
   $$

   此时 `sparse_indices` 输出**块号**（无效槽位填 `-1`），可由下游算子（如 BlockIndexerRearrange）按"块号 $\times B_k$ + 块内偏移"展开为位置级索引；$B_k$ 与 PA 布局下的页大小无关，聚合块定义在逻辑位置域。

4. **sink 与滑窗保留**（`init_num > 0` 或 `local_num > 0` 时叠加，以下按默认 `sparse_mode=3` 描述）：在块平均分 $\bar{s}$ 上叠加标记分，得到参与 TopK 的最终块分 $\hat{s}$。记对角块号 $b_{diag}=\left\lceil (S_k - S_q + t + 1)/B_k \right\rceil - 1$（包含该 token 可见的最后一个 key；$B_k=1$ 时以下公式退化为位置域形式）：

   $$
   \hat{s}[b]=\begin{cases}\text{FLT\_MAX} & b=b_{diag}\ \text{（对角块，当前 token 自身位置所在块，固有行为恒生效）}\\[2pt] \text{FLT\_MAX}/2 & b\in\left[0,\ \text{init\_num}/B_k\right)\ \cup\ \left[b_{diag}-\text{local\_num}/B_k,\ b_{diag}\right)\\[2pt] \bar{s}[b] & \text{其余}\end{cases}
   $$

   即：sink 为头部 $\text{init\_num}/B_k$ 个块，滑窗为对角块之前的 $\text{local\_num}/B_k$ 个块（按块对齐，故 `init_num`/`local_num` 须被 `kv_block_len` 整除）。覆写为整块替换，强制保留块此前的块平均（含掩蔽位贡献）不参与输出。钳制发生在块聚合之后、标记叠加**之前**，对全部块分数统一执行：此后除被覆写的强制保留块外，其余块（即最终仍取 $\bar{s}[b]$ 的块）均 $\le \text{FLT\_MAX}/4$，恒低于两类标记分，保证强制保留块必然入选且入选顺序确定。强制保留位计入 `sparse_count` 输出宽度：分数竞争名额为 `sparse_count − init_num/B_k − local_num/B_k − 1`（对角块）。

5. **TopK 选取与输出**：按 $\hat{s}$ 降序稳定排序取前 `sparse_count` 个，输出前将对角块从第 0 位换至可见块数末位（`valid_block − 1`，`valid_block = min(⌈可见 key 数/B_k⌉, sparse_count)`），原末位块升至第 0 位，故输出前 `valid_block` 位并非纯降序。`sparse_values` 仅在 `return_value=True` 时写入实际分数（$B_k>1$ 时为 $\bar{s}$），否则保持全零。


## 函数原型

```text
flashinfer.longcat.lightning_indexer(
    query,
    key,
    weights,
    *,
    cur_seq_lengths_query=None,
    cur_seq_lengths_key=None,
    block_table=None,
    layout_query="TND",
    layout_key="PA_BSND",
    sparse_count=2048,
    kv_block_len=1,
    q_block_len=1,
    init_num=0,
    local_num=0,
    sparse_mode=3,
    pre_tokens=9223372036854775807,
    next_tokens=9223372036854775807,
    return_value=False,
    out=None,
    backend=None,
    kernel_id=None,
)
```

公共入口 `flashinfer.longcat.lightning_indexer`。末尾三个仅关键字参数由框架统一注入，含义见 [公共入口约定](../README.md#公共入口约定)。

## 参数说明

| 参数名 | 可选/必选 | dtype | 形状或取值 |
| --- | --- | --- | --- |
| `query` | 必选 | float16 / bfloat16 | TND `[T1,N1,D]`，逐头查询向量（$Q_{index}$） |
| `key` | 必选 | float16 / bfloat16 | TND `[T2,N2,D]` 或 PA_BSND `[block_num,block_size,N2,D]`，上下文键向量 |
| `weights` | 必选 | float32 | `[T1,N1]`，逐头打分权重（$w_h$） |
| `cur_seq_lengths_query` | 可选 | int64 | `[B+1]` 累积前缀和，query 累积 token 数；TND 时必填 |
| `cur_seq_lengths_key` | 可选 | int64 | `[B+1]` 累积前缀和，key 累积 token 数；TND/PA_BSND 时必填 |
| `block_table` | 可选 | int32 | `[B, max_block_num_per_seq]`，PA 物理块映射表；PA_BSND 时必填 |
| `layout_query` | 可选 | str | 默认 `"TND"`，当前仅支持 TND |
| `layout_key` | 可选 | str | 默认 `"PA_BSND"`，支持 TND/PA_BSND |
| `sparse_count` | 可选 | int64 | 默认 `2048`，TopK 选取数量 |
| `kv_block_len` | 可选 | int64 | 默认 `1`，KV 块聚合粒度 |
| `q_block_len` | 可选 | int64 | 默认 `1`，预留参数，当前仅支持 1 |
| `init_num` | 可选 | int64 | 默认 `0`，sink 保留数量 |
| `local_num` | 可选 | int64 | 默认 `0`，滑窗保留数量 |
| `sparse_mode` | 可选 | int64 | 默认 `3`（右下对齐下三角因果），支持 0/3 |
| `pre_tokens` | 可选 | int64 | 默认 `9223372036854775807`，预留参数，当前不参与计算 |
| `next_tokens` | 可选 | int64 | 默认 `9223372036854775807`，预留参数，当前不参与计算 |
| `return_value` | 可选 | bool | 默认 `False`，是否输出 TopK 对应分数值 |

原生属性名 `block_len` 对应公共参数 `kv_block_len`。BSND 布局不声明：迁移源 tiling 按 `[B]` 逐序列校验而 kernel 按 `[B+1]` 累积差分读取，二者矛盾，不存在可正确执行的 BSND 调用。

## 输出说明

返回 `(sparse_indices, sparse_values)` 二元组。`sparse_indices` 为 TopK 块号（`kv_block_len > 1` 时），无效槽位填 `-1`，可由下游算子按 `块号 × kv_block_len + 块内偏移` 展开为位置级索引。`sparse_values` 仅在 `return_value=True` 时输出实际分数（块模式下为块内等权平均分，强制保留位置为标记值），否则保持全零。使用 `out=` 时须提供两个连续 ND 张量，存储区域不得重叠。

| 输出 | dtype | 形状 |
| --- | --- | --- |
| `sparse_indices` | int32 | `[T1,N2,K]` |
| `sparse_values` | 同 `query` | `[T1,N2,K]` |

## 维度约束

- query 仅支持 TND 布局（tiling 对 BSND 长度按 `[B]` 逐序列校验，kernel 按 `[B+1]` 累积差分读取，二者矛盾）。原生属性名 `block_len` 对应公共参数 `kv_block_len`。
- 长度张量为 INT64 累积前缀和 `[B+1]`，首元素为 0。
- `pre_tokens`/`next_tokens` 为预留参数，当前不参与计算，建议传默认值 INT64_MAX。
- `return_value=True` 时强制保留位置的 `sparse_values` 为标记值（极大常数，非真实分数）。

下表列出参数说明中给出的具体维度限制：

| 维度 | 取值范围 |
| --- | --- |
| `N1` | `[1, 64]` |
| `D` | `128` |
| `N2` | `1` |
| `block_size` | 16 的倍数，`(0, 4096]` |
| `sparse_count` | `[1, 4096]`，128 的倍数 |
| `kv_block_len` | `{1, 2, 4, 8, 16}` |
| `q_block_len` | `1` |
| `init_num` | `[0, 16]`，被 `kv_block_len` 整除 |
| `local_num` | `[0, 2048]`，被 `kv_block_len` 整除 |
| `sparse_mode` | `{0, 3}` |

## dtype 组合

共 2 组，不在表内的组合会被能力检查拒绝。列顺序为 `query`、`key`、`weights`、`cur_seq_lengths_query`、`cur_seq_lengths_key`、`block_table`、`sparse_indices`、`sparse_values`。

```text
  float16, float16, float32, int64, int64, int32, int32, float16
  bfloat16, bfloat16, float32, int64, int64, int32, int32, bfloat16
```

## 调用示例

下面使用[完整 Python 示例](../../../../csrc/kernels/models/longcat/lightning_indexer/README.md#python-调用示例)中的输入规格。`T1=256`、`N1=64`、`D=128`、`T2=512`、`N2=1`、`block_size=128`、`pages=4` 时，PA_BSND 的 key 形状为 `[4,128,1,128]`。

```python
sparse_indices, sparse_values = flashinfer.longcat.lightning_indexer(
    query, key_cache, weights,
    cur_seq_lengths_query=cu_q, cur_seq_lengths_key=cu_k,
    block_table=block_table,
    layout_query="TND", layout_key="PA_BSND",
    sparse_count=128, kv_block_len=1,
    init_num=4, local_num=32,
)
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/longcat/lightning_indexer/native/Ascend910B` | aot | 禁止 |
| `ascendc/longcat/lightning_indexer/native/Ascend910C` | aot | 禁止 |

[公共定义](../../../../flashinfer/operators/models/longcat/lightning_indexer/operator.py)将算子注册为 `longcat.lightning_indexer`。[Ascend C 后端](../../../../flashinfer/ascendc/models/longcat/lightning_indexer/implementation.py)使用 [`FiLightningIndexer` 设备实现](../../../../csrc/kernels/models/longcat/lightning_indexer/)，设备入口为 `fi_lightning_indexer`，工作区上界为 128 MiB。源码构建步骤见[环境与源码构建](../../../../csrc/kernels/models/longcat/lightning_indexer/README.md#环境与源码构建)。

## 数值验证

[接口单元测试](../../../../tests/operators/models/longcat/test_lightning_indexer_api.py)使用 PyTorch Meta 张量检查 LongCat 命名空间及导出范围、A2/A3 注册信息、输出形状和类型、`out` 复用及非法输入。该测试无需 NPU。

[设备数值测试](../../../../tests/operators/models/longcat/test_lightning_indexer.py)为 A2 和 A3 各收集 [`cases.py`](../../../../flashinfer/operators/models/longcat/lightning_indexer/cases.py) 中的 5 条用例，覆盖 TND/PA_BSND 和 TND/TND 两种布局、BF16 和 FP16、`kv_block_len=1` 和 `4`、`return_value` 开关及 `init_num`/`local_num` 组合。

在仓库根目录分别运行以下命令。第二条需要对应芯片和[源码构建环境](../../../ascendc_aot.md#源码环境准备)。

```bash
python -B -m pytest -q tests/operators/models/longcat/test_lightning_indexer_api.py
python -B tools/run_regression.py tests/operators/models/longcat/test_lightning_indexer.py
```

设备测试通过公开接口计算两个输出，逐项与 PyTorch CPU 参考结果比较，使用以下绝对和相对容差。

| 输出 | atol | rtol |
| --- | --- | --- |
| `sparse_indices` | 0.0 | 0.0 |
| `sparse_values` | 0.0 / 0.05 | 0.0 / 0.05 |

`return_value=False` 时两项均为精确匹配；`return_value=True` 时 values 用 `(0.05, 0.05)`。

验收口径见 [测试与支持声明](../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../tests/README.md#怎么跑)。
