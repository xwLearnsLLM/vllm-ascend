# HY V4 模型池化 Key 索引（pool_key_indexer）

HY V4 模型定制算子通过 `flashinfer.hy_v4` 调用。

## 产品支持情况

Ascend950（A5）推理，`ascendc` 后端。图捕获要求见 [ACL Graph](#acl-graph)。

## 功能说明

池化 Key 索引为稀疏注意力选择每个查询 token 可访问的 KV 位置，输出**请求内 token 索引**。调用方预先为每个完整池提供一个聚合后的 Key。

- **PoolKeyIndexerMetadata（元数据算子）** 根据各请求的有效查询长度、完整池数和尾部 token 数生成调度元数据（`metadata`），提供查询起始位置和分核信息。
- **PoolKeyIndexer（索引算子）** 逐行保留当前池的可见部分，按相关性选取历史整池，再将选中的池展开为 token 索引。索引算子不做池化，也不计算注意力输出。

### 长度与单位

**单请求 K 上限由 65536 提高到 262144 个完整池**。`seqused_k`、`cu_seqlens_k`、`max_seqlen_k` 以完整池计；Q 长度、尾数、`topk` 和输出索引以原始 token 计。

请求 `b` 有 $0\le G\le 262144$ 个有效完整池，每池 $1\le P\le 128$ 个 token（`pool_size`），尾数 $0\le R<P$（`pool_tail_k[b]`）。逻辑 KV 长度为 $GP+R$，连续的 $L$ 行查询与其右对齐，要求 $L\le\min(32768,GP+R)$。

`P=4` 时，262144 个原始 token 对应 `G=65536, R=0`；满长 `G=262144` 对应 `1,048,576 + R` 个 token。取 `G=262144, P=128, R=127` 时，逻辑 KV 最长为 **33,554,559** 个 token。

### 每行索引如何选取

对每个查询，从请求起点将其**因果可见的 KV 前缀**按每 $P$ 个 token 划为一个逻辑池。**当前池是该前缀的最后一个逻辑池**：前缀长度能被 $P$ 整除时，保留最后一个完整池；否则保留末尾不完整池的全部可见 token。当前池不参与历史池竞争，即使得分最低也保留。

位置、池号和行号均从 0 开始。第 $i$ 行（$0\le i<L$）的查询位置、当前池号和当前池可见长度分别为：

$$
x=GP+R-L+i,\qquad c=\lfloor x/P\rfloor,\qquad u=x-cP+1.
$$

第 $i$ 行可见区间为 $[0,x+1)$。只有严格早于当前池的历史池 $0\le j<c$ 参与评分，每池覆盖 $[jP,(j+1)P)$。当前池直接保留 $[cP,x+1)$。

`pool_tail_k[b]` 是整个请求的残尾数 $R$，而 $u$ 由查询位置逐行确定，取值为 1 至 $P$。即使 $R=0$，当前池也不为空。

### 历史池评分

所有查询头共享池向量 $k_j$。$q_h$ 是本行第 $h$ 个查询头，$w_h$ 是 `weights` 中对应的权重，$d_h^Q$ 和 $d_j^K$ 分别取自 `query_dequant_scale` 和 `key_dequant_scale`。FP8 点积以 FP32 累加，负值置零后才加权：

$$
a_0=0,\qquad a_{h+1}=\operatorname{FMA}_{32}\bigl(\max(0,q_h\cdot k_j),\operatorname{FP32}(w_h d_h^Q),a_h\bigr).
$$

按头号从 0 到 $N_1-1$ 依次做 FP32 融合乘加，再乘池的反量化系数，不额外除以 $\sqrt D$：

$$
s_j=\operatorname{BF16}\bigl(\operatorname{FP32}(a_{N_1}d_j^K)\bigr).
$$

BF16 使用 `CAST_ROUND`（就近舍入，中点远离零，如 802 → 804）。先选分数较大的池；**舍入后同分，优先选逻辑池号较小者**，与物理块号无关。

### 预算、展开与填充

**两个接口的 `topk` 都是每行 token 索引的输出宽度**，记为 $K$。为当前池预留一个整池后，选中的历史池数 $m$ 和有效索引数 $n$ 为：

$$
m=\min\bigl(c,\lfloor K/P\rfloor-1\bigr),\qquad n=mP+u.
$$

前 $mP$ 项为选中历史池展开的索引，池内递增，**池间无序**，不能按输出位置推断排名。随后追加当前池的 $u$ 项。每个池只展开一次，历史池与当前池互不重叠，有效索引不重复。历史池不足时全部选取，不再回填；预算余数和当前池未用满的位置也不补选其他 token。行末统一填 $K-n$ 个 `-1`。

**池边界示例。** 取 `pool_size=4, topk=2048`，请求有效 KV 长度为 2052，`pool_tail_k[b]=0`，查询最后 3 个 token。下列两行的当前池均为池 512，均从池 0～511 中选取 511 个历史池，共展开 2044 个索引。

| 查询位置 | 可见 KV 前缀长度 | 当前池保留的索引 | 有效索引数 | 末尾 `-1` 数量 |
| --- | --- | --- | --- | --- |
| 2049 | 2050 | `[2048, 2049]` | 2046 | 2 |
| 2051 | 2052 | `[2048, 2049, 2050, 2051]` | 2048 | 0 |

**手算例。** 两个算子均传 `topk=512, pool_size=100`。请求序列含 5 个完整池和 2 个尾部 token，只查询最后一行。此时 $x=501,c=5,u=2$，最多选 4 个历史池。若 4 个头的权重为 `[1,0,0,0]`，第一头的 Q 缩放为 2，各池 K 缩放均为 0.5，第一头对池 0～4 的点积为 `[-1,3,2,1,0]`，则分数为 `[0,3,2,1,0]`。池 0 同分胜过池 4。前 400 项覆盖位置 0～399，随后是 `[500,501]`，末尾填 110 个 `-1`（12 个余数位置和当前池未用的 98 个位置）。

## 调用规范

1. 按布局准备长度、尾数和容量。调用[元数据算子](#pool_key_indexer_metadata)生成本批次的调度元数据，无需传 Q、K 或页表。
2. 在同一流调用[索引算子](#索引算子)，将元数据算子的返回值作为 `metadata` 传入，并提供 Q、池化 K、权重、两个反量化张量及共用参数。仅分页 K 需要 `block_table`。
3. 若两个算子在不同流上执行，索引算子所在流须通过事件等待调度元数据就绪。执行期间保持输入只读；动态数据的检查方法见[设备状态](#设备状态)。

### 参数必选性

- **必传**：不可省略或传 `None`。两个算子使用相同的 `topk` 和 `pool_size`。仅元数据算子接收 `pool_tail_k`，即使所有序列都恰好整除，也须传入全零尾数向量。
- **条件必传**：表中默认值 `None` 仅表示未提供。对 TND 轴，必须传 `cu_seqlens_*`；对 BSND 轴，若有请求未用满容量，必须传 `seqused_*`，否则省略表示全部用满。分页 K 必须传 `seqused_k`，索引算子还必须传 `block_table`，即使完整池数为 0 也不例外。
- **互斥与不适用**：每个轴的 `cu_seqlens_*` 和 `seqused_*` 互斥，不适用的参数须省略或传 `None`。Q、K 独立选择长度格式；TND Q 配分页 K 时传 `cu_seqlens_q` 和 `seqused_k`。非分页禁止提供页表。
- **容量**：BSND 轴未提供 `seqused_*` 时必须指定对应的 `max_seqlen_*`。已提供逐请求长度或累计位置时可省略对应容量；显式上限仍会校验。索引算子从 Q 的秩和页表是否存在确定布局，从实际张量形状取得物理跨度。

## 符号说明

所有张量位于同一 NPU，使用连续 ND 格式。表中张量的类型用 PyTorch dtype 表示，标量使用 Python 类型，形状栏的“—”表示不适用。元数据算子的尾数、有效长度和累计位置均为一维 Tensor，每个 Tensor 的数据类型可独立选择 `torch.int32` 或 `torch.int64`。

- `B` 为请求数（1 至 256），`b` 为请求下标。`N1` 为 Q 头数（4、8、16、32 或 64），`N2` 为 K 头数（仅 1），`D` 为每头维度（仅 128）。
- `S1`、`S2` 为 BSND 每请求的 Q token 容量和 K 完整池容量；`T1`、`T2` 为 TND 打包的 Q token 总数和 K 完整池总数。
- `seqlen_q`、`seqlen_k` 分别为请求 `b` 的有效 Q token 数 $L$ 和完整池数 $G$。TND 取累计向量相邻差，重复位置表示空段。每段独立满足[单请求长度约束](#长度与单位)，尾部 token 不计入完整池数。
- PA_BBND 下，`block_num = block_table.shape[1]` 是每请求的页表宽度（1 至 16384 列），`block_size` 是每页可存放的完整池数。物理页总数另记为 `num_physical_blocks = key.shape[0]`。

### 如何读取长度向量

- `[B]` 表示一维张量有 `B` 个元素，每个请求对应一个值。第 `b` 项直接给出该请求的尾部 token 数（`pool_tail_k`）、有效查询 token 数（`seqused_q`）或完整池数（`seqused_k`）。
- `[B+1]` 表示一维张量有 `B+1` 个元素，记录 TND 打包后的请求边界。首项为 0，第 `b` 项是请求 `b` 的起点，第 `b+1` 项是其终点（不含）。两项之差是该请求的查询 token 数（`cu_seqlens_q`）或完整池数（`cu_seqlens_k`）。

例如，`B=2`、`pool_size=4` 时，`pool_tail_k=[2, 1]` 的形状是 `[2]`，表示两条请求分别有 2、1 个尾部 token。若 Q 和 K 均为 TND，`cu_seqlens_q=[0, 2, 3]` 和 `cu_seqlens_k=[0, 1, 4]` 的形状都是 `[3]`，表示两条请求分别有 2、1 个查询 token 和 1、3 个完整池。

## pool_key_indexer_metadata

### 元数据算子函数原型

```text
flashinfer.hy_v4.pool_key_indexer_metadata(
    num_heads_q,
    topk,
    pool_size,
    pool_tail_k,
    *,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    max_seqlen_q=None,
    max_seqlen_k=None,
    layout_q='BSND',
    layout_k=None,
    out=None,
    backend=None,
    kernel_id=None,
)
```

前 4 项均必传，可按位置或关键字传入。第 4 项 `pool_tail_k` 必须是 Tensor，无默认值，不能为 `None`。从 `cu_seqlens_q` 起仅接受关键字。两个算子的末尾三项见[公共入口约定](../../README.md#公共入口约定)。

### 元数据算子参数说明

| 参数 | 类型 | 形状 | 必选性或默认值 | 含义与约束 |
| --- | --- | --- | --- | --- |
| `num_heads_q` | `int` | — | 必传 | `N1`，4、8、16、32 或 64。 |
| `topk` | `int` | — | 必传 | 每行 token 索引数，512、1024 或 2048，与索引算子输出宽度一致。 |
| `pool_size` | `int` | — | 必传 | 每个完整池 1 至 128 个原始 token。 |
| `pool_tail_k` | `torch.int32` 或 `torch.int64` | `[B]` | 必传 | 第 4 个位置参数或同名关键字。向量长度确定请求数 `B`。每请求尾部 token 数为 `0..pool_size-1`，整除时填 0。`seqlen_q <= seqlen_k * pool_size + pool_tail_k[b]`。 |
| `cu_seqlens_q` | `torch.int32` 或 `torch.int64` | `[B+1]` | 条件必传，`None` | 仅 TND Q 必传。累计查询 token 数从 0 非递减至 `T1`，相邻差为 0 至 32768 个 token。 |
| `cu_seqlens_k` | `torch.int32` 或 `torch.int64` | `[B+1]` | 条件必传，`None` | 仅 TND K 必传。累计完整池数从 0 非递减至 `T2`，相邻差为 0 至 262144 个完整池。 |
| `seqused_q` | `torch.int32` 或 `torch.int64` | `[B]` | 条件必传，`None` | 仅 BSND Q 使用。每请求 1 至 `S1` 个查询 token，省略取 `S1`。 |
| `seqused_k` | `torch.int32` 或 `torch.int64` | `[B]` | 条件必传，`None` | 每请求 0 至 262144 个完整池，不超过可用容量。PA_BBND 必传，BSND 省略取 `S2`，TND 禁用。 |
| `max_seqlen_q` | `int` | — | 条件必传，`None` | 单请求上限 1 至 32768 个 token。BSND 指定时须等于 `S1`，未传 `seqused_q` 时必填；TND 限制每段。省略时按每请求最多 32768 个 token 校验。 |
| `max_seqlen_k` | `int` | — | 条件必传，`None` | 单请求上限 0 至 262144 个完整池。BSND 指定时须等于 `S2`，未传 `seqused_k` 时必填。TND 限制每段，PA_BBND 不得超过 `block_num * block_size`。 |
| `layout_q` | `str` | — | `'BSND'` | BSND 用 `seqused_q`；TND 用 `cu_seqlens_q`。 |
| `layout_k` | `str` | — | `None` | `None` 表示与 Q 相同；非分页须与 Q 相同，分页指定 `'PA_BBND'`。 |
| `out` | `torch.int32` Tensor 或单元素 `tuple` / `list` | `[2176]` | `None` | 预分配的调度元数据张量或仅含该张量的序列；省略由框架分配。 |
| `backend` | `str` 或 `Backend` | — | `None` | 默认由框架路由，可指定 `'ascendc'`。 |
| `kernel_id` | `str` | — | `None` | 默认由框架选择，可指定[实现](#实现)表中的元数据算子标识。 |

### 元数据算子输出说明

返回同设备上的连续张量 `metadata`。指定 `out` 时返回预分配的张量。

| 输出 | 类型 | 形状 | 说明 |
| --- | --- | --- | --- |
| `metadata` | `torch.int32` | `[2176]` | 调度元数据。`metadata[1]` 为状态，0 表示就绪，2 表示长度、前缀或尾数非法。 |

状态非零时不可使用该张量。调度元数据就绪不代表页表有效，仍须检查[索引算子的设备状态](#设备状态)。

元数据算子在设备上确定查询起点并分配行任务。按 K 分片时，计划还指定分片范围和归并核组。详见[调度策略](#调度策略)。请勿自行构造或修改调度元数据。

<a id="主算子"></a>

## 索引算子

### 函数原型

```text
flashinfer.hy_v4.pool_key_indexer(
    query,
    key,
    weights,
    query_dequant_scale,
    key_dequant_scale,
    topk,
    pool_size,
    metadata,
    *,
    block_table=None,
    out=None,
    backend=None,
    kernel_id=None,
)
```

前 8 项均必传，可按位置或关键字传入。第 8 项 `metadata` 必须是 Tensor，无默认值，不能为 `None`。从 `block_table` 起仅接受关键字。四维 Q 为 BSND，三维 Q 为 TND。提供页表时 K 为 PA_BBND，否则与 Q 同布局。

### 参数说明

| 参数 | 类型 | 形状 | 必选性或默认值 | 含义与约束 |
| --- | --- | --- | --- | --- |
| `query` | `torch.float8_e4m3fn` | BSND `[B,S1,N1,D]`；TND `[T1,N1,D]` | 必传 | `1 <= S1 <= 32768`，`1 <= T1 <= 32768*B` 个 token。 |
| `key` | `torch.float8_e4m3fn` | BSND `[B,S2,N2,D]`；TND `[T2,N2,D]`；PA_BBND `[num_physical_blocks,block_size,N2,D]` | 必传 | 每完整池一个 Key。`0 <= S2 <= 262144`，`0 <= T2 <= 262144*B`，零容量仍传空张量。分页 `1 <= num_physical_blocks <= 2**24`，`block_size` 为每页 16 至 1024 个完整池，须为 16 的倍数。 |
| `weights` | `torch.float32` | BSND `[B,S1,N1]`；TND `[T1,N1]` | 必传 | 每个 Q token 的逐头权重。 |
| `query_dequant_scale` | `torch.float32` | BSND `[B,S1,N1]`；TND `[T1,N1]` | 必传 | 逐 token、逐头的 Q 反量化系数，与 `weights` 相乘。 |
| `key_dequant_scale` | `torch.float32` | BSND `[B,S2,N2]`；TND `[T2,N2]`；PA_BBND `[num_physical_blocks,block_size,N2]` | 必传 | 逐池 K 反量化系数，在各头累加后相乘。与 K 使用相同块映射或匹配的空形状。 |
| `topk` | `int` | — | 必传 | 每行 token 索引数，512、1024 或 2048，与元数据算子相同。 |
| `pool_size` | `int` | — | 必传 | 每池 1 至 128 个原始 token，与元数据算子一致。 |
| `metadata` | `torch.int32` | `[2176]` | 必传 | 第 8 个位置参数或同名关键字。元数据算子为本批次返回的调度元数据，只读，不能为 `None`。 |
| `block_table` | `torch.int32` | `[B,block_num]` | 条件必传，`None` | 仅 PA_BBND 必传，其他布局禁用。`1 <= block_num <= 16384`，已用物理页号在 `[0,num_physical_blocks)`。即使 `seqlen_k=0` 仍须分配物理页和页表。 |
| `out` | `tuple` 或 `list`，依次包含 `torch.int32` 和 `torch.float32` 张量 | 第一项：BSND `[B,S1,topk]` 或 TND `[T1,topk]`；第二项：`[0]` | `None` | 依次提供索引和空值张量，省略由框架分配。 |
| `backend` | `str` 或 `Backend` | — | `None` | 默认由框架路由，可指定 `'ascendc'`。 |
| `kernel_id` | `str` | — | `None` | 默认由框架选择，可指定[实现](#实现)表中的索引算子标识。 |

分页时，即使 Q 为 TND，K 也按请求分别计数。每请求使用前 `ceil(G / block_size)` 列，不能超过 `block_num`，尾数不占页。`G=262144` 时，每页 16 池需 16384 列，每页 128 池需 2048 列。逻辑池 `j` 的 Key 位于 `key[block_table[b, j // block_size], j % block_size]`。

### 输出说明

返回二元组 `(sparse_indices, sparse_values)`。使用 `out` 时也须提供第二个空张量。TND 只拼接查询行，各请求的索引仍从 0 开始；分页输出也不是物理地址。

| 输出 | 类型 | 形状 | 说明 |
| --- | --- | --- | --- |
| `sparse_indices` | `torch.int32` | BSND `[B,S1,topk]`，TND `[T1,topk]` | 请求内 token 索引，空位及 BSND 无效 Q 行填 `-1`。 |
| `sparse_values` | `torch.float32` | `[0]` | 空张量。 |

## 调用示例

BSND 示例按位置传入尾数和计划，分页示例使用同名关键字。两次调用的预算和池大小须一致。设备状态检查在图捕获外执行。

### BSND 示例

一个完整池和两个尾 token，查询最后两行。

```python
import torch
import torch_npu
import flashinfer
from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import check_status, validation_status

q = torch.ones(1, 2, 4, 128).to(torch.float8_e4m3fn).npu()
k = torch.ones(1, 1, 1, 128).to(q.dtype).npu()
w = torch.ones(1, 2, 4, device='npu', dtype=torch.float32)
tail = torch.tensor([2], device='npu', dtype=torch.int32)
topk, pool_size = 512, 4
metadata = flashinfer.hy_v4.pool_key_indexer_metadata(
    4, topk, pool_size, tail, max_seqlen_q=2, max_seqlen_k=1,
)
assert metadata[1].item() == 0
status = metadata.new_empty((32, 16))
with validation_status(status):
    idx, values = flashinfer.hy_v4.pool_key_indexer(
        q, k, w, w.clone(), w.new_ones((1, 1, 1)), topk, pool_size, metadata,
    )
check_status(status)
assert idx.shape == (1, 2, 512) and values.numel() == 0
assert idx[0, :, :7].cpu().tolist() == [
    [0, 1, 2, 3, 4, -1, -1], [0, 1, 2, 3, 4, 5, -1],
]
```

### TND 查询与分页 K 示例

两条请求分别查询 2、1 行。第一条只有两个尾 token；第二条有一个完整池和一个尾 token。Q 使用累计位置 `[0,2,3]`，分页 K 使用非累计池数 `[0,1]`。

```python
import torch
import torch_npu
import flashinfer
from flashinfer.ascendc.models.hy_v4.pool_key_indexer.runner import check_status, validation_status

q = torch.ones(3, 4, 128).to(torch.float8_e4m3fn).npu()
k = torch.ones(2, 16, 1, 128).to(q.dtype).npu()
w = torch.ones(3, 4, device='npu', dtype=torch.float32)
cu = torch.tensor([0, 2, 3], device='npu', dtype=torch.int32)
common = dict(topk=512, pool_size=4)
metadata = flashinfer.hy_v4.pool_key_indexer_metadata(
    4, **common, pool_tail_k=cu.new_tensor([2, 1]),
    cu_seqlens_q=cu, seqused_k=cu.new_tensor([0, 1]), layout_q='TND', layout_k='PA_BBND',
)
assert metadata[1].item() == 0
status = metadata.new_empty((32, 16))
with validation_status(status):
    idx, values = flashinfer.hy_v4.pool_key_indexer(
        q, k, w, w.clone(), w.new_ones((2, 16, 1)),
        **common, metadata=metadata, block_table=cu.new_tensor([[1], [0]]),
    )
check_status(status)
assert idx.shape == (3, 512) and values.numel() == 0
assert idx[:, :6].cpu().tolist() == [
    [0, -1, -1, -1, -1, -1], [0, 1, -1, -1, -1, -1], [0, 1, 2, 3, 4, -1],
]
```

## ACL Graph

`metadata` 是生成时的快照。**调用方负责判定失效并重新生成**：批次顺序、布局、容量、头数、`pool_size`、`topk`、各请求长度、累计位置或 `pool_tail_k` 变化时均须更新。索引算子不再读取这些动态向量，无法发现同形状下的内容变化，状态正常也不代表快照仍适用。仅更新 Q、K、权重、反量化系数或合法页表映射无需重新生成。

在非默认流上用相同参数预热后，用 `torch.npu.graph` 捕获调用。保留图、输入、调度元数据、状态缓冲区和输出。固定地址、形状、类型、布局、标量及可选参数组合；改变这些条件时重新捕获。

- 联合捕获两个算子时，在图中将元数据算子的输出传给索引算子的 `metadata` 参数。回放前原址更新共用的长度向量及 `pool_tail_k`。TND 可调整请求分界，但累计末项须等于物理总长；分页 K 更新非累计的 `seqused_k`。
- 仅捕获索引算子时，长度或尾数改变后须在回放前重新调用元数据算子，将结果写入原 `metadata` 缓冲区。改变 `topk` 或 `pool_size` 须重新生成调度元数据并重新捕获。
- 示例中的 `.item()`、`check_status` 和 CPU 断言只能在捕获外执行。见[图回归测试](../../../../tests/operators/models/hy_v4/pool_key_indexer/test_pool_key_indexer_graph.py)。

## 实现

| kernel_id | 构建方式 | 用途 |
| --- | --- | --- |
| `ascendc/hy_v4/pool_key_indexer_metadata/native/Ascend950` | AOT | 生成包含查询起点和分核信息的调度元数据 |
| `ascendc/hy_v4/pool_key_indexer/native/Ascend950` | AOT | 根据调度元数据计算请求内 token 索引 |

### 调度策略

**模型分页解码**：BSND Q、PA_BBND K，每请求有效 `Q=6` 行，`N1=16, D=128, pool_size=4, topk=2048`。`B=1..256`、`block_num=1..16384`、每请求 `G` 至 262144 的所有合法组合均走 Fast。传 `seqused_q` 时可省略 `max_seqlen_q`，按 Q 的物理跨度寻址，未使用的行填 `-1`。

按批内最大**有效完整池数** $G_{\max}=\max_b G_b$ 选择调度，预留容量和页表宽度不决定分支。任一请求超过 65536 池即为超长批次。

| 批量 | $G_{\max}\le 65536$ | $65536<G_{\max}\le 262144$ |
| --- | --- | --- |
| B=6/7 | 固定 4 槽 | 固定 4 槽 |
| B=8 | 保留原 B=8 调度 | 固定 4 槽 |
| B=16 | 保留原 B=16 调度 | 6 行直写 |
| 其余批量（含 B=1、32） | 6 行直写 | 6 行直写 |

- **固定 4 槽**：每请求预留 4 个核槽，沿 K 分 4 片后归并；候选不足的请求仅用单片直写。B=6/7 的 4 份候选列表存放在输出行内，[主算子 Host](../../../../csrc/kernels/models/hy_v4/pool_key_indexer/op_host/pool_key_indexer_host.cpp) 仅申请 `SyncAll` 所需的系统 workspace。
- **6 行直写**：每核按 `for (b = core; b < B; b += 32)` 处理请求，每次写出该请求全部 6 行，不分 K、无需归并。此 Fast 计划以 `metadata[14]=1` 标识，`Cores=32, Tasks=B, RowTile=6`，容量字段位于 `metadata[2064]`，无任务表。

**B=1 预填充**：Q、K 均为 BSND，`N1=16, D=128, pool_size=4, topk=2048`。有效查询行数 $L$ 和有效完整池数 $G$ 满足 $8\le L\le S_1\le 32768$、$\lfloor L/4\rfloor\le G\le 65536$ 且 $L\le 4G+R$ 时走 Fast。`G = L // 4` 时须有 `R >= L % 4`，例如 `L=S1=32768, G=8192, R=0` 也走 Fast。没有历史池的行只输出当前池的可见前缀，其余位置填 `-1`。

每次 Cube 启动处理 8 行。调度器按需将每个任务的启动次数上限设为 1、2、4、8 或 16，长 Q 每个任务最多打包 16 次启动（共 128 行）。每次启动按该组末行可见的历史池数独立选择紧凑单窗口（≤6144）、宽单窗口（6145 至 9216）或多窗口（>9216），组内逐行截断。末尾不足 8 行按单行处理。

其他合法输入（如 TND、分页解码有效行数不全为 6、BSND 预填充时 $L<8$ 或 $G>65536$）走 General。General 计划中只要一个请求超过 65536 池，整批都不分 K。

[计划布局](../../../../csrc/kernels/models/hy_v4/common/pool_key_indexer_plan.h)仍为 Fast v6、General v5，共用 `int32[2176]`。两个算子须配套升级，升级后重新生成计划并重新捕获图。

## 数值验证

HY V4 典型网络取 `N1=16, D=128, pool_size=4, topk=2048`。**这里的 32K 是示例 K 长度（32768 个完整池），不是 K 上限**。尾数为零时对应 131072 个原始 token，BSND 预填充查询最后 4096 行，末行的当前池为 `[131068, 131069, 131070, 131071]`。

- BSND 预填充：动态用例将 1008、1824、2256、3488 行与 10 种池数组合。`Q=4096, R=0` 另测 `G=31248、32768、33231、33282`，末个 token 索引依次为 124991、131071、132923、133127。`G=31248` 的最后一个 128 池块仅含 16 池。
- PA 解码：既有 `B=8/16, Q=6` 精度用例遍历全部合法页大小；随机页表长序列用例将每页 `16/128` 池与 `G=32768/33231/33282` 交叉组合，共 12 档，含未满末页。
- [通用路径](../../../../tests/operators/models/hy_v4/pool_key_indexer/test_pool_key_indexer_general.py)：检查逻辑池号 ≥65536 时的选择、TND 多段的请求内索引，以及每页 16 池、表宽 16384、`G=262144, P=128, R=127` 的分页边界。

对照 [CPU 参考实现](../../../../flashinfer/operators/models/hy_v4/pool_key_indexer/cases.py) 时，逐行检查历史池成员及重复次数、池内连续性、当前池可见部分及 `-1` 的位置。所有分数相同且历史超过预算时，应选中从池 0 开始的前 `topk // pool_size - 1` 个池。

### 设备状态

动态检查在当前流执行，默认不回读到 Host。非法设备数据不保证抛出 Python 异常。检测到错误时丢弃本次结果，不能通过索引中的 `-1` 判断调用是否成功。

| 来源 | 状态 | 含义 |
| --- | --- | --- |
| 元数据算子输出 | `metadata[1] == 2` | 长度、前缀或尾数非法。 |
| 索引算子状态缓冲区 | `-2` | 长度或调度元数据非法。 |
| 索引算子状态缓冲区 | `-3` | 页号或容量非法。 |
| 索引算子状态缓冲区 | `-4` | 调度元数据与当前物理容量不匹配。 |
| 索引算子状态缓冲区 | `-5` | PA 计划缺少 `block_table`，或非分页计划误传了 `block_table`。 |

参数缺失或互斥关系可由布局和形状确定时，入口直接报错。四维 K 的形状可能同时符合 BSND 和 PA，此时只能在设备上检查计划。请按示例绑定 `validation_status`，在调用或图回放完成后执行 `check_status`；仅调用索引算子不会同步抛出设备错误。

为每个在途调用绑定独立的状态缓冲区。该缓冲区必须是与输入位于同一设备的连续张量，数据类型为 `torch.int32`，形状为 `[32,16]`，不得与输入或输出共享存储。`check_status` 会同步并在检测到负值时抛出 `ValueError`。捕获时将 `validation_status` 包在图捕获上下文外，回放后检查。

### 测试

在 Ascend950 上按[测试指南](../../../development/testing.md)准备两个 AOT 包和适配器，验证数值、必传参数和图回放：

```bash
python -B -m pytest -q tests/operators/models/hy_v4/pool_key_indexer/
```

## 长序列性能矩阵

Ascend950DT（物理卡 4，进程内 0）、CANN 9.3.0 实测：**12 档同质解码均通过精度检查和默认主核门限**（PKI / QLIV2 ≤ 1）。仅 `B=6, G=65536` 触发反序复测，两轮合并 62 对主核样本后，中位数相差 0.055 µs，接近持平。

[性能脚本](../../../../tests/operators/models/hy_v4/pool_key_indexer/perf_pool_key_indexer_network.py)使用相同的 FP8 输入和随机页表（种子 950），固定 BSND Q、PA_BBND K、`Q=6, N1=16, N2=1, D=128, P=4, block_size=128`。批内每请求完整池数 `G` 相同，`R=b % 4`。`G=32768/65536/262144` 对应 `block_num=256/512/2048`。PoolKeyIndexer（PKI）输出 2048 个 token 索引槽位，CANN QuantLightningIndexerV2（QLIV2，`mask_mode=3, cmp_ratio=4`）返回最多 512 个可见完整池的池号，分别按各自语义对照 CPU 参考。

每轮预热 8 对、交错采样 31 对。下表为每批设备耗时中位数（µs），比值均为 PKI / QLIV2。

- **主核**：预生成计划，仅计索引核。只有主核比参与门限判定。
- **组合**：另采 31 对，按提交顺序匹配每次调用的元数据核（含 QLIV2 的 AICPU 核）与索引核，逐次相加后取中位数。不计 Host 提交间隔或同步等待，不代表端到端延迟。

| G | B | PKI 主核 | QLIV2 主核 | 主核比 | PKI 组合 | QLIV2 组合 | 组合比 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32768 | 6 | 29.72625 | 31.026 | 0.95811 | 33.562 | 63.007 | 0.53267 |
| 32768 | 7 | 29.462 | 35.206 | 0.83685 | 33.838 | 67.909 | 0.49828 |
| 32768 | 8 | 30.195 | 39.562 | 0.76323 | 39.086 | 72.77125 | 0.53711 |
| 32768 | 32 | 98.555 | 139.657 | 0.70569 | 103.15025 | 176.638 | 0.58396 |
| 65536 | 6 | 52.3205 | 52.3755 | 0.99895 | 55.814 | 86.90325 | 0.64225 |
| 65536 | 7 | 51.79025 | 61.10925 | 0.84750 | 56.77725 | 96.17825 | 0.59033 |
| 65536 | 8 | 52.423 | 66.25625 | 0.79122 | 61.50025 | 101.07525 | 0.60846 |
| 65536 | 32 | 201.47725 | 307.73525 | 0.65471 | 206.52325 | 343.8705 | 0.60058 |
| 262144 | 6 | 197.55025 | 240.05125 | 0.82295 | 201.669 | 289.97825 | 0.69546 |
| 262144 | 7 | 200.64725 | 288.27825 | 0.69602 | 204.903 | 341.32525 | 0.60032 |
| 262144 | 8 | 202.41625 | 306.34925 | 0.66074 | 207.73925 | 367.73225 | 0.56492 |
| 262144 | 32 | 777.02175 | 1210.67325 | 0.64181 | 781.93175 | 1246.041 | 0.62753 |

### B=8 → B=32 的单请求摊销与吞吐

每请求计一次 Q6 解码。以每批设备耗时中位数 $T$（µs）折算，单请求摊销为 $T/B$，吞吐为 $1000B/T$ 千请求/秒，不含排队、主机提交和同步等待。

| G | 口径 | 摊销（µs/请求） | 吞吐（千请求/秒） | 吞吐变化 |
| ---: | :--- | ---: | ---: | ---: |
| 32768 | PKI 主核 | 3.774 → 3.080 | 264.94 → 324.69 | +22.55% |
| 65536 | PKI 主核 | 6.553 → 6.296 | 152.60 → 158.83 | +4.08% |
| 262144 | PKI 主核 | 25.302 → 24.282 | 39.52 → 41.18 | +4.20% |
| 32768 | PKI 组合 | 4.886 → 3.223 | 204.68 → 310.23 | +51.57% |
| 65536 | PKI 组合 | 7.688 → 6.454 | 130.08 → 154.95 | +19.12% |
| 262144 | PKI 组合 | 25.967 → 24.435 | 38.51 → 40.92 | +6.27% |
| 32768 | QLIV2 主核 | 4.945 → 4.364 | 202.21 → 229.13 | +13.31% |
| 65536 | QLIV2 主核 | 8.282 → 9.617 | 120.74 → 103.99 | −13.88% |
| 262144 | QLIV2 主核 | 38.294 → 37.834 | 26.11 → 26.43 | +1.22% |

### 复现 12 档同质解码

```bash
PKI_PERF_PAIRS=31 PKI_PERF_MAX_RATIO=1.0 python -B -m pytest -qs --soc A5 \
  tests/operators/models/hy_v4/pool_key_indexer/perf_pool_key_indexer_network.py \
  -k '(b6 or b7 or b8 or b32) and page128-longkv and (g32768 or g65536 or g262144)'
```

去掉 `-k` 运行全部性能用例。`-k longkv` 还包括既有 B=8/16 的 12 档，与同质矩阵共用 `B=8, page=128, G=32768` 一档。`-k sweep` 选取 B=8/16、每页 16/32/64/128 池的 8 档长短混排；`-k omitmax` 选取省略 PKI 查询容量的两档。

结果写入 `PKI_PERF_DIR`（默认 `build/pki-perf`）下各场景目录的 `summary.json`。`median_us`、`ratio` 记录主核中位数与比值；`metadata_and_main_median_us`、`metadata_and_main_ratio` 记录组合结果，`metadata_and_main_samples_us`、`joint_device_kernels_us` 保留组合样本和核明细。另设 `PKI_PERF_MAX_RATIO=0.8` 可检查 80% 挑战目标，临界复测随门限调整。
