# deepseek_v4_1.quant_sparse_lightning_indexer

DeepSeek V4.1 的分页 Decode MXFP4 稀疏索引器算子：在指定的候选 KV 块中计算 MXFP4 分数，返回按逻辑位置升序排列的 TopK token 索引。

**支持模型：**
- DeepSeek V4.1

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Atlas A2 系列产品 | × |
| Atlas A3 系列产品 | × |
| Ascend950 系列 | √ |

QSLI 仅支持 MXFP4（`qk_dtype=torch.int8`），逻辑头维 128，KV 为单头，H 取 4～32 的 4 的倍数，S 为候选块大小 8 或 16，C 为每行候选块容量，W=C×S，K 为 `topk`，取 1～4096 的整数。

实现使用 CATLASS DSL 后端，Kernel ID 为 `catlass_dsl/deepseek_v4_1/quant_sparse_lightning_indexer/Ascend950`，调用时 JIT 编译。依赖可选的 `ascend-catlass`（`pyproject.toml` 的 `catlass-dsl` extra）；`FLASHINFER_NPU_JIT_DISABLE=1` 时该实现不可用。公共入口只导出在 `flashinfer.deepseek_v4_1` 下，不注册到 `flashinfer` 顶层。

## 功能说明

QSLI 对每行给定的候选 KV 块做 MXFP4 打分并取 TopK：

1. MXFP4 解码：`q_data` 与 KV 数据每字节打包两个 E2M1 数值（低 4 位、高 4 位），每 32 个逻辑元素共用一个 E8M0 scale 字节（权重 `2^(scale-127)`）；每个头的四个 scale 字节按两个 int16 传递。
2. 每个 Query head 与候选 token 在逻辑 `D=128` 上做点积，经 ReLU 后舍入到 BF16。
3. 按 `weights` 逐头加权并累加（每步按 BF16 舍入），得到候选顺序的 BF16 分数 `[T, W]`。
4. 在有效前缀内取 `topk` 个最大分数，按逻辑位置升序输出 token 索引；每行有效输出数量为 `min(K, compact_lens)`，多余索引填 −1，分值填 −∞。
5. `return_value=True` 追加位置对应的 BF16 `[T,K]` 分值，`return_logits=True` 最后追加候选顺序的 BF16 `[T,W]` 分数，读取候选分数时只使用有效前缀。

几个要点：

- **分页 Decode**：`quant_sparse_lightning_indexer_metadata` 生成规划并在当前流上分配紧凑 KV 快照。首次调用（FIRST）收集候选 KV 写入快照，后续调用同一个 metadata 时复用快照（REUSE），可更换 Q、权重或 K；KV、页表、候选或有效长度改变后须重新创建 metadata。调用方负责同一快照的执行顺序。
- **任务划分**：Decode 根据输入所在设备的 `cube_core_num` 划分任务，每个 Cube 工作组对应两个 Vector 分段。T≤384 且 Cube 核数为 1～32 或 36 时使用融合规划。36 核使用 96 个线程覆盖 72 个分段。其余配置采用两阶段规划。

## 函数原型

```text
flashinfer.deepseek_v4_1.quant_sparse_lightning_indexer_metadata(
    context_lens, block_table, indices, page_kv, sparse_kv_block_indices,
    qk_dtype, sparse_block_kv, *, compact_lens=None,
)

flashinfer.deepseek_v4_1.quant_sparse_lightning_indexer(
    q, kv_cache, weights, metadata, *,
    topk=512, return_value=False, return_logits=False,
    backend=None, kernel_id=None,
)
```

分页 Decode 提供两个 Torch 接口。先调用 `quant_sparse_lightning_indexer_metadata` 创建携带调度信息和快照状态的 Tensor，再调用 `quant_sparse_lightning_indexer` 完成稀疏打分、TopK 和候选索引还原。输出由算子分配。metadata 需在同一进程和设备内使用。

主算子默认通过框架自动选型，也可以用 `backend="catlass_dsl"` 或完整的 `kernel_id` 指定实现。两个接口均为手写入口，输出由算子分配，不接受 `out=`。当前图能力登记为 `not_capturable`，请在 eager 模式下调用。

## 参数说明

| 参数 | 形状 | dtype | 说明 |
| --- | --- | --- | --- |
| `context_lens` | `[T]` | int32 | metadata：每行非负可见长度；`compact_lens` 省略时用于推导有效 token 数 |
| `block_table` | `[T,L]` | int32 | metadata：行内连续的页表；同请求的行对引用页须使用相同映射 |
| `indices` | `[T]` | int32 | metadata：请求编号；同请求的 Query 行须连续排列 |
| `page_kv` | 标量 | int | metadata：64 或 128 |
| `sparse_kv_block_indices` | `[T,C]` | int32 | metadata：连续的候选块索引张量。Decode 有效前缀为 `min(C, ceil(l/S))` 个唯一、严格递增且满足 `0 ≤ id*S < l` 的块号，其余位置可填 −1 或重复值 |
| `qk_dtype` | 标量 | torch.dtype | metadata：仅支持 `torch.int8`（打包 MXFP4） |
| `sparse_block_kv` | 标量 | int | metadata：候选块大小 S，8 或 16 |
| `compact_lens` | 可选 `[T]` | int32 | metadata：连续张量，记录每行有效 token 数，默认 `None`；Decode 传入时应等于有效候选块内实际可见 token 数之和 |
| `q` | `([T,1,H,64], [T,1,H,2])` | int8、int16 | 打包 MXFP4 Query 与 scale，二元组 `(q_data, q_sf)` |
| `kv_cache` | `[P,page_kv,1,68]` | uint8 | Decode：每页先排全部 K 数据，再排全部 scale；页跨度至少 `page_kv*68` 字节，页首和页跨度按 4 字节对齐；仅第 0 维允许带填充的页步长 |
| `weights` | `[T,H]` | bfloat16 | 每个头的权重 |
| `metadata` | — | — | Decode：`quant_sparse_lightning_indexer_metadata` 的返回值，携带 planner 状态与快照，须与输入同进程、同设备 |
| `topk` | 标量 | int | Decode，仅限关键字：1～4096 的整数，默认 512 |
| `return_value` | 标量 | bool | Decode，仅限关键字：追加位置对应的 BF16 分值，默认 `False` |
| `return_logits` | 标量 | bool | Decode，仅限关键字：追加候选顺序的 BF16 分数，默认 `False` |
| `backend` | 标量 | str 或 None | 仅限关键字：指定执行后端，如 `"catlass_dsl"`，默认遵循框架配置 |
| `kernel_id` | 标量 | str 或 None | 仅限关键字：指定完整 Kernel ID，`"catlass_dsl/deepseek_v4_1/quant_sparse_lightning_indexer/Ascend950"`，优先于后端选择 |

请在同一 NPU 上提供连续的 `context_lens`、`indices`、`sparse_kv_block_indices` 和显式传入的 `compact_lens`。`block_table` 的末维步长须为 1，允许行间填充。同请求的行在引用页上的映射须一致。调用方保证逻辑页在表内且物理页号落在 `[0,P)`。

长度为 `l` 的行使用前 `min(C, ceil(l/S))` 个候选块。其序列内块号唯一、严格递增且满足 `0 ≤ id*S < l`，剩余位置可填 −1 或重复值。省略 `compact_lens` 时，算子根据上下文长度和最后一个候选块推导有效长度。

## 输出说明

| 输出 | 形状 | dtype |
| --- | --- | --- |
| `indices` | `[T,K]` | int32 |
| `values` | `[T,K]` | bfloat16 |
| `logits` | `[T,W]` | bfloat16 |

默认返回 int32 `[T,K]` 索引，有效项按逻辑位置升序排列，无效项为 −1；每行有效输出数量为 `min(K, compact_lens)`。`return_value=True` 追加位置对应的 BF16 `[T,K]` 分值，无效项为 −∞；`return_logits=True` 最后追加候选顺序的 BF16 `[T,W]` 分数，读取候选分数时只使用有效前缀。返回顺序为 `indices`、`values`（如请求）、`logits`（如请求）；只返回一项时为单个 Tensor，否则为 tuple。

## 维度约束

| 维度 | 范围 | 说明 |
| --- | --- | --- |
| `H` | 4～32，步长 4 | Query 头数；KV 为单头 |
| `D` | 128 | 逻辑头维 |
| `S`（`sparse_block_kv`） | 8 或 16 | 候选块大小 |
| `page_kv` | 64 或 128 | Decode 每页 token 数 |
| Decode `C` | `page_kv/S` 的正整数倍；S=8 时 ≤2176，S=16 时 ≤1632 | 每行候选块容量，受 UB 预算约束 |
| `K`（`topk`） | 1～4096 | 最终输出槽位数，整数 |
| `T` | 正 int32 计数 | Query 总行数，受显存限制 |

Decode 的 `qk_dtype` 仅支持 `torch.int8`；`topk` 须为整数（布尔与浮点会被拒绝）；`return_value`、`return_logits` 须为 bool。

## dtype 组合

- `q_data` 为 `int8`，每字节打包两个 MXFP4 元素。`q_sf` 为 `int16`，每个头的两个元素合计承载四个 E8M0 scale 字节。
- `kv_cache` 整体为 `uint8`。每页前 `64 × page_kv` 字节存放所有 token 的 K 数据，接下来的 `4 × page_kv` 字节存放所有 token 的 scale。按页构造缓存时，请先拼接这两段再将形状设为 `[P,page_kv,1,68]`。
- `weights`、`values` 和 `logits` 为 `bfloat16`。长度、页表、请求编号、候选块号和输出索引均为 `int32`。`qk_dtype` 取 `torch.int8`。

## 调用示例

```python
import torch
from flashinfer.deepseek_v4_1 import quant_sparse_lightning_indexer, quant_sparse_lightning_indexer_metadata

def decode_twice(q, kv_cache, weights, lengths, table, request_ids, candidates, compact_lens=None):
    meta = quant_sparse_lightning_indexer_metadata(
        lengths, table, request_ids, 128, candidates, torch.int8, 8, compact_lens=compact_lens,
    )
    indices, values = quant_sparse_lightning_indexer(q, kv_cache, weights, meta, return_value=True)
    reuse = quant_sparse_lightning_indexer(q, kv_cache, weights, meta, topk=1024)
    return indices, values, reuse
```

在 DeepInfer 的稀疏 Decode 消费层，传入 `compact_lens=topk_lens` 和 `topk=self.topk_tokens`。主算子返回已还原的逻辑 token 索引。模型侧调用 `convert_kv_index`，按原始页表转换为物理槽位。

## 实现

| kernel ID | 平台 | 后端 | 编译方式 |
| --- | --- | --- | --- |
| `catlass_dsl/deepseek_v4_1/quant_sparse_lightning_indexer/Ascend950` | Ascend950（A5） | `catlass_dsl` | 调用时 JIT |

### A5 CATLASS DSL

设备 kernel 在 [`flashinfer/catlass_dsl/models/deepseek_v4_1/quant_sparse_lightning_indexer/`](../../../../flashinfer/catlass_dsl/models/deepseek_v4_1/quant_sparse_lightning_indexer/)。`_reference_sparse_metadata_tla.py` 的 `build_reference_sparse_metadata` 生成 QBlock 规划、每个 Cube 两个 Vector 分段与 split 记录；`kernels.py` 的 `allocate_reference_sparse_kv` 分配紧凑快照，`reference_sparse_logits` 运行 ring kernel（FIRST 聚集候选 KV 并打分，REUSE 从快照读）；`_deepselect_reference_tla.py` 的 `_launch_select` 启动 BF16 直方图 TopK，截断同分遵循 DeepSelect 的虚拟扫描顺序；`_restore_tla.py` 的 `restore_inplace` 把候选内位置还原为逻辑索引。当 `K=512`、`S=8`、`C=2048` 时，候选还原与 TopK 在 select kernel 的写回阶段融合；其余组合在 TopK 后执行 `restore_inplace`。

融合路径中，每行有效长度为 16384 时，扫描覆盖 8 个完整的 2048 分数页。每个非空页的入选位置已升序排列。内核在 UB 中记录每页入选区间，按页号做前缀和，在一次 SIMT 写回中还原逻辑索引并同步排列可选分值。部分可见行保留原有的短行或通用排序路径。同分截断在重排前完成。

Decode 由 `runner.py` 调度：校验输入、按行分片（`rows` 超过 `min(4096, (2^31−1)//L)` 时拆块）、维护 FIRST/REUSE 状态并组装输出；`_metadata_launch.py` 在当前 NPU 流上重新打包指针与动态参数，直接 ACL 启动，只缓存编译产物，不持有输入张量。

## 数值验证

样例与容差在 [`cases.py`](../../../../flashinfer/operators/models/deepseek_v4_1/quant_sparse_lightning_indexer/cases.py)，脚本是 [`test_quant_sparse_lightning_indexer.py`](../../../../tests/operators/models/deepseek_v4_1/test_quant_sparse_lightning_indexer.py)、[`test_quant_sparse_lightning_indexer_device.py`](../../../../tests/operators/models/deepseek_v4_1/test_quant_sparse_lightning_indexer_device.py) 和 [`test_quant_sparse_lightning_indexer_contract.py`](../../../../tests/operators/models/deepseek_v4_1/test_quant_sparse_lightning_indexer_contract.py)。CPU 参考 `golden` 独立解码 E2M1/E8M0、按页表收集候选 token、逐头做点积 → ReLU → BF16 舍入、按 `weights` 做 BF16 加权累加，再以稳定序（token 扫描顺序）取前 K 并还原为逻辑索引。

| 输出 | atol | rtol |
| --- | --- | --- |
| `indices` | 0 | 0 |
| `values` | 0 | 0 |
| `logits` | 0 | 0 |

公共数值用例共 6 组，覆盖 H∈{4,8,12,20,32}、page_kv∈{64,128}、S∈{8,16}、C∈{4,128,256,2048}、K∈{1,512,513,1024,2048,4096}。设备侧测试覆盖 planner 网格（28/32/33/36/64 个逻辑 Cube 工作组）、FIRST/REUSE 快照复用与动态 `topk`、非法 `topk`（0、4097、True、512.0）拒绝、逻辑索引顺序及可选输出组合。`test_quant_sparse_lightning_indexer_contract.py`（纯主机）覆盖公共命名空间、公共签名、注册的 kernel ID 与元数据限制。

验收口径见 [测试与支持声明](../../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../../tests/README.md#怎么跑)。
