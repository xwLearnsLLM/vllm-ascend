# hisparse_fused_scatter_copy_quant_sparse_flash_attention

HiSparse 融合回填与稀疏注意力算子（Copy-SFA）。一次 AI Core 任务按回填计划将 DRAM 中的
KV 行写入 HBM 热缓存，并在每路 Query 的 TopK 集合上计算稀疏 MLA 注意力。算子原地改写
`hbm_kv_bytes`，返回一个 `[T, H, 512]` 的新张量。

**支持模型：**
- GLM V5

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Atlas A2 系列产品 | × |
| Atlas A3 系列产品 | √ |
| Ascend950 系列 | √ |

后端为 `ascendc`，以 AI Core 任务执行：AI Core 是昇腾设备上做矩阵和向量计算的处理单元，任务用
Ascend C 编写，按 cube（矩阵单元）与 vector（向量单元）1:2 的混合任务下发。两个 SoC 各编一份设备
源码（arch22 对应 Ascend910C，arch35 对应 Ascend950），差别见“实现”。仅支持 AOT 交付（算子包预先
交叉编译、随 wheel 发布），缺包时禁止 JIT 回退（运行时现场编译）。

## 功能说明

HiSparse 是本模型解码阶段使用的 KV 分层方案（搬自 vllm-ascend，来源提交见“数值验证”）：请求的
KV 序列一部分留在设备 HBM 里，其余卸载到主存 DRAM。链路是 PreQLIH → QLIH → 本算子 →
PostQLIH：QLIH 是融合量化 Lightning Indexer 命中算子，给每路 Query 选出 TopK 个源 Token、标出
其中不在 HBM 热缓存里的缺失项，并把本步要搬的 Token 写成回填计划；本算子执行回填并做注意力；
PostQLIH 随后更新槽位映射。先解释名词：

- **源 Token 与源 ID**：请求 KV 序列里的一个 token，用它在序列里的下标（源 ID）标识。
- **页与页表**：KV 缓存按页存放，一页 `P` 个 Token（`P` 是 1 到 4096 的二次幂）。页表把请求的
  逻辑页号翻成物理块号，一张表 `[B, W]` 一行一个请求。本算子用三张：`source_block_table` 指向
  DRAM 里的卸载页，`resident_block_table` 指向 HBM 里常驻的页（不参与回填），`hot_block_table`
  指向 HBM 热缓存页。
- **打包 KV 行**：一个 Token 的 KV 在缓存里占 656 字节：512 字节 latent（Ascend910C 存 int8，
  Ascend950 存 FP8 E4M3FN；每 128 个元素共用一个 float32 反量化系数，共 4 个、合计 16 字节）加 128 字节
  bf16 的 RoPE 部分（64 个元素）。DRAM 和 HBM 里的行格式相同，回填就是按字节整行拷贝。
- **热缓存与槽位（slot）**：每个请求在 HBM 里的一块缓存。槽位是请求热缓存内的逻辑行号：
  `slot // P` 是逻辑页号，经 `hot_block_table` 翻成物理块；`slot % P` 是页内行号。
- **TopK 与缺失项**：`topk_src_ids`、`topk_dst_slots` 每路 Query 2048 项，是 QLIH 选中的源 Token
  及其热缓存槽位；前 `topk_miss_counts` 项是缺失项，即源 Token 还不在热缓存里。
- **回填计划**：`copy_src_ids`、`copy_dst_slots`、`copy_counts`，列出每个请求本步要从 DRAM 搬进
  热缓存的（源 ID，目标槽位）配对及有效项数，由 QLIH 规划。
- **`is_first_fill` 传 0**：Demand Fill 下这个标志恒为 0（见 [IndexerHit](hisparse_fused_quant_lightning_indexer_hit.md)
  的“对接 Copy-SFA”一节）。PreQLIH、QLIH、PostQLIH 都不输出它，调用方传形状同
  `actual_seq_lengths_query` 的全零 INT32 张量。标志为 1 的请求先执行完整回填再计算（见“计算步骤”第 2 步），
  只有需要整份回填的调用方才置 1。
- **稳态回填** 使用同一请求所有 Query 的缺失并集。多个 Query 共享的缺失项必须指向同一热槽位，
  在计划里只出现一次。QLIH 的二维计划可通过 `unsqueeze(1)` 得到本算子需要的视图。

### 符号

| 符号 | 含义 | 取值 |
| --- | --- | --- |
| `B` | 请求数（批次行数） | `actual_seq_lengths_query.shape[0]`，`1 ≤ B ≤ ⌊(2^31 − 1) / 16⌋` |
| `T` | Query 行数（每路 Query 一行） | `query.shape[0]`，`1 ≤ T ≤ 16 × B` |
| `H` | 注意力头数 | `query.shape[1]`，二次幂，`1 ≤ H ≤ 128` |
| `P` | 页长（一页的 Token 数） | `hbm_kv_bytes.shape[1]`，二次幂，`1 ≤ P ≤ 4096` |
| `W` | 页表列数 | 三张页表的 `shape[1]`，`1 ≤ W ≤ 2^31 − 1` |
| `N_hbm`、`N_dram` | HBM、DRAM 的物理块数 | `hbm_kv_bytes.shape[0]`、`dram_kv_bytes.shape[0]`，`1 ≤ N ≤ 2^32 − 1` |
| `K` | TopK 容量 | 2048 |
| `C` | 回填计划容量 | 32768 |

### 计算步骤

1. **读路由**。每次启动都在设备上读 `copy_counts`、`is_first_fill`、`topk_miss_counts`、
   `actual_seq_lengths_query`、`actual_seq_lengths_key`，所以图回放时换一份元数据就能换路线。按
   批次行累加 Query 结束位置，遇到补齐行（结束位置为 0 或与上一行相同）即停；之前的行是有效
   请求。校验不过（某行结束位置不严格递增或超过 `T`、单请求超过 16 路 Query、计划项数不在
   `[0, 32768]`、完整回填标志不是 0 或 1、KV 长度小于本行 Query 数）时整个任务直接返回，不写任何
   输出。
2. **确定回填时机**。比较每个有效请求的 `copy_counts`。Ascend910C 和 Ascend950 专用流水上限为 1024，
   Ascend950 通用实现上限为 512。任一请求超过上限，整批先搬完再计算。
   等于上限时仍允许交织执行。`is_first_fill=1` 的请求始终先执行完整回填。
3. **执行回填**。源 ID 通过 `source_block_table` 定位 DRAM 行，目标槽位通过 `hot_block_table`
   定位 HBM 行，每次按 656 字节整行搬运。Ascend950 专用流水将稳态计划分给向量核，允许回填
   和注意力计算重叠。空闲核不少于 8 个且每个空闲 AIV 至多搬运 64 行时，仅用空闲核回填。
4. **读取 KV 行**。常驻 Token 优先读常驻页。Ascend950 专用流水用物理行映射读取热缓存，
   在读取缺失项前等待回填完成。通用实现可以直接从 DRAM 读取稳态缺失前缀，由首个使用该槽位的
   Query 写回 HBM。预先完成回填的行从 HBM 读取。
5. **稀疏注意力**。按行内的 float32 系数把 latent 反量化，对每路 Query 的全部 `H` 个头，用 576 维
   Query（512 维 latent 加 64 维 RoPE 部分）与选中的 KV 行算分数：`softmax(Q·Kᵀ × scale_value)`
   再对 V 加权求和，得到 `[T, H, 512]`。矩阵乘在 cube 上做，反量化、softmax、加权和的收尾在
   vector 上做；Ascend950 在 `H = 128` 时将每路 Query 分成两个 H64 任务，共用一份回填计划。

**伪代码如下：**

```text
def hisparse_fused_scatter_copy_quant_sparse_flash_attention(
        query, hbm_kv_bytes, dram_kv_bytes, source_block_table, resident_block_table, hot_block_table,
        actual_seq_lengths_query, actual_seq_lengths_key, is_first_fill,
        topk_src_ids, topk_dst_slots, topk_miss_counts, copy_src_ids, copy_dst_slots, copy_counts,
        *, scale_value, resident_block_null_value, query_rope=None):
    route = read_route(actual_seq_lengths_query, actual_seq_lengths_key, is_first_fill,
                       topk_miss_counts, copy_counts)            # 步骤 1
    if route.invalid or route.active_requests == 0: return       # 不写任何输出
    limit = 1024 if arch22 or pipeline else 512
    copy_all = any(copy_counts[b] > limit for b in range(route.active_requests))
    precopy = [copy_all or is_first_fill[b] for b in range(route.active_requests)]
    apply_plans(precopy)
    if pipeline:
        interleave_remaining_plans_with_attention(query, query_rope, precopy, attention_out)
    else:
        for t in range(route.active_queries):
            miss = 0 if precopy[request(t)] else topk_miss_counts[t]
            rows = gather_missing_prefix_and_cached_rows(t, miss)
            write_back_owned_rows(rows[:miss], hbm_kv_bytes)
            attention_out[t] = sparse_mla(packed_query[t], rows, scale_value)
    return attention_out                                        # [T, H, 512]
```

## 函数原型

```python
from flashinfer.glm_v5 import hisparse_fused_scatter_copy_quant_sparse_flash_attention

hisparse_fused_scatter_copy_quant_sparse_flash_attention(
    query, hbm_kv_bytes, dram_kv_bytes,
    source_block_table, resident_block_table, hot_block_table,
    actual_seq_lengths_query, actual_seq_lengths_key, is_first_fill,
    topk_src_ids, topk_dst_slots, topk_miss_counts,
    copy_src_ids, copy_dst_slots, copy_counts,
    *, scale_value, resident_block_null_value, query_rope=None,
)
```

前 15 个张量均为必选参数，可按位置或关键字传入，其中 `is_first_fill` 在 Demand Fill 下传全零 INT32
张量（例如 `torch.zeros_like(actual_seq_lengths_query)`）。两个属性和可选的 `query_rope` 只能按关键字
传入。入口位于 `flashinfer.glm_v5`，不接受 `out=`、`backend=` 和 `kernel_id=`。
底层 Torch 算子为 `flashinfer::hisparse_fused_scatter_copy_quant_sparse_flash_attention`。
只有 `hbm_kv_bytes` 带 `Tensor(a!)` 修改标记，返回值只有 `attention_out`。
Torch 层从缓存、页表和分离输入的 `stride()` 推导步长，作为属性传给 ACLNN。

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `query` | `[T, H, 576]` 或 `[T, H, 512]` | BF16 / FP16 | ND | 打包输入连续且最后 64 维为 RoPE。分离时仅含 512 维 latent |
| `query_rope` | `[T, H, 64]` | 同 `query` | ND | 仅在分离输入时传入，与 `query` 同设备 |
| `hbm_kv_bytes` | `[N_hbm, P, 1, 656]` | INT8 | ND | HBM 缓存，打包 KV 行，**原地读写**；页内行连续，页跨度（`stride(0)`）不小于 `P × 656` 字节 |
| `dram_kv_bytes` | `[N_dram, P, 1, 656]` | INT8 | ND | DRAM 里卸载的 KV 页，与 `hbm_kv_bytes` 同页长、同页跨度规则 |
| `source_block_table` | `[B, W_s]` | INT32 | ND | 卸载页的逻辑页号到 DRAM 物理块号；列连续，行步长不小于列数 |
| `resident_block_table` | `[B, W_r]` | INT32 | ND | 常驻页的逻辑页号到 HBM 物理块号；等于 `resident_block_null_value` 的页不常驻 |
| `hot_block_table` | `[B, W_h]` | INT32 | ND | 热缓存页的逻辑页号到 HBM 物理块号 |
| `actual_seq_lengths_query` | `[B]` | INT32 | ND | 各请求 Query 数的前缀和，即每路 Query 在 `T` 维里的结束位置 |
| `actual_seq_lengths_key` | `[B]` | INT32 | ND | 各请求的 KV 长度 |
| `is_first_fill` | `[B]` | INT32 | ND | 1 表示该请求先执行整份回填计划再计算；Demand Fill 下传全零 |
| `topk_src_ids` | `[T, 1, 2048]` | INT32 | ND | 每路 Query 选中的源 Token ID，有效项在前，尾部用 -1 补齐 |
| `topk_dst_slots` | `[T, 1, 2048]` | INT32 | ND | 每个选中 Token 的热缓存槽位，`-1` 表示没有 |
| `topk_miss_counts` | `[T]` | INT32 | ND | 每路 Query 的 TopK 列表里开头连续缺失的项数 |
| `copy_src_ids` | `[B, 1, 32768]` | INT32 | ND | 回填计划的源 Token ID |
| `copy_dst_slots` | `[B, 1, 32768]` | INT32 | ND | 回填计划的目标槽位 |
| `copy_counts` | `[B]` | INT32 | ND | 各请求回填计划的有效项数 |

三张页表的列数可以不同。`topk_*`、`copy_*` 由 QLIH 给出，须与本次调用的批次一致。

### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `scale_value` | float | 无（绑定里声明为 `576^-0.5`） | 有限的 float32，绝对值不超过 float32 最大值 |
| `resident_block_null_value` | int | 无（绑定里声明为 0） | Python `int`，在 int32 范围内；`resident_block_table` 里等于它的页视为不常驻 |

## 输出说明

返回一个新张量 `attention_out`，形状 `[T, H, 512]`，数据类型与 `query` 相同，由 Torch 层按
`query` 的形状分配。另有 `hbm_kv_bytes` 被原地改写：回填计划的目标行，以及注意力阶段由缺失项
写回的热缓存行，变成与 DRAM 源行逐字节相同的内容；其余字节保持原值。

## 公共约束与边界

- `B ≥ 1`、`T ≥ 1`、`T ≤ 16 × B`；`H` 是 1 到 128 的二次幂；`P` 是 1 到 4096 的二次幂，两张 KV
  缓存页长相同；`B` 不超过 `⌊(2^31 − 1) / 16⌋`。所有张量在同一设备上（NPU 或 Meta）。
- 每个 Token 的 KV 行 656 字节，`stride(1) == 656`、`stride(3) == 1`，页跨度不小于 `P × 656`。
- 三张页表列连续（`stride(1) == 1`），行步长不小于列数。计划和长度张量连续，Query 类型为 BF16 或 FP16。
  两张 KV 缓存为 INT8（Ascend950 的 FP8 行也以 int8 张量承载），其余 int32。
- 有效请求排在批次前部，Query 结束位置严格递增，每个请求 1 到 16 路 Query，KV 长度不小于本请求
  的 Query 数；计划项数在 `[0, 32768]` 内；每路 Query 的缺失项数不超过 2048，也不超过该请求的
  计划项数。
- 完整回填标志只取 0 或 1。回填计划只读取每行前 `copy_counts[b]` 项。
- 形状、dtype、设备、步长不合法时，Torch 层在派发前抛 `ValueError`；设备侧路由校验不过时任务
  直接返回，输出张量和 `hbm_kv_bytes` 都不写。
- 本算子与 QLIH 分流执行时，须等本轮 QLIH 完成后再调用；异步执行时须等本算子完成后再复用输入
  缓冲或读取 `hbm_kv_bytes`。

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/glm_v5/hisparse_fused_scatter_copy_quant_sparse_flash_attention/native/Ascend910C` | aot | 禁止 |
| `ascendc/glm_v5/hisparse_fused_scatter_copy_quant_sparse_flash_attention/native/Ascend950` | aot | 禁止 |

源码在 `csrc/kernels/models/glm_v5/hisparse_fused_scatter_copy_quant_sparse_flash_attention`。host 侧
`op_host/`：算子定义 `hisparse_fused_scatter_copy_quant_sparse_flash_attention_def.cpp`（算子类型
`HisparseFusedScatterCopyQuantSparseFlashAttention`，AICore 配置）、形状推导
`hisparse_infershape.cpp`（输出形状取 `query` 的形状、最后一维改 512，类型同 `query`）、tiling
`hisparse_tiling.cpp`（host 入口 `aclnnHisparseFusedScatterCopyQuantSparseFlashAttention`，tiling 与
工作区入口都是 `TilingHisparseFusedScatterCopyQuantSparseFlashAttention`）：按 SoC 分支，
Ascend910C 使用 arch22，按 `min(T, aicCoreNum)` 个矩阵核调度。Ascend950 的通用实现使用全部矩阵核，
专用流水使用 32 个矩阵核。每个矩阵核配两个向量核。

### Ascend950 专用流水

`op_kernel/arch35/pipeline/` 移植自 `ops_copysfa_c8_hisparse` 提交 `359aa263`。
BF16 Query、正缩放系数、至少 32 个 AIC 和 64 个 AIV、`B ≤ 128`、`T ≤ 2048`、
常驻表与热表宽度均不超过 8192 时，可使用专用流水。HBM 页间距还须为 656 字节的整数倍，
含页间填充的总行数须能用 INT32 表示。FP16 或超出以上范围的输入使用通用实现。

- H≤32 使用 H32 流水，只读写实际头数。H64 和 H128 使用 H64 流水。
- 分离输入要求末维连续，每个头间距不小于对应维数，间距字节数可用 INT32 表示。
  满足条件时专用流水直接读取两个视图。其他布局与通用实现在包装层拼接一次。
- 工作区中的物理行映射使用 `(任务数 + 32) × 2048` 个 INT32 元素。H128 的任务数为 `2T`，其余为 `T`。
- 原生接口升级到 ACLNN v3。更新 Python 代码后须为目标 SoC 重新构建对应算子包。

### 通用实现与绑定

设备侧 `op_kernel/`：入口 `hisparse_fused_scatter_copy_quant_sparse_flash_attention.cpp` 按
`__CCE_AICORE__`（220 为 arch22、310 为 arch35）选源码，任务类型 `KERNEL_TYPE_MIX_AIC_1_2`。
公共部分 `hisparse_contract.h`（容量常量、行偏移、工作区公式）、`hisparse_copy.h`（路由
`GetCopyRoute`、联合回填 `UnionCopy`）、`hisparse_schedule.h`（Ascend910C 联合回填阈值 1024，Ascend950 通用路径阈值 512）。arch22 的
`arch22/` 下用 `Arch22Gather` 跨 S2 分块直接从 DRAM 收集缺失前缀，KV 行按 int8 反量化；arch35 的
`arch35/` 下用 `InitSourceAwareGather`，KV 行按 FP8 E4M3FN 反量化，`H = 128` 时由模板开关
`SPLIT_HEADS` 拆头。绑定声明的工作区上界为 512 MiB，实际大小由 tiling 给出：库接口工作区加用户
工作区，arch22 的用户工作区按核数和头数算，arch35 按核数和 Query 数算。绑定声明 15 个必选输入、可选的 `query_rope` 和唯一的输出
`attention_out`，`hbm_kv_bytes` 通过传入的指针原地写回。公共定义在
`flashinfer/operators/models/glm_v5/hisparse_fused_scatter_copy_quant_sparse_flash_attention/`，实现声明在
`flashinfer/ascendc/models/glm_v5/hisparse_fused_scatter_copy_quant_sparse_flash_attention/implementation.py`。

## 数值验证

样例与容差在 [`cases.py`](../../../../flashinfer/operators/models/glm_v5/hisparse_fused_scatter_copy_quant_sparse_flash_attention/cases.py)，
脚本是 [`test_hisparse_fused_scatter_copy_quant_sparse_flash_attention.py`](../../../../tests/operators/models/glm_v5/test_hisparse_fused_scatter_copy_quant_sparse_flash_attention.py)。

**CPU 参考。** `cases.py` 的 `Case.golden()` 用原始逻辑 KV 重算每路 Query 的注意力（float32，
`(Q·Kᵀ × scale).softmax() · V`），不读回填后的缓存；`expected_cache()` 给出应用回填计划后的
`hbm_kv_bytes`。比较单位是 `attention_out` 的每个元素，`TOLERANCES = ((0.008, 0.05),)`，即
atol 0.008、rtol 0.05；`hbm_kv_bytes` 单独比对，要求与 `expected_cache()` 逐字节相等。

稳态下，Ascend910C 单个请求的 `copy_counts` 等于 1024 时仍按需读取，达到 1025 时触发整批预搬运。首填标记仍独立生效。主机测试直接编译调度判断函数，检查两种阈值的前一项、临界值和后一项。

**测试配置。** `CASE_PARAMETERS` 包含 7 组 Ascend910C INT8 用例与 9 组 Ascend950 FP8 用例，
覆盖稳态、首填、混合 Query 数、H32、H64、H128、FP16 输入，以及 512、513、1024、1025 条回填的边界。

**测试入口。** `test_numerical_acceptance` 比较注意力输出。
`test_numerical_acceptance_rewrites_the_hbm_cache` 分别验证打包与分离输入，逐字节核对回填内容，
并检查各 Query 行的相对 L2 误差不超过 0.08。
`test_numerical_acceptance_accepts_padded_caches_and_tables` 检查缓存和页表的填充区域保持原值。
以上数值测试需要 NPU。其余测试覆盖参数契约、分派、Meta 输出、CPU 参考值和预期缓存。

**来源提交的验证记录。** 本算子搬自 nanovllm-DSA-offload 提交 `4235e004`（分支
`origin/ops_copysfa_c8_hisparse`）的 `csrc/src/hisparse_fused_scatter_copy_quant_sparse_flash_attention/reference/`，
其 `PROVENANCE.md` 记有：“arch22 是 A3 INT8-C8 正式路径；arch35 是 A5 FP8-C8 兼容 fallback / 同输入
基线”，以及“后续同步自 `vllm-ascend-pr-25943` 的同名算子目录（`csrc/attention/` 下，至
`9ce2f04aa`）：A3 分组回填和 H32 向量查表、A5 分离 Query 直读、空闲核回填及 H32 专用流水。”来源
仓库的 `tests/test_hisparse_fused_scatter_copy_quant_sparse_flash_attention.py` 说明其覆盖
“correctness, dynamic graphs, same-input timing”，并检查调用前后调用方张量的地址不变。

验收口径见 [测试与支持声明](../../../development/testing.md)，本机怎么跑见
[tests/README.md](../../../../tests/README.md#怎么跑)。
