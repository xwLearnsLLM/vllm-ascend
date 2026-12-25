# quant_lightning_indexer

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| Ascend 950DT | √ |
| Ascend 950PR | √ |
| Atlas A3 系列产品 | × |
| Atlas A2 系列产品 | × |
| Atlas 200I/500 A2 推理产品 | × |
| Atlas 推理系列产品 | × |
| Atlas 训练系列产品 | × |

QLI（Quant Lightning Indexer）是 MXFP4 分页稠密索引器，后端为 `catlass_dsl`（调用时 JIT）。算子归 `deepseek_v4_1` 模型所有，只注册在 `flashinfer.deepseek_v4_1` 下，声明为 `NOT_CAPTURABLE`（不支持图捕获/重放）。本页是算子的规范契约，包内 README 与入口 docstring 仅作摘要。

## 功能说明

QLI 由两个协同入口组成：`quant_lightning_indexer_metadata` 构建设备侧调度与输入引用，`quant_lightning_indexer` 完成打分与选择。

- **请求分组**：`indices` 中相邻且相等的最大连续段构成一个请求 run。每个 run 独立处理，不与相邻请求混合；`T` 和 run 长度均无对齐限制。host 不读取 `indices`、`context_lens` 或 `block_table` 的内容，分组、可见范围与调度均在设备端计算。
- **可见范围**：每行可见长度为 `visible_r = context_lens[r]`，可见 token 为 `[0, visible_r)`。输入须满足 `context_lens[r] ∈ [0, kvlen]`，且同一请求 run 内任意一行都不超过该 run 末行：`context_lens[r] <= context_lens[end-1]`（末行是该请求的 KV 上界与最大值，前面行可非单调）。越界或超过末行属于契约外输入，行为未定义。
- **页表**：同一请求 run 内各行的 `block_table` 须列出相同物理页；被可见范围访问的页表项须属于 `[0, P)`，负值或越界页号属于契约外输入，行为未定义。
- **打分**：对每行 `t` 和请求 `indices[t]` 的逻辑 KV 位置 `j < visible_t`，每个头先按 E8M0 scale 反量化 128 维 MXFP4 点积（FP32 累加），ReLU 后舍入为 bfloat16，再按 `weights[t]` 对 32 个头做 bfloat16 FMA，得到该 token 的 bfloat16 logit。
- **选块**：每 8 个连续 token 为一个候选块，块优先级为其中可见 token logit 的最大值；每行最后一个可见块强制为 `+inf`，可见范围外的块为 `-inf`。`candidates` 按优先级选取 top-2048 个块号（`token_index // 8`），按块号升序输出，缺失槽位填 `-1`。截断处同分时选中哪些块由实现决定。
- **选 token**：`indices` 按 logit 选取可见 token 中的 top-`topk`，按 token 索引升序输出，缺失槽位填 `-1`。截断处同分时选中哪些 token 由实现决定。`values` 与 `indices` 逐槽对齐，保存对应位置的 bfloat16 logit，缺失槽位填 `-inf`；`return_value=False` 时不返回 `values`。
- **`compact_lens`**：该行候选覆盖的 token 数。记 `visible_r` 为其可见长度，`visible_r <= 16384` 时等于 `visible_r`，否则为 `16376 + ((visible_r - 1) % 8 + 1)`。

## 函数原型

```python
metadata = flashinfer.deepseek_v4_1.quant_lightning_indexer_metadata(
    context_lens,
    block_table,
    indices,
    page_kv,
    qk_dtype,
    kvlen,
    *,
    backend=None,
    kernel_id=None,
)
indices, values, candidates, compact_lens = flashinfer.deepseek_v4_1.quant_lightning_indexer(
    q,
    kv_cache,
    weights,
    metadata,
    *,
    topk=512,
    return_value=False,
    backend=None,
    kernel_id=None,
)
```

两个入口均为手写 facade，只装在 `flashinfer.deepseek_v4_1` 下，不注册到 `flashinfer` 顶层；`backend`、`kernel_id` 经框架 dispatcher 路由，`out` 不对外开放（输出由算子分配）。无 `torch.ops`、Meta 注册或 `torch.compile` 桥，请通过 `flashinfer.deepseek_v4_1` 调用。

## 参数说明

| 参数 | 形状 / dtype | 说明 |
| :--- | :--- | :--- |
| `context_lens` | `[T]` int32 | 每行可见长度，连续；取值与 run 末行约束见上文。 |
| `block_table` | `[T, kvlen // page_kv]` int32 | 每行物理页表，连续；同一请求 run 各行须一致，访问项须在 `[0, P)`。 |
| `indices` | `[T]` int32 | 每行请求 id，连续；相邻相等 id 的最大连续段定义一个请求分组。 |
| `page_kv` | int | 每页 token 数，取 `64` 或 `128`。 |
| `qk_dtype` | `torch.dtype` | 量化类型，当前仅支持 `torch.int8`（MXFP4 打包）。 |
| `kvlen` | int | 逻辑 KV 最大长度，须为 `16384` 的正整数倍。 |
| `q` | `(q_data, q_sf)` | `q_data` 为 int8 `[T,1,32,64]`（每字节低 nibble 为偶数逻辑元素、高 nibble 为奇数逻辑元素，E2M1 编码）；`q_sf` 为 int16 `[T,1,32,2]`，等价于 uint8 `[T,1,32,4]` 视图，每个头 4 个 E8M0 scale，分别作用于 4 组连续 32 个逻辑元素（值 `e` 表示因子 `2^(e-127)`）。 |
| `kv_cache` | uint8 `[P,page_kv,1,68]` | 页主序融合缓存：每页先 `page_kv × 64B` 数据，再 `page_kv × 4B` E8M0 scale，每 token 共 68B。允许页间 padding：`stride(3)==1`、`stride(1)==68`、`stride(0)>=page_kv*68` 且 `stride(0)%4==0`，`data_ptr` 须 4 字节对齐。 |
| `weights` | bfloat16 `[T,32]` | 每行 32 个头的权重，连续。 |
| `metadata` | uint8 Tensor | 由 `quant_lightning_indexer_metadata` 返回的对象，携带内部调度协议（私有、非稳定公开接口）。 |
| `topk` | int | 每行输出的 token 数，取 `512` 或 `2048`，默认 `512`。 |
| `return_value` | bool | 为 `True` 时返回与 `indices` 对齐的 `values`，否则 `values` 为 `None`。 |
| `backend` | str / `Backend` / None | 仅限关键字；指定后端（`"catlass_dsl"`）或自动路由。 |
| `kernel_id` | str / None | 仅限关键字；指定 kernel ID（`"catlass_dsl/deepseek_v4_1/quant_lightning_indexer/Ascend950"`），优先于 `backend`。 |

约束与异常：

- `T` 为任意正整数；`P` 为 `kv_cache` 物理页数；`kv_cache` 允许第 0 维页间 padding，其余输入与 `metadata` 须为连续 ND 存储。
- `q`、`kv_cache`、`weights`、`metadata` 须位于同一 NPU 设备；非 ND 物理格式会被准入拒绝。
- 错误 Python 类型（含 `bool` 传给整数/选项参数）抛 `TypeError`；shape、dtype、device、连续性、stride 或取值非法抛 `ValueError`；已识别但不支持的配置（非 `torch.int8` 的 `qk_dtype`、非 `16384` 倍数的 `kvlen`、不在 `{512, 2048}` 的 `topk`）抛 `NotImplementedError`。
- `metadata` 以 `(context_lens, block_table, indices, page_kv, qk_dtype, kvlen)` 的对象身份和参数为键做容量 8 的有界 LRU 缓存；仅当当前 NPU 设备与当前 stream 一致，并重新核验三个张量的 `data_ptr`、shape、stride、dtype、device 与连续性后才命中快速路径。重复构建仍会重新发射设备端打包 kernel，因此同一对象上原地修改 `context_lens` 内容后再次构建可见。返回的 metadata 复用内部 buffer：不要在上一次 metadata/结果仍需使用时重建同一输入对象的 metadata，也不要跨并发 stream 共享同一 metadata 对象。

## 输出说明

| 输出 | 形状 / dtype | 说明 |
| :--- | :--- | :--- |
| `metadata` | `[M]` uint8 | `quant_lightning_indexer_metadata` 的返回值，供主算子使用；内部携带设备侧分块与调度信息。 |
| `indices` | `[T, topk]` int32 | 每行选出的可见 token 逻辑索引，按索引升序输出，缺失槽位为 `-1`。 |
| `values` | `[T, topk]` bfloat16 或 `None` | 与 `indices` 逐槽对齐的 logit，缺失槽位为 `-inf`；`return_value=False` 时为 `None`。 |
| `candidates` | `[T, 2048]` int32 | 按块优先级选出的 top-2048 个 8-token 块编号，按块号升序输出，缺失槽位为 `-1`。 |
| `compact_lens` | `[T]` int32 | 候选覆盖的 token 数，公式见“功能说明”。 |

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `catlass_dsl/deepseek_v4_1/quant_lightning_indexer/Ascend950` | jit | 不可用 |

后端实现在 [`flashinfer/catlass_dsl/models/deepseek_v4_1/quant_lightning_indexer/`](../../../../flashinfer/catlass_dsl/models/deepseek_v4_1/quant_lightning_indexer/)，kernel 入口总表为 [`kernels.py`](../../../../flashinfer/catlass_dsl/models/deepseek_v4_1/quant_lightning_indexer/kernels.py)，公共手写入口与声明见 [`entry.py`](../../../../flashinfer/operators/models/deepseek_v4_1/quant_lightning_indexer/entry.py) 与 [`operator.py`](../../../../flashinfer/operators/models/deepseek_v4_1/quant_lightning_indexer/operator.py)。实现支持 Ascend 950DT 与 Ascend 950PR（`Ascend950` 能力域），运行时读取设备 Cube 核数并据此调度；依赖可选包 `ascend-catlass`（`pyproject.toml` 的 `catlass-dsl` extra），设置 `FLASHINFER_NPU_JIT_DISABLE=1` 时不可用；实现显式声明 `GraphCapability.NOT_CAPTURABLE`。

## 数值验证

样例、独立 CPU 参考与容差定义在 [`cases.py`](../../../../flashinfer/operators/models/deepseek_v4_1/quant_lightning_indexer/cases.py)。公共入口验收、契约/API/非法参数测试以及 run 内非单调边界用例统一在 [`test_quant_lightning_indexer.py`](../../../../tests/operators/models/deepseek_v4_1/test_quant_lightning_indexer.py)。

覆盖生产/网络形状、完整 MXFP4 随机算术夹具、`return_value=False`、可见性边界与各 pattern、任意 `T` / 跨 4096 行 chunk、页间 padding、合法随机页布局、metadata 复用，以及同一请求 run 内前面行非单调但不超过末行的对齐、ragged 与跨 chunk 场景。验收要求 `indices`、`candidates`、`compact_lens` 精确一致，`values` 允许 bfloat16 累加次序差异：

| 输出 | atol | rtol |
| :--- | :--- | :--- |
| `indices` | 0 | 0 |
| `values` | 0.05 | 0.05 |
| `candidates` | 0 | 0 |
| `compact_lens` | 0 | 0 |

`values` 的 `0.05/0.05` 是 `cases.py` 的验收上限，用于容纳 32 个 head 的 bfloat16 累加次序差异，不代表算子的典型精度。默认随机 MXFP4 夹具使用正权重并将可见长度限制在 `topk` 内以避免抵消；其余结构化夹具的 `values` 为精确设计的 bfloat16 分数。对含负权重、可能发生抵消的输入，该相对容差不构成误差上界。

```bash
python -B -m pytest tests/operators/models/deepseek_v4_1/test_quant_lightning_indexer.py
```

`return_value=False` 时 `values` 为 `None`。验收口径见 [测试与支持声明](../../../development/testing.md)，本机运行方式见 [tests/README.md](../../../../tests/README.md#怎么跑)。
