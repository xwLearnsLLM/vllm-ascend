# QLI（Quant Lightning Indexer）

面向 Ascend 950（CATLASS DSL）的 MXFP4 分页稠密索引器。公共入口为 `flashinfer.deepseek_v4_1.quant_lightning_indexer` 与 `flashinfer.deepseek_v4_1.quant_lightning_indexer_metadata`，规范契约见 [QLI 算子页][docs-qli]。

每次调用为每个查询行在所属请求的页表与可见长度内计算 MXFP4 量化 KV 点积得分，产出 token TopK 索引、可选的逐槽 `values`、8-token 候选块编号与 `compact_lens`。本 README 仅作摘要。

后端声明在 [`implementation.py`](implementation.py)，运行时适配在 [`runner.py`](runner.py)，kernel 入口总表在 [`kernels.py`](kernels.py)，公共手写入口与算子声明在 [`entry.py`](../../../../operators/models/deepseek_v4_1/quant_lightning_indexer/entry.py) 与 [`operator.py`](../../../../operators/models/deepseek_v4_1/quant_lightning_indexer/operator.py)。

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| Ascend 950PR&950DT 系列产品 | √ |
| Atlas A3 系列产品 | × |
| Atlas A2 系列产品 | × |
| Atlas 200I/500 A2 推理产品 | × |
| Atlas 推理系列产品 | × |
| Atlas 训练系列产品 | × |

本算子依赖 CATLASS Python 2.3.0（可选依赖 `ascend-catlass`），安装方式：

```bash
python -m pip install .[catlass-dsl]
```

或在已有环境中单独安装：

```bash
python -m pip install "ascend-catlass==2.3.0"
```

`FLASHINFER_NPU_JIT_DISABLE=1` 时该实现不可用。

## 接口

```python
import torch
import flashinfer

metadata = flashinfer.deepseek_v4_1.quant_lightning_indexer_metadata(
    context_lens, block_table, indices, page_kv, torch.int8, kvlen,
    backend="catlass_dsl",
)
indices, values, candidates, compact_lens = (
    flashinfer.deepseek_v4_1.quant_lightning_indexer(
        (q_data, q_sf), kv_cache, weights, metadata,
        topk=512, return_value=False, backend="catlass_dsl",
    )
)
```

`q` 是 `(q_data, q_sf)` 二元组：`q_data` 为 int8 `[T,1,32,64]`，打包 32 个宽 128 的 query 头 MXFP4 数据（每字节低 nibble 为偶数逻辑元素、高 nibble 为奇数逻辑元素，E2M1 编码）；`q_sf` 为 int16 `[T,1,32,2]`，等价于 uint8 `[T,1,32,4]` 视图，每个头 4 个 E8M0 scale，分别作用于 4 组连续 32 个逻辑元素（值 `e` 表示因子 `2^(e-127)`）。`kv_cache` 为 uint8 `[P,page_kv,1,68]`，采用页主序融合布局（每页先 `page_kv × 64B` 数据、再 `page_kv × 4B` E8M0 scale），`page_kv ∈ {64, 128}`；允许第 0 维页间 padding（`stride(0) >= page_kv*68` 且 `stride(0) % 4 == 0`，`data_ptr` 4 字节对齐）。`weights` 为 bfloat16 `[T,32]`；`context_lens`、`indices` 为 int32 `[T]`，`block_table` 为 int32 `[T, kvlen // page_kv]`；`kvlen` 为 `16384` 的正整数倍；`topk ∈ {512, 2048}`。

两个入口在 host 只校验 shape/dtype/device/连续性/stride，不读取 `context_lens`、`block_table`、`indices` 的内容。异常类型统一：错误 Python 类型（包括拒绝 `bool` 作为整数/选项）抛 `TypeError`，非法值/shape/dtype/device/stride 抛 `ValueError`，已识别但不支持的配置（非 `torch.int8` 的 `qk_dtype`、非 16384 倍数的 `kvlen`、不支持 `topk`）抛 `NotImplementedError`。

框架注册的算子 ID 为 `deepseek_v4_1.quant_lightning_indexer`，后端实现 ID 为 `catlass_dsl/deepseek_v4_1/quant_lightning_indexer/Ascend950`。实现使用 JIT，声明为 `NOT_CAPTURABLE`（不支持图捕获与重放）；该算子是手写入口，没有 `torch.ops`、Meta 或 `torch.compile` 桥。

`metadata` 以 `(context_lens, block_table, indices, page_kv, qk_dtype, kvlen)` 的对象身份与参数为键做有界 LRU 缓存（容量 8，内部加锁）；仅当当前 NPU 设备与当前 stream 一致，并重新核验三个张量的 `data_ptr`、shape、stride、dtype、device 与连续性后才命中快速路径。重复调用仍重新发射设备端打包 kernel，因此同一对象上 in-place 修改 `context_lens` 内容会被观察。返回的 metadata 是携带内部 `_qli_*` 私有属性的 uint8 张量（非稳定公开接口），其 buffer 在后续同输入构建中被复用：不要在上一次 metadata/结果仍需使用时重建同一输入对象的 metadata，也不要跨并发 stream 共享同一 metadata 对象。

形状、可见性约束、数学语义与输出定义见 [QLI 算子页][docs-qli]。

## 测试

默认数值验收与契约测试：

```bash
python -B -m pytest tests/operators/models/deepseek_v4_1/test_quant_lightning_indexer.py
```

需要可选环境时可设置 `FLASHINFER_QLI_FULL_CASES=1` 运行同一主测试的全量广义形状用例。

`tests/operators/models/deepseek_v4_1/` 下的 `*_npu.py` 与 `bench_quant_lightning_indexer.py` 为手动/慢速实现验证与 benchmark 脚本，不属于默认数值验收：

```bash
PYTHONPATH=. python tests/operators/models/deepseek_v4_1/test_quant_lightning_indexer_edges_npu.py \
    --batch 4 --kvlen 131072 --padded --no-timing
PYTHONPATH=. python tests/operators/models/deepseek_v4_1/test_quant_lightning_indexer_plan_npu.py
```

[docs-qli]: ../../../../../docs/operators/models/deepseek_v4_1/quant_lightning_indexer.md
