# SparseFlashAttention（Ascend 950DT、Ascend 950PR）

## 运行依赖

- 该接口依赖 CATLASS DSL，须启用 JIT。
- 当 `catlass.tla.arch` 不支持 `warp_reduce_sync` 时，连续 KV 和分页 KV 均需使用 Flash Lab 提供的 `accumulate_rows`，需安装 `flash_lab_dsl==0.2.8`。

## 接口选择

- 公共接口为 `flashinfer.glm_v5.sparse_flash_attention(..., backend="catlass_dsl")`。支持 `out=(attention_out, softmax_max, softmax_sum)`。公共接口在 NPU 上校验索引、长度和页表，并在读取校验结果后执行计算。公共接口不支持图捕获。
- 定制接口为 `flashinfer.catlass_dsl.models.glm_v5.sparse_flash_attention.sparse_flash_attention`。调用方须保证索引和页表内容符合下述约束。
- 使用 Flash Lab 0.2.8 参数顺序的调用方，可从 `flashinfer.catlass_dsl.models.glm_v5.sparse_flash_attention.layout` 导入 `sparse_flash_attention`，并显式传入 `attention_mode=2`。该入口保留原有的 19 个参数及默认值。未命中下列组合的调用交由原 Flash Lab 实现处理。

## 定制接口原型

```text
sparse_flash_attention(
    query, key, value, sparse_indices, block_table=None, *,
    actual_seq_lengths_kv=None, query_rope=None, key_rope=None,
    scale_value=1.0, sparse_block_size=1, layout_query="BSND", layout_kv="BSND",
    sparse_mode=3, attention_mode=2, return_softmax_lse=False,
)
```

连续 KV 的调用示例如下。

```python
from flashinfer.catlass_dsl.models.glm_v5.sparse_flash_attention import sparse_flash_attention

attention_out, softmax_max, softmax_sum = sparse_flash_attention(
    query, key, value, sparse_indices,
    block_table=None, actual_seq_lengths_kv=None,
    query_rope=query_rope, key_rope=key_rope,
    scale_value=scale_value, sparse_block_size=1,
    layout_query="BSND", layout_kv="BSND",
    sparse_mode=3, attention_mode=2, return_softmax_lse=True,
)
```

定制接口的第五个位置参数为 `block_table`。从 `actual_seq_lengths_kv` 开始的参数均须按名称传入，包括缩放系数 `scale_value`。该入口省去 `pre_tokens`、`next_tokens`、`actual_seq_lengths_query` 和 `sinks`，不提供额外滑窗、逐样本 Query 长度或注意力 Sink。

`return_softmax_lse` 表示是否返回 `softmax_max` 和 `softmax_sum`，默认值为 `False`。为 `True` 时，分别返回每行注意力分数的最大值和减去该最大值后的指数和。为 `False` 时，后两个输出均为形状 `(0,)` 的 FP32 空张量。

## 约束说明

- `layout_query` 仅支持 `"BSND"`。查询头数 N1 仅支持 64，KV 头数 N2 仅支持 1。
- 参数 `query`、`key`、`value` 的 D 值相等，均为 512。`key` 和 `value` 须共享同一份底层张量数据，起始地址、形状和步长均须一致。
- 参数 `query_rope` 和 `key_rope` 须成对传入，Dr 值相等，均为 64。不支持传入 `None` 或空 Tensor。
- 参数 `query`、`key`、`value`、`query_rope`、`key_rope` 的数据类型必须保持一致，仅支持 BF16。所有输入张量须连续且位于同一设备。
- `sparse_mode` 仅支持 `3`，`sparse_block_size` 仅支持 `1`，`attention_mode` 仅支持 `2`。
- `sparse_indices` 须为形状 `[B,S1,1,2048]` 的 INT32 张量。每行先存放有效逻辑位置，其余位置填 `-1`。有效索引均须小于该行的因果可见长度，有效索引个数不得超过该长度。
- 当 `layout_kv="BSND"` 时，仅支持 B 为 1、S1 和 S2 均为 16384。`block_table` 和 `actual_seq_lengths_kv` 均须为 `None`，`return_softmax_lse` 仅支持 `True`。两个统计量的形状均为 `[1,1,16384,64]`。
- 当 `layout_kv="PA_BSND"` 时，每页固定为 128 个 Token。`block_table` 和 `actual_seq_lengths_kv` 均须传入，`return_softmax_lse` 仅支持 `False`。

各张量形状、索引范围和公共接口调用示例见[算子文档](../../../../../docs/operators/models/glm_v5/sparse_flash_attention.md)。
