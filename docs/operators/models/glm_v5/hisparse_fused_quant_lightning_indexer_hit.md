# hisparse_fused_quant_lightning_indexer_hit

QLIH（AI Core）按因果可见范围计算 TopK，区分常驻、命中和缺失项，生成跨路去重的复制计划。适用于 GLM V5 的 Ascend910C（A3）与 Ascend950（A5），仅提供 AOT 包。接口返回 None，调用方分配缓冲区。

CANN 注册名为 `HisparseFusedQuantLightningIndexerHit`，ACLNN 执行入口为 `aclnnHisparseFusedQuantLightningIndexerHit`。A3 和 A5 共享该名称，由构建目标选择内核。

## 调用方式

```python
flashinfer.glm_v5.hisparse_fused_quant_lightning_indexer_hit(
    index_weights, query_dequant_scale, query, index_key_dequant_scale, index_key_cache,
    index_block_table, query_ends, seq_lens, num_valid_rows, cache_slot, empty_slots,
    slot_meta, score_keys, topk_src_ids, topk_dst_slots, topk_miss_counts, miss_src_ids,
    miss_dst_slots, miss_counts, max_query_rows=14
)
```

## 输入与布局

B 为请求数，T 为 Query 总行数，H 为本地索引头数（1～64），K 为索引页数，W 为索引块表列数（1～16384）。每请求实际有 1～14 路。参数 `max_query_rows` 指定路数容量 R，取值 4～14，默认 14，至少覆盖本批最大路数，T ≤ B×R。索引页固定为 128 个 Token。

| 参数 | 形状 | 类型或约束 |
|---|---|---|
| index_weights | [T,H] | BF16，最后一维连续 |
| query_dequant_scale, query | [T,H], [T,H,128] | A3 为 FP16、INT8，A5 为 FP32、FP8 E4M3FN |
| index_key_dequant_scale, index_key_cache | [K,128,1], [K,128,1,128] | 与 Query 的系数、数据类型对应 |
| index_block_table | [B,W] | INT32，索引页表与主 KV 页表独立 |
| query_ends, seq_lens, num_valid_rows | [B], [B], [1] | INT32，依次为累计行数、KV 长度和有效请求数 |
| cache_slot, empty_slots, slot_meta | [B,S], [B,E], [B,6] | 来自 [PreQLIH](hisparse_pre_qlih.md) 的 INT16、INT32、INT32。S 和 E 按 128 对齐，分别不超过 2²¹、32768 |

权重允许行间填充，索引缓存和反量化系数允许页间填充。框架按实际 stride(0) 传入三个步长。其余张量必须连续。头数不等于 32 或 64 时，内核将数据补齐到最近的可用宽度，补出的权重为零。

## 七个原地输出

| 参数 | 形状 | 用法 |
|---|---|---|
| score_keys | [B,128×W] | UINT16，供 PostQLIH 使用的聚合评分键 |
| topk_src_ids, topk_dst_slots | [T,1,2048] | INT32，逻辑源编号和目标热槽，常驻项的目标为 -1，填充源编号为 -1 |
| topk_miss_counts | [T] | 每行前缀中缺失项个数 |
| miss_src_ids, miss_dst_slots | [B,32768] | 各请求跨路去重、按源编号排序的复制计划 |
| miss_counts | [B] | 每行有效复制数，负值表示计划无效，禁止继续消费 |

每请求 Q 路，最早一路可见长度为 N = KV 长度 − Q + 1。Q≤2 时，前 N 项取第 0 路的评分键。Q≥3 时，前 N 项取前两路较大值，第 N 项（从 0 计）取第 1 路。其余因果尾部位置填 65535。非卸载行不写回评分，N≤2048 时不使用评分淘汰。各路 TopK 仍独立计算。

当前路只看见因果边界以内的 Key。命中槽受保护，缺失项先分配空槽。调用方须提供足够容量容纳命中与待回填项的并集。旧版 snapshot、位图和 slot_src_pool 不再属于本接口。ACLNN 使用七组输入输出别名，调用方只传一次缓冲。

## 对接 Copy-SFA

以下代码沿用 [Copy-SFA](hisparse_fused_scatter_copy_quant_sparse_flash_attention.md) 的公开签名。Demand Fill 使用全零 INT32 标志，复制计划增加长度为 1 的视图维。注意力 Query 和索引 Query 的形状不同。

```python
output = flashinfer.glm_v5.hisparse_fused_scatter_copy_quant_sparse_flash_attention(
    attention_query, hbm_kv_bytes, dram_kv_bytes,
    tables[0, :B], tables[1, :B], tables[2, :B],
    query_ends, seq_lens, torch.zeros_like(query_ends),
    topk_src_ids, topk_dst_slots, topk_miss_counts,
    miss_src_ids.unsqueeze(1), miss_dst_slots.unsqueeze(1), miss_counts,
    scale_value=scale, resident_block_null_value=null_page,
)
```

[PostQLIH](hisparse_post_qlih.md) 直接接收二维复制计划。两者均须等待 QLIH 写完。使用其他流时，调用方负责同步和缓冲区生命周期。

## 验证

[测试文件](../../../../tests/operators/models/glm_v5/test_hisparse_fused_quant_lightning_indexer_hit.py) 包含接口与设备数值用例。主机检查可运行 `python -m pytest --soc=all -m "not real_compile" tests/operators/models/glm_v5/test_hisparse_fused_quant_lightning_indexer_hit.py`。在已配置 CANN、torch_npu 和对应算子包的设备上，去掉标记过滤并指定 `--soc=A3` 或 `--soc=A5`。
