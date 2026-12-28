# hisparse_pre_qlih

PreQLIH（AICPU）汇总三张块表，从物理标签恢复槽位映射，枚举空槽并生成请求元数据。适用于 GLM V5 的 Ascend910C（A3）与 Ascend950（A5），仅提供 AOT 包。接口返回 None，调用方分配缓冲区。

CANN 注册名为 `HisparsePreQLIH`。ACLNN 通过 `aclnnHisparsePreQLIHGetWorkspaceSize` 查询工作区大小，再通过 `aclnnHisparsePreQLIH` 执行。更换已安装的算子包时，需要一起重新生成构建元数据并编译对应的 AICPU 和 Host 代码。

## 调用方式

```python
flashinfer.glm_v5.hisparse_pre_qlih(
    starts, requests, lengths, states, source, resident, hot,
    tables, valid, ends, tags, inverse, slots, empty, meta, page_stride,
    kv_block_size=128, resident_hot_block_null_value=0, projection_state=None
)
```

## 输入和原地更新

设 B 为批大小，P 为状态池大小，B ≤ P。M 是主 KV 页大小，取 1 到 4096 的 2 次幂。D 是每行的热槽深度，范围 1～32768。除 slots 外，张量均为连续 INT32，三张输入块表允许行间填充。

| 参数 | 形状 | 含义 |
|---|---|---|
| starts, requests | [B+1], [T] | 从 0 开始的 Query 前缀和、逐 Token 请求编号 |
| lengths, states | [B], [P] | KV 长度、请求编号到池行的映射。负值表示未绑定 |
| source, resident, hot | 至少 B、P、B 行 | Host、常驻、热缓存块表。W 是三表最大列数 |
| projection_state | [P,D+3] | 可选的独立 INT32 缓冲，初始化为 -1。每行保存卸载页数、序列长度、批内行号及 D 个标签快照 |
| tables | [3,P,W] | 三张输出表按 source、resident、hot 排列，取前 B 行 |
| valid, ends | [1], [B] | 有效请求数和累计 Query 行数，填充行重复最后一个有效结束位置 |
| tags | [P,D] | 每个热槽保存 Host 物理 Token 编号，空槽为 -1 |
| inverse | [B,N] | 物理 Host 页到逻辑 Token 起点。N 须覆盖最大 Host 页号 |
| slots | [B,align128(W×M)] | INT16，-1 常驻，-2 缺失，非负数为命中的热槽号 |
| empty | [B,align128(D)] | 每行前 meta[b,2] 项是可用槽号 |
| meta | [B,6] | 池行、有效热槽容量、空槽数、Query 路数、KV 长度、卸载 Token 数 |

从 tables 到 meta 的 8 个缓冲区以及传入的 projection_state 原地更新。align128 向上取整到 128 的倍数，slots 每行最多 2²¹ 项。有效请求必须排在批次前部，池行不能重复。每请求有 1～14 条 Query，且不能超过 KV 长度。

## 页映射与复用

page_stride 是正整数，只缩放 resident 和 hot 的非空页号。resident_hot_block_null_value 是有符号 INT32，默认 0。Host 页 0 始终保留。卸载页须为完整页，物理页不能重复。有效容量为连续有效热页数乘 M 与 D 的较小值。首次使用或回收池行时，由调用方将对应 tags 和投影缓存置为 -1。只读取有效长度、有效空槽数和有效批次覆盖的区域。

默认每轮由 tags 重建映射。开启增量投影时，保留同一组的 slots、inverse 和 projection_state，禁止投影与 tags 共用存储。若工作区被其他组覆盖，先使投影失效。批内换序或页映射改变时，算子会重新投影有效的物理标签。

将 ends、lengths、valid、slots、empty、meta 依次交给 [QLIH](hisparse_fused_quant_lightning_indexer_hit.md)。下一轮复用投影和 tags 前须等待上一轮 [PostQLIH](hisparse_post_qlih.md) 完成。

## 验证

[测试文件](../../../../tests/operators/models/glm_v5/test_hisparse_pre_qlih.py) 包含接口与设备数值用例。主机检查可运行 `python -m pytest --soc=all -m "not real_compile" tests/operators/models/glm_v5/test_hisparse_pre_qlih.py`。在已配置 CANN、torch_npu 和对应算子包的设备上，去掉标记过滤并指定 `--soc=A3` 或 `--soc=A5`。
