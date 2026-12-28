# hisparse_post_qlih

PostQLIH（AICPU）按复制计划提交物理标签，并按 QLIH 聚合分数为下一步腾出热槽。适用于 GLM V5 的 Ascend910C（A3）与 Ascend950（A5），仅提供 AOT 包。接口返回 None，调用方分配缓冲区。

CANN 注册名为 `HisparsePostQLIH`。ACLNN 通过 `aclnnHisparsePostQLIHGetWorkspaceSize` 查询工作区大小，再通过 `aclnnHisparsePostQLIH` 执行。更换已安装的算子包时，需要一起重新生成构建元数据并编译对应的 AICPU 和 Host 代码。

## 调用方式

```python
flashinfer.glm_v5.hisparse_post_qlih(
    meta, scores, src, dst, counts, source, inverse, tags, empty, reserve, group_size,
    kv_block_size=128
)
```

## 参数与生命周期

B 是批大小，P 是状态池大小，D 是每行热槽深度（1～32768）。张量须在同一设备上连续存储。除 scores 外均为 INT32。

| 参数 | 形状 | 来源或作用 |
|---|---|---|
| meta | [B,6] | [PreQLIH](hisparse_pre_qlih.md) 的池行、容量、空槽数、路数、长度和卸载量 |
| scores | [B,S] | [QLIH](hisparse_fused_quant_lightning_indexer_hit.md) 的 UINT16 score_keys，S ≤ 2²¹ |
| src, dst, counts | [B,32768], [B,32768], [B] | 每请求前 counts 个逻辑源编号与目标槽号 |
| source, inverse | [B,W], [B,N] | tables[0,:B] 和 Host 物理页逆映射 |
| tags | [P,D] | 原地提交的物理标签，跨步保留 |
| empty | [B,D] | 本轮 QLIH 已用完的空槽工作区，内容会被覆盖 |

reserve 范围 0～32768，设为 0 时只提交，不主动腾空。group_size 为正整数。kv_block_size 与 PreQLIH 一致，默认为 128，支持 1～4096 的 2 次幂。

## 提交与淘汰

例如页大小为 128，逻辑 Token 130 所在的第 1 页映射到 Host 页 7，提交值为 7×128+2，即 898。下一步 PreQLIH 通过 inverse 重建当前批次的逻辑映射。不要将 tags 当作逻辑 Token 编号使用。

当卸载量超过容量、最短可见长度超过 2048 且空槽不足时，PostQLIH 直接读取二维评分键，优先淘汰低分项，同分按槽号排序。group_size ≥ 3 时扫描全部槽，否则可轮转采样。淘汰将标签置为 -1。工作区不返回候选列表。

若 D 未按 128 对齐，PreQLIH 使用 [B,align128(D)]。QLIH 完成后可将该连续工作区按 `empty.reshape(-1)[:B*D].view(B,D)` 传给 PostQLIH，避免带行间空隙的二维切片。下一轮 PreQLIH 仍使用原始对齐视图。

## 验证

[测试文件](../../../../tests/operators/models/glm_v5/test_hisparse_post_qlih.py) 包含接口与设备数值用例。主机检查可运行 `python -m pytest --soc=all -m "not real_compile" tests/operators/models/glm_v5/test_hisparse_post_qlih.py`。在已配置 CANN、torch_npu 和对应算子包的设备上，去掉标记过滤并指定 `--soc=A3` 或 `--soc=A5`。
