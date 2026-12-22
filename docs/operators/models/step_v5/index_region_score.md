<!-- Copyright (c) 2026 Huawei Technologies Co., Ltd. -->
# index_region_score

## 产品支持情况

| 接口名称 | 使用模型 | 支持硬件类型 | 代码仓 |
| --- | --- | --- | --- |
| `flashinfer.step_v5.index_region_score` | Step5 分页稀疏注意力的 Decode、MTP Verify 和 Prefill | Ascend950，后端为 `ascendc` | Ascend/flashinfer-ascend |

输入和输出位于同一 NPU。CPU golden 用于数值校验。设备实现需要匹配 Ascend950 的 CANN、TorchNPU 和 CATLASS 构建环境。

## 功能说明

按请求读取分页 Key Summary，计算 Query 对历史 region 的加权分数，选取历史 TopK，并在末尾追加当前 Query 所在 region。`actual_kv_lengths[b]` 是请求 b 的总 KV token 数，包含本轮 Query。每个请求可以有不同的 Query 行数和 KV 长度。

令 `q_b = cu_seq_lens[b+1] - cu_seq_lens[b]`，请求内第 j 行的全局行号为 `t = cu_seq_lens[b] + j`，`R = max_num_regions`，则

\[
c_{b,j}=\left\lfloor\frac{L_b-q_b+j}{s}\right\rfloor,\qquad
V_{b,j}=\min(R,c_{b,j}).
\]

\[
K_{b,r,d}=\mathrm{key\_summary}[\mathrm{block\_table}[b,\lfloor r/BS\rfloor],r\bmod BS,0,d],\qquad
S_{g,t,r}=\sum_{h=0}^{H-1}(\alpha W_{t,g,h})\max\!\left(0,\sum_{d=0}^{D-1}Q_{t,g,h,d}K_{b,r,d}\right).
\]

\[
I_{g,t}=\operatorname{sort\_ascending}\!\left(\operatorname{TopK}_{0\le r<V_{b,j}}S_{g,t,r}\right),\qquad
\mathrm{idx}_{g,t}=I_{g,t}\mathbin{\|}[c_{b,j}],\qquad
\mathrm{counts}_{g,t}=|I_{g,t}|+1.
\]

其中 `L_b` 是 KV 长度，`s = region_size`，`α = head_scale`。历史候选不包含当前 region。先选择分数最大的历史 ID，再按 ID 升序输出，最后追加当前 region ID。当前 region 的 ID 可以大于或等于 `max_num_regions`，该参数仅限制参与历史竞争的容量。

## 函数原型

```python
flashinfer.step_v5.index_region_score(
    query,
    weights,
    key_summary,
    *,
    actual_kv_lengths,
    block_table,
    cu_seq_lens,
    max_num_regions,
    head_scale=1.0,
    region_size=8,
    top_k=512,
    return_score=False,
)
```

`return_score=False` 返回 `(idx, counts)`。`return_score=True` 返回 `(score, idx, counts)`。Torch 接口内部分配输出。调用方无需传入输出缓冲。

## 参数说明

下表中，B 表示请求数，T 表示本次所有请求的 Query 总行数，G 表示 Query 分组数，H 表示每组 head 数，D 表示 head 维度。NB 是 `num_blocks`，BS 是 `block_size`，BS 的单位是 region summary。M 是每个请求页表的列数。

| 字段分组 | 字段名 | 字段类型 | 字段类型范围及泛化范围 | 默认值 | 可选 Format |
| --- | --- | --- | --- | --- | --- |
| 输入 | `query` | Tensor | FP8 E4M3FN、FP16、BF16，形状 `[T,G,H,D]`。G 为 1 或 4 的正整数倍，H 为 `[4,128]` 中 4 的倍数。FP8 的 D=256，FP16/BF16 的 D=128 或 256 | 必传 | ND，连续 |
| 输入 | `weights` | Tensor | FP16、BF16、FP32，形状 `[T,G,H]`。每个 Query head 对应一个权重，与 Query dtype 可不同 | 必传 | ND，连续 |
| 输入 | `key_summary` | Tensor | 与 Query 相同 dtype，形状 `[NB,BS,1,D]`。NB>0，BS 为 `[1,1024]` 中整数 | 必传 | ND，支持满足下述约束的跨块非连续 view |
| 输入 | `actual_kv_lengths` | Tensor | INT32 `[B]`，请求的总 KV token 数，必须覆盖该请求本轮 Query 行数 | 必传 | ND，连续 |
| 输入 | `block_table` | Tensor | INT32 `[B,M]`，值是 Key Summary 的物理 block ID，有效引用范围 `[0,NB)` | 必传 | ND，连续 |
| 输入 | `cu_seq_lens` | Tensor | INT32 `[B+1]`，以 0 开始、以 T 结束的非递减 Query 行数前缀和 | 必传 | ND，连续 |
| 属性 | `max_num_regions` | int | 每请求的历史 region 容量，范围 `[0,min(M*BS,2**24)]`，Full 输出最后一轴大小 | 必传 | — |
| 属性 | `head_scale` | float | 有限的 head 权重乘数，实际计算乘以 `weights` | `1.0` | — |
| 属性 | `region_size` | int | 一个 region 覆盖的 KV token 数，正 INT32 范围 | `8` | — |
| 属性 | `top_k` | int | 最多选择的历史 region 数，范围 `[1,4096]`，不含末尾追加的当前 region | `512` | — |
| 属性 | `return_score` | bool | 是否返回完整 Score 输出。关闭时仍执行 Score 和 TopK | `False` | — |

Key Summary 每个 block 内的 `[BS,1,D]` 数据须连续。跨 block stride 与 storage offset 按字节计算均须 32 字节对齐，所有有效引用须落在底层存储范围内。支持直接读取此类 view，保留其 stride 和 storage offset，不要求物化为连续 Key。其他输入须满足原生接口的连续 ND 约束。

例如 FP8、D=256、block_size=16 时，页内连续的 16 个 region 共占 4 KiB。一个完整页可一次搬运。相邻逻辑页通过 block_table 分别寻址，物理页号连续时仍可能存在页间间隔，不能直接按紧凑布局读取。

Torch 层检查元数据、dtype、shape、属性类型和范围。原生 Host 检查描述符、地址跨度、输出及 tiling 约束。非法 dtype、混合 Q/K dtype、非法 H/D/G、缺少长度或页表、页表容量不足、不对齐 Key view、非有限 `head_scale`、越界 `top_k` 和旧连续或非因果模式均被拒绝。设备元数据的数值由调用方保证有效，不依赖 Host 回读页表或长度来做完整值校验。

短 KV、小 Query 或分布不均匀时，固定启动、规划和 TopK 开销所占比例可能增加。布局、请求数、Query 长度、G/H/D 及 KV 长度都会影响实际吞吐，接口不承诺固定加速比。

## 输出说明

| 输出 | dtype | 形状 | 含义 |
| --- | --- | --- | --- |
| `score` | FP32 | `[G,T,max_num_regions]` | 仅开启 `return_score` 时返回。每行可见历史前缀为有效分数，其余位置不参与 TopK，调用方不应读取为有效分数 |
| `idx` | INT32 | `[G,T,align_up(top_k+1,8)]` | 有效历史 ID 升序排列，接着是当前 region ID，其余位置填 -1 |
| `counts` | INT32 | `[G,T]` | 每行 idx 中有效 ID 数，包含当前 region，供后续注意力只读取有效前缀 |

历史 region 不足 `top_k` 时只返回有效候选。没有历史候选时，`idx[...,0]` 为当前 region，`counts=1`。TopK-only 使用内部 Score 工作区，无需返回 Score Tensor。工作区上限为 256 MiB，扣除运行库和固定开销后，至少要能容纳一个 token 的所有分组。仅 Score 缓冲每个 token 就需要 `4 × G × max(8, align_up(max_num_regions, 8))` 字节。超出单 token 预算时 Host 拒绝该组合。

## 实现

| kernel ID | 后端 | SoC | 说明 |
| --- | --- | --- | --- |
| `ascendc/step_v5/index_region_score/catlass/Ascend950` | `ascendc` | Ascend950 | Cube 计算点积，Vector 做权重归约和 TopK，自动选择分页分核与 Query 驻留路径 |

源码在 `csrc/kernels/models/step_v5/index_region_score`。公共分核逻辑位于 `csrc/kernels/sparse_indexer/common`。FP32 分数选择与 ID 排序复用 `csrc/kernels/attention/common/op_kernel/topk`。Step5 根据请求长度确定每行可见范围，分配行任务，并在选出的历史 ID 之后追加当前 region。Host 自动选择 key 13、269、525 或 1037。13 为通用分页因果路径，269 和 525 分别为 Query Resident 与 Adaptive Resident，1037 面向满足布局和形状条件的模型 Decode。调用方无需指定 tilingKey。

## 数值验证

独立 CPU golden 解引用页表并计算点积、ReLU、权重归约及历史选择，再追加当前 region。测试分别检查 Full 的可见 Score 前缀、TopK-only 的历史 ID、追加 ID、counts 与 padding，并覆盖空历史、不等长请求、region 边界、Key view 。

运行本算子的测试入口，设备测试需要预先构建 AOT 产物及原生桥。

```bash
python -m pytest tests/operators/models/step_v5/test_index_region_score.py -q
```

历史范围内计算得到的 `-inf` 分数仍参与 TopK，分数相同时优先较小的 region ID。NaN 分数不参与选择。对齐填充区和历史范围之外的 Score 不参与选择。
