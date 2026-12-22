# quant_lightning_indexer

## 产品支持情况

Ascend950（A5）。后端为 `catlass_dsl`。实现声明图捕获能力 `capture_safe`。

## 功能说明

面向分页 KV cache（固定页大小 `PA128`）的统一 MXFP8 量化闪电索引算子，单入口同时支持**非 DCP** 与 **DCP**（Distributed Context Parallel，交错分片上下文并行）两种模式。算子对每个 query token 计算其因果可见范围内所有 key token 的加权 ReLU 点积得分，并选出得分最高的 `topk=2048` 个局部逻辑索引（DCP 模式下同步返回对应 BF16 得分）。

下面的 shape 使用 PyTorch 张量维度。`B` 是请求数，`T` 是拼接后的 query token 总数，`H=32` 是 query 头数，`D=128` 是逻辑 head dim，`P` 是 KV cache 的物理页总数，`pages` 是每个请求在页表中最多引用的页数。`FP8` 对应 `torch.float8_e4m3fn`，`E8M0` 对应 `torch.float8_e8m0fnu`。

### 计算公式

1. **MXFP8 分组反量化**（每 `32` 个通道共享一个 E8M0 scale，`D=128` 分为 $g \in \{0,1,2,3\}$ 共 4 组；张量末两维 `[2, 2]` 按行主序展平为 `[4]`）：

   $$\mathrm{scale}(u) = \begin{cases} \mathrm{NaN}, & u = 255 \\ 2^{u - 127}, & u \in [0, 254] \end{cases}$$

   $$\tilde{q}_{t, h, g, j} = q_{t, h, g, j} \cdot \mathrm{scale}\!\left(s^q_{t, h, g}\right), \qquad \tilde{k}_{p, o, g, j} = k_{p, o, g, j} \cdot \mathrm{scale}\!\left(s^k_{p, o, g}\right), \quad j \in [0, 32)$$

2. **分页 KV 物理地址映射**：

   设请求 $b \in [0, B)$ 的有效容量上限为：

   $$C = \begin{cases} \min\!\left(\mathrm{pages} \cdot 128,\; \left\lceil \frac{\mathrm{max\_kv\_len}}{128} \right\rceil \cdot 128\right), & \text{非 DCP} \\ \min\!\left(\mathrm{pages} \cdot 128,\; \left\lceil \frac{\mathrm{max\_kv\_len}}{128} \right\rceil \cdot 128,\; 131200\right), & \text{DCP} \end{cases}$$

   （未传 `max_kv_len` 时省略对应项。）该请求在本 rank 的有效 KV 长度为 $L_b = \min(\mathrm{seqused\_k}[b],\; C)$。逻辑位置 $j \in [0, L_b)$ 映射到物理页 $p = \mathrm{block\_table}[b, \lfloor j / 128 \rfloor]$ 与页内偏移 $o = j \bmod 128$，记对应反量化向量为 $\tilde{k}_{b, j} = \tilde{k}_{p, o}$。

3. **可见 KV 长度计算**（右下因果掩码 / DCP 交错分片掩码）：

   设请求 $b$ 的 query 区间为 $[\mathrm{cu\_seqlens\_q}[b],\; \mathrm{cu\_seqlens\_q}[b+1])$，长度为 $N^q_b = \mathrm{cu\_seqlens\_q}[b+1] - \mathrm{cu\_seqlens\_q}[b]$。对于请求内第 $i \in [0, N^q_b)$ 个 query（全局行号 $t = \mathrm{cu\_seqlens\_q}[b] + i$）：

   - **非 DCP 模式**（`causal_seqlens_kv_global=None`）：

     $$V_{b, i} = \max\!\left(0,\; L_b - (N^q_b - 1 - i)\right)$$

   - **DCP 模式**（传入 `causal_seqlens_kv_global`）：记 $W = \mathrm{cp\_world}$、$R = \mathrm{cp\_rank}$、$I = \mathrm{cp\_kv\_cache\_interleave\_size}$、周期 $P_{\mathrm{cp}} = W \cdot I$，该 query 的全局因果截止位置为 $G_{b, i} = \mathrm{causal\_seqlens\_kv\_global}[b] - (N^q_b - 1 - i)$。若 $G_{b, i} \le 0$ 或 $L_b \le 0$ 则 $V_{b, i} = 0$，否则：

     $$f = \left\lfloor \frac{G_{b, i}}{P_{\mathrm{cp}}} \right\rfloor, \qquad r = G_{b, i} - f \cdot P_{\mathrm{cp}}, \qquad \mathrm{tail} = \max\!\left(0,\; \min(r - R \cdot I,\; I)\right)$$

     $$V_{b, i} = \min\!\left(L_b,\; f \cdot I + \mathrm{tail}\right)$$

4. **加权 ReLU 得分计算**：

   对每个可见逻辑位置 $j \in [0, V_{b, i})$：

   $$\mathrm{score}_{t, j} = \sum_{h=0}^{31} w_{t, h} \cdot \mathrm{ReLU}\!\left(\tilde{q}_{t, h}^\top \tilde{k}_{b, j}\right)$$

5. **Top-K 选择与输出填充**：

   令有效输出数 $K_{\mathrm{eff}} = \min(V_{b, i}, \mathrm{topk})$（当前固定 $\mathrm{topk}=2048$）：

   - **索引输出**：从 $[0, V_{b, i})$ 中选出 $\mathrm{score}_{t, j}$ 最大的 $K_{\mathrm{eff}}$ 个局部逻辑索引，以**未排序**方式写入 `indices[t, 0, :K_eff]`；当 $V_{b, i} < \mathrm{topk}$ 时，其余槽位补 `-1`。
   - **得分输出**：DCP 模式下将与 `indices[t, 0, :K_eff]` 一一对应的 BF16 得分写入 `scores[t, 0, :K_eff]`，不足槽位补 `-inf`；非 DCP 模式下不返回得分，`scores` 为长度 0 的 BF16 空张量 `[0]`。

## 函数原型

```text
flashinfer.attention.quant_lightning_indexer(
    query,
    key,
    weights,
    query_scale,
    key_scale,
    cu_seqlens_q,
    seqused_k,
    block_table,
    *,
    causal_seqlens_kv_global=None,
    cp_world=1,
    cp_rank=0,
    cp_kv_cache_interleave_size=128,
    topk=2048,
    max_kv_len=None,
    out=None,
    backend="auto",
    kernel_id=None,
)
```

公共入口 `flashinfer.attention.quant_lightning_indexer`，同一函数也装在 `flashinfer.quant_lightning_indexer` 下。末尾三个仅关键字参数由框架统一注入，含义见 [公共入口约定](../README.md#公共入口约定)。

## 参数说明

前 8 个 Tensor 参数可以按位置传入，其余参数仅支持关键字传入。

| 输入 | dtype | shape | 是否必填及参数含义 |
| --- | --- | --- | --- |
| `query` | `float8_e4m3fn` | `[T, 32, 128]` | **必填**。MXFP8 量化后的 query 张量，按 TND 排布。 |
| `key` | `float8_e4m3fn` | `[P, 128, 1, 128]` | **必填**。MXFP8 量化后的分页 key cache，按 PA128（`PA_BBND`）排布。 |
| `weights` | `float32` / `bfloat16` | `[T, 32]` | **必填**。每个 query token 在 32 个 head 上的 ReLU 得分加权系数。 |
| `query_scale` | `float8_e8m0fnu` | `[T, 32, 2, 2]` | **必填**。`query` 对应的 E8M0 分组量化 scale（沿 `D=128` 每 32 个元素一组）。 |
| `key_scale` | `float8_e8m0fnu` | `[P, 128, 1, 2, 2]` | **必填**。`key` 对应的 E8M0 分组量化 scale（沿 `D=128` 每 32 个元素一组）。 |
| `cu_seqlens_q` | `int32` | `[B + 1]` | **必填**。各请求的 query 累计长度前缀和，相邻两项之差为该请求的 query token 数。 |
| `seqused_k` | `int32` | `[B]` | **必填**。各请求在本 rank 的有效 KV token 数。 |
| `block_table` | `int32` | `[B, pages]` | **必填**。各请求对应的物理页表，记录逻辑页到物理页号的映射。 |
| `causal_seqlens_kv_global` | `int32` | `[B]` | **可选**，默认 `None`。为 `None` 时为非 DCP 模式；传入时启用 DCP 模式，表示各请求在全局视角下的因果截止长度。 |

| 选项 | 类型 | 默认值 | 参数含义 |
| --- | --- | --- | --- |
| `cp_world` | `int` | `1` | DCP 总分片 rank 数。非 DCP 模式下忽略。 |
| `cp_rank` | `int` | `0` | 当前 rank 编号。非 DCP 模式下忽略。 |
| `cp_kv_cache_interleave_size` | `int` | `128` | DCP 交错分片的块大小（单位 token）。非 DCP 模式下忽略。 |
| `topk` | `int` | `2048` | 每个 query token 选取的得分最高的局部逻辑索引数量。 |
| `max_kv_len` | `int` | `None` | 可选的 KV 长度上限，未指定时由 `block_table` 列数决定。 |

## 输出说明

返回值始终为二元组 `(indices, scores)`：

| 输出 | dtype | shape | 含义 |
| --- | --- | --- | --- |
| `indices` | `int32` | `[T, 1, 2048]` | 选中的本 rank 局部逻辑 KV 索引（未排序，无重复，有效范围 `[0, V_{b, i})`）；有效可见 token 数不足 `2048` 时尾部槽位补 `-1`。 |
| `scores` | `bfloat16` | DCP：`[T, 1, 2048]`；非 DCP：`[0]` | DCP 模式下为与 `indices` 一一对应的局部得分，不足 `2048` 时尾部槽位补 `-inf`；非 DCP 模式下返回长度 0 的一维空张量。 |

## 维度约束

| 维度 | 取值范围 | 倍数 |
| --- | --- | --- |
| `T`（非 DCP） | `[1, 4096]` | `1` |
| `B`（非 DCP） | `[1, 256]` | `1` |
| `T`（DCP） | `[1, 256]` | `1` |
| `B`（DCP） | `[1, 64]` | `1` |
| `H` | 固定 `32` | `32` |
| `D` | 固定 `128` | `128` |
| `page_size` | 固定 `128` | `128` |
| `P` | `>= 1` | `1` |
| `pages`（非 DCP） | 有效容量 `C <= 4194304`（`min(pages * 128, ceil(max_kv_len / 128) * 128)`） | `1` |
| `pages`（DCP） | `[1, 8256]`（内部按 `131200` 封顶） | `1` |
| `topk` | 固定 `2048` | `2048` |

## dtype 组合

共 2 组（`weights` 支持 `float32` 或 `bfloat16`），不在表内的组合会被能力检查拒绝。列顺序为 `query`、`key`、`weights`、`query_scale`、`key_scale`、`cu_seqlens_q`、`seqused_k`、`block_table`、`indices`、`scores`。

```text
  float8_e4m3fn, float8_e4m3fn, float32, float8_e8m0fnu, float8_e8m0fnu, int32, int32, int32, int32, bfloat16
  float8_e4m3fn, float8_e4m3fn, bfloat16, float8_e8m0fnu, float8_e8m0fnu, int32, int32, int32, int32, bfloat16
```

## 调用示例

下面给出非 DCP 与 DCP 两种模式的显式传参示例（完整可运行的数值验证样例构造见 [`cases.py`](../../../flashinfer/operators/attention/quant_lightning_indexer/cases.py)）：

```python
import torch
import flashinfer

B, q_per_batch, kv_len = 2, 6, 4096
T = B * q_per_batch
pages_per_batch = kv_len // 128
P = B * pages_per_batch

query = torch.empty((T, 32, 128), dtype=torch.float8_e4m3fn, device="npu")
key = torch.empty((P, 128, 1, 128), dtype=torch.float8_e4m3fn, device="npu")
weights = torch.empty((T, 32), dtype=torch.float32, device="npu")  # 或 torch.bfloat16
query_scale = torch.empty((T, 32, 2, 2), dtype=torch.float8_e8m0fnu, device="npu")
key_scale = torch.empty((P, 128, 1, 2, 2), dtype=torch.float8_e8m0fnu, device="npu")
cu_seqlens_q = torch.arange(0, T + 1, q_per_batch, dtype=torch.int32, device="npu")
seqused_k = torch.full((B,), kv_len, dtype=torch.int32, device="npu")
block_table = torch.arange(P, dtype=torch.int32, device="npu").reshape(B, pages_per_batch)

# 非 DCP 模式：indices [T, 1, 2048] int32，scores [0] bfloat16
indices, scores = flashinfer.quant_lightning_indexer(
    query,
    key,
    weights,
    query_scale,
    key_scale,
    cu_seqlens_q,
    seqused_k,
    block_table,
)

# DCP 模式：indices [T, 1, 2048] int32，scores [T, 1, 2048] bfloat16
causal_seqlens_kv_global = torch.full((B,), kv_len * 2, dtype=torch.int32, device="npu")
indices_dcp, scores_dcp = flashinfer.quant_lightning_indexer(
    query,
    key,
    weights.to(torch.bfloat16),
    query_scale,
    key_scale,
    cu_seqlens_q,
    seqused_k,
    block_table,
    causal_seqlens_kv_global=causal_seqlens_kv_global,
    cp_world=2,
    cp_rank=0,
    cp_kv_cache_interleave_size=128,
    topk=2048,
)
```

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `catlass_dsl/attention/quant_lightning_indexer/Ascend950` | jit | — |

设备源码在 [`flashinfer/catlass_dsl/attention/quant_lightning_indexer`](../../../flashinfer/catlass_dsl/attention/quant_lightning_indexer)（各路径 kernel 位于其 `kernels/` 子目录），依赖可选 `ascend-catlass`；设置 `FLASHINFER_NPU_JIT_DISABLE=1` 时该实现不可用。

## 数值验证

样例与参考实现在 [`cases.py`](../../../flashinfer/operators/attention/quant_lightning_indexer/cases.py)，测试脚本是 [`test_quant_lightning_indexer.py`](../../../tests/operators/test_quant_lightning_indexer.py)。

| 输出 | 校验口径 |
| --- | --- |
| `indices` | 有效槽位数量、范围与唯一性完全匹配；Top-2048 相对 CPU 参考 `golden()` 召回率 `>= 0.99` |
| `scores`（DCP） | padding 槽位严格为 `-inf`；命中索引的 BF16 得分与 CPU 参考 `golden()`（Fixpipe `ReLU + FP32->BF16` 及偶/奇两路 BF16 累加语义）对齐 |

验收口径见 [测试与支持声明](../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../tests/README.md#怎么跑)。
