# mixed_quant_flash_attn_metadata

## 产品支持情况

Ascend950（A5）。后端为 `ascendc`，实现声明图捕获能力 `capture_safe`。

## 功能说明

生成 INT32 FA/FD 调度表，供 [mixed_quant_flash_attn](mixed_quant_flash_attn.md) 使用。两个接口使用相同的 batch、头数、布局、mask 和长度参数。

## 函数原型

```text
flashinfer.mixed_quant_flash_attn_metadata(
    num_heads_q,
    num_heads_kv,
    head_dim,
    cu_seqlens_q,
    seqused_kv,
    *,
    seqused_q=None,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    mask_mode=0,
    layout_q='TND',
    layout_kv='PA_BNBD',
    layout_out='TND',
    bn_split_mode=0,
    out=None,
    backend=None,
    kernel_id=None,
)
```

公共入口 `flashinfer.mixed_quant_flash_attn_metadata` 也可通过 `flashinfer.attention` 调用。末尾三个仅关键字参数由框架统一注入，含义见 [公共入口约定](../README.md#公共入口约定)。

## 参数说明

前五个参数可按表中顺序传入。其余参数按名字传入。

| 输入或选项 | 类型或 shape | 是否必填及用途 |
| --- | --- | --- |
| `num_heads_q`、`num_heads_kv` | `int` | 必填。分别填写 `Hq`、`Hkv`。 |
| `head_dim` | `int` | 必填。填写逻辑维度 `D`，支持 `128` 和 `256`。 |
| `cu_seqlens_q` | INT32 `[B+1]` | 必填。与主算子相同，由此推导 `B`。 |
| `seqused_kv` | INT32 `[B]` | 必填。与主算子相同。 |
| `seqused_q` | INT32 `[B]` | 默认 `None`。主算子传入时，生成器使用相同的有效长度。 |
| `max_seqlen_q`、`max_seqlen_kv` | `int` | 均默认 `-1`，取值与主算子一致。 |
| `mask_mode` | `int` | 默认 `0`，支持 `0` 和 `3`，与主算子一致。 |
| `layout_q`、`layout_out` | `str` | 均默认且仅接受 `TND`，由 Python 接口校验。 |
| `layout_kv` | `str` | 默认 `PA_BNBD`，与主算子一致。 |
| `bn_split_mode` | `int` | 默认 `0`（`BN2_S1G_S2`），按 KV head 分任务，将组内 Q heads 合到 M 轴。传 `1`（`BN1_S1_S2`）时按 Q head 分任务。 |
| `out` | INT32 `[1,C]` | 默认 `None`。可传单个输出 Tensor，或只包含该 Tensor 的 tuple 或 list。 |

## 输出说明

| 输出 | dtype | shape | 含义 |
| --- | --- | --- | --- |
| `metadata` | INT32 | `[1,C]` | 设备侧 FA/FD 调度表，直接传给主算子的 `metadata`。 |

将 `16 * (1 + 108 * B * Hq)` 向上对齐到 4096 个元素得到 `C`，结果须在正 INT32 范围内。108 是分配容量使用的 AIC 和 AIV 合计核数上限。生成器按实际核数写入 16 个 INT32 的表头、所有 FA 记录和所有 FD 记录，每条核记录占 16 个 INT32。

## 维度约束

下表列出 [原生绑定](../../../flashinfer/ascendc/attention/mixed_quant_flash_attn_metadata/implementation.py) 的维度符号和上界。

| 维度 | 取值范围 | 倍数 |
| --- | --- | --- |
| `Batch` | `[1, INT32_MAX]` | `1` |
| `BatchPlusOne` | `[1, INT32_MAX]` | `1` |
| `Schedule` | `[1, INT32_MAX]` | `1` |

## 调用选项

本接口与主算子共用 `backend` 和 `out` 约定，见 [主算子的调用选项](mixed_quant_flash_attn.md#调用选项)。本接口的 kernel ID 见 [实现](#实现)。

## 调用示例

生成调度表后，将返回值传给主算子的 `metadata`。完整的两步调用见 [主算子的调用示例](mixed_quant_flash_attn.md#调用示例)。

### 图捕获

调度生成器可单独 capture，也可和主算子同图。调用方在 capture 前为生成器预分配 `out=metadata` 并执行 eager warmup。同图时依次调用生成器和主算子，主算子读取生成器写入的同一块 `metadata` 缓冲区。capture 和 replay 期间保持张量地址、shape、dtype、stride 和标量选项固定。replay 前可原地更新 `seqused_kv`，有效长度须在页表和缓存容量内。验证覆盖有效 KV 长度变化触发 FlashDecoding 开关，并与 eager 逐字段和逐元素比较。 [调度生成器图验证](../../../tests/operators/test_mixed_quant_flash_attn_metadata_graph.py)

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/attention/mixed_quant_flash_attn_metadata/native/Ascend950` | aot | 禁止 |

设备源码在 `csrc/kernels/attention/mixed_quant_flash_attn_metadata`，算子类型 `FiMixedQuantFlashAttnMetadata`，工作区上界 268435456 字节。

## 数值验证

样例与容差在 [`cases.py`](../../../flashinfer/operators/attention/mixed_quant_flash_attn_metadata/cases.py)，脚本是 [`test_mixed_quant_flash_attn_metadata.py`](../../../tests/operators/test_mixed_quant_flash_attn_metadata.py)。

| 输出 | atol | rtol |
| --- | --- | --- |
| `metadata` | 0 | 0 |

`cases.py` 的 `comparison_mask` 逐元素比较已初始化的前缀，包括表头、调度记录和空闲核所在的槽位。

验收口径见 [测试与支持声明](../../development/testing.md)，本机运行方法见 [tests/README.md](../../../tests/README.md#怎么跑)。
