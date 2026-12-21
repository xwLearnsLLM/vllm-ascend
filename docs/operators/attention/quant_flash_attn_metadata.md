# quant_flash_attn_metadata

## 产品支持情况

Ascend950（A5）、Ascend910B（A2）、Ascend910C（A3）。后端为 `ascendc`。三个 SoC 的实现都声明图捕获能力 `capture_safe`。

## 功能说明

生成 C4A4 的 FA/FD 调度（`quant_mode=5` 或 `14`）或 INT8 V6 调度（`quant_mode=12`）。

两种模式使用相同的原生 `aclnnFiQuantFlashAttnMetadataGetWorkspaceSize` 和 `aclnnFiQuantFlashAttnMetadata` 签名。C4A4 输出 INT32 `[1, C]`，A2/A3 INT8 输出 INT32 `[2, 4096]`。

## 函数原型

```text
flashinfer.quant_flash_attn_metadata(
    num_heads_q,
    num_heads_kv,
    head_dim,
    cu_seqlens_q,
    seqused_kv,
    seqused_q=None,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    head_dim_v=None,
    mask_mode=0,
    layout_q='TND',
    layout_q_descale=None,
    layout_kv='PA_BBND',
    layout_out='TND',
    quant_mode=5,
    *,
    out=None,
    backend=None,
    kernel_id=None,
)
```

公共入口 `flashinfer.quant_flash_attn_metadata`，同一函数也装在 `flashinfer.attention` 下。末尾三个仅关键字参数由框架统一注入，含义见 [公共入口约定](../README.md#公共入口约定)。

## 参数说明

五个必填参数可以按表中顺序传入。

| 输入或选项 | 类型或 shape | 是否必填及用途 |
| --- | --- | --- |
| `num_heads_q`、`num_heads_kv` | `int` | 必填。分别填写 `Hq` 和 `Hkv`。 |
| `head_dim` | `int` | 必填。填写逻辑维度 `D`，支持 `128` 和 `256`。 |
| `cu_seqlens_q` | INT32 `[B+1]` | 必填。与主算子使用相同的 Q 累计长度，`B` 从该 Tensor 推导。 |
| `seqused_kv` | INT32 `[B]` | 必填。与主算子使用相同的 KV 有效长度。 |
| `seqused_q` | INT32 `[B]` | 默认 `None`。主算子指定了有效 Q 长度时，同步传给生成器。 |
| `max_seqlen_q`、`max_seqlen_kv` | `int` | 均默认 `-1`，表示未指定。指定时须为正 INT32。 |
| `head_dim_v` | `int` 或 `None` | 默认 `None`，即使用 `head_dim`。指定时须等于 `head_dim`。 |
| `mask_mode` | `int` | 默认 `0`，支持 `0` 和 `3`。与主算子一致。 |
| `layout_q`、`layout_out` | `str` | 均默认并固定为 `TND`。 |
| `layout_q_descale` | `str` | 默认 `TND`，也支持 `N2TGD`。与主算子一致。 |
| `layout_kv` | `str` | 默认 `PA_BBND`，也支持 `PA_BNBD` 和 `PA_NZ`。与主算子一致。 |
| `quant_mode` | `int` | 默认 `5`。`5` 和 `14` 生成相同的 C4A4 调度，分别对应主算子的分页和静态 V scale。 |
| `out` | INT32 `[1,C]` | 默认 `None`。可传单个输出 Tensor，或只包含该 Tensor 的 tuple 或 list。 |

## 输出说明

| 输出 | dtype | shape | 含义 |
| --- | --- | --- | --- |
| `metadata` | INT32 | `[1,C]` | 设备侧 FA/FD 调度表，直接传给主算子的 `metadata`。 |

将 `16 * (1 + 108 * B * Hq)` 向上对齐到 4096 个元素得到 `C`。108 是用于分配容量的 AIC 和 AIV 合计核数上限。AICPU 按实际有效核数写入表头和调度记录。批次重排或有效长度变动后，重新生成调度表。

## 维度约束

下表是原生 ABI 自己的维度符号，与上文公共接口的命名不是一套，仅用于核对绑定声明的上界。

| 维度 | 取值范围 | 倍数 |
| --- | --- | --- |
| `Batch` | `[1, INT32_MAX]` | `1` |
| `BatchPlusOne` | `[1, INT32_MAX]` | `1` |
| `Schedule` | `[1, INT32_MAX]` | `1` |

## 调用选项

本接口与主算子共用 `backend`、`kernel_id` 和输出缓冲约定，见 [quant_flash_attn 的调用选项](quant_flash_attn.md#调用选项)。

## 调用示例

本接口只产出调度表，随后原样传给主算子。完整的两步调用见 [quant_flash_attn 的 arch22 INT8 分页模式](quant_flash_attn.md#arch22-int8-分页模式)；C4A4 走同一形态，分页 V scale 用默认的 `5`，静态 V scale 用 `14`。

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/attention/quant_flash_attn_metadata/native/Ascend910B` | aot | 禁止 |
| `ascendc/attention/quant_flash_attn_metadata/native/Ascend910C` | aot | 禁止 |
| `ascendc/attention/quant_flash_attn_metadata/native/Ascend950` | aot | 禁止 |

设备源码在 `csrc/kernels/attention/quant_flash_attn_metadata`，算子类型 `FiQuantFlashAttnMetadata`，工作区上界 268435456 字节。

## 数值验证

样例与容差在 [`cases.py`](../../../flashinfer/operators/attention/quant_flash_attn_metadata/cases.py)，脚本是 [`test_quant_flash_attn_metadata.py`](../../../tests/operators/test_quant_flash_attn_metadata.py)。

| 输出 | atol | rtol |
| --- | --- | --- |
| `metadata` | 0 | 0 |

`cases.py` 另外定义了 `comparison_mask`、`parameters_for`。

验收口径见 [测试与支持声明](../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../tests/README.md#怎么跑)。
