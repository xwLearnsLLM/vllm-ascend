# mixed_quant_flash_attn

## 产品支持情况

Ascend950（A5）。后端为 `ascendc`，实现声明图捕获能力 `capture_safe`。

## 功能说明

`flashinfer.mixed_quant_flash_attn_metadata` 生成设备侧 INT32 FA/FD 调度表。见 [调度生成器](mixed_quant_flash_attn_metadata.md)。`flashinfer.mixed_quant_flash_attn` 使用 BF16 Q 和分页 FP4 KV，返回 BF16 Attention 和可选的 FP32 LSE。两个算子分别构建 Ascend950 AOT 包。

下面的 shape 使用 PyTorch 张量维度。`B` 是请求数，`Tq` 是拼接后的 Q token 总数，`Hq` 和 `Hkv` 分别是 Q 和 KV 头数，`D` 是逻辑 head dim。`P` 是 KV cache 的物理页数，`S` 是每页 token 数，`Pmax` 是页表的列数。

`D` 支持 128 和 256，`S` 支持 64、128、256、512。`1 <= B <= 65535`，`1 <= Hkv <= Hq <= 256`，`Hq` 能被 `Hkv` 整除，`Hq / Hkv <= 64`。FP4×2 对应 `torch.float4_e2m1fn_x2`，每字节存两个 E2M1 值。E8M0 对应 `torch.float8_e8m0fnu`。

## 函数原型

```text
flashinfer.mixed_quant_flash_attn(
    q,
    k,
    v,
    k_descale,
    v_descale,
    *,
    block_table,
    cu_seqlens_q,
    seqused_kv,
    metadata,
    seqused_q=None,
    softmax_scale=1.0,
    mask_mode=0,
    attn_mask=None,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_kv='PA_BNBD',
    return_softmax_lse=False,
    out=None,
    backend=None,
    kernel_id=None,
)
```

公共入口 `flashinfer.mixed_quant_flash_attn` 也可通过 `flashinfer.attention` 调用。末尾三个仅关键字参数由框架统一注入，含义见 [公共入口约定](../README.md#公共入口约定)。

## 参数说明

`q`、`k`、`v`、`k_descale` 和 `v_descale` 可以按位置传入。其余参数按名字传入。

| 输入 | dtype | shape | 是否必填及用途 |
| --- | --- | --- | --- |
| `q` | BF16 | `[Tq,Hq,D]` | 必填。按请求顺序拼接为 TND，`Tq >= 1`。 |
| `k`、`v` | FP4×2 | 见下方 KV 布局表 | 必填。K、V 采用同一布局和 shape。 |
| `k_descale`、`v_descale` | BF16 或 E8M0 | 见下方 KV 布局表 | 必填。两份 scale 使用同一 dtype，分别按每个 KV token、每个 KV 头、每 32 个 D 元素分组。 |
| `block_table` | INT32 | `[B,Pmax]` | 必填。每行前 `ceil(seqused_kv[b] / S)` 个页号有效，取值范围为 `[0,P)`。`S * Pmax` 须在正 INT32 范围内。 |
| `cu_seqlens_q` | INT32 | `[B+1]` | 必填。Q 累计长度从 0 开始，单调不减，末项为 `Tq`。 |
| `seqused_kv` | INT32 | `[B]` | 必填。每个请求参与计算的 KV token 数，取值范围为 `[0,S * Pmax]`。 |
| `metadata` | INT32 | `[1,C]` | 必填。使用配套生成器产生与本次调用匹配的调度表。 |
| `seqused_q` | INT32 | `[B]` | 可选，默认 `None`。每个请求的有效 Q 长度，范围为 0 到对应的 `cu_seqlens_q` 差值。省略时整段有效。 |
| `attn_mask` | INT8 | `[2048,2048]` | `mask_mode=3` 时提供对角线上方为 1 的 causal 模板，`mask_mode=0` 时省略。 |

| `layout_kv` | `k`、`v` 的 shape | `k_descale`、`v_descale` 的 shape |
| --- | --- | --- |
| `PA_BNBD` | `[P,Hkv,S,D/2]` | `[P,Hkv,S,D/32]` |
| `PA_BBND` | `[P,S,Hkv,D/2]` | `[P,S,Hkv,D/32]` |
| `PA_NZ` | `[P,Hkv,D/16,S,8]` | `[P,Hkv,D/32,S]` |

所有 Tensor 位于同一 NPU，物理格式为 ND。K/V 和两份 scale 使用相同的物理页号和页内 token 偏移。缓存的内层维度须连续，`PA_BBND` 的页轴以及 `PA_BNBD`、`PA_NZ` 的页轴和 KV 头轴可使用正 stride，页和 KV 头的存储区域须互不重叠。其他输入和输出须连续。

| 选项 | 类型 | 默认值 | 取值及用途 |
| --- | --- | --- | --- |
| `softmax_scale` | `float` | `1.0` | QK 分数的缩放系数，须为可用 FP32 表示的有限正数，常用 `D**-0.5`。 |
| `mask_mode` | `int` | `0` | `0` 为无 mask，`3` 为右下 causal。对请求内 Q token `i`，后者保留满足 `j <= i + Lkv - Lq` 的有效 KV token `j`，其中 `Lq` 和 `Lkv` 为有效长度。 |
| `max_seqlen_q`、`max_seqlen_kv` | `int` | 均为 `-1` | 正 INT32 值须覆盖对应的最大有效长度。`-1` 表示未指定上限。 |
| `layout_kv` | `str` | `PA_BNBD` | 支持 `PA_BNBD`、`PA_BBND` 和 `PA_NZ`。 |
| `return_softmax_lse` | `bool` | `False` | 为 `True` 时计算并返回每个 Q 头和 token 对应的 LSE。 |
| `out` | 两个 Tensor 组成的 tuple 或 list | `None` | 按 `(attn_out, softmax_lse)` 提供输出缓冲。关闭 LSE 时第二项传 FP32 空 Tensor。 |

## 输出说明

返回值始终是 `(attn_out, softmax_lse)`。

| 输出 | dtype | shape | 含义 |
| --- | --- | --- | --- |
| `attn_out` | BF16 | `[Tq,Hq,D]` | TND Attention 结果。Q padding、空 KV 和 causal 全遮蔽行输出 0。 |
| `softmax_lse` | FP32 | 启用时为 `[Hq,Tq]`，关闭时为 `[0]` | 有效行返回自然对数的 log-sum-exp，无效行返回 `+inf`。 |

## 维度约束

下表列出 [原生绑定](../../../flashinfer/ascendc/attention/mixed_quant_flash_attn/implementation.py) 的维度符号和上界。公共接口的张量形状与取值要求见 [参数说明](#参数说明)。

| 维度 | 取值范围 | 倍数 |
| --- | --- | --- |
| `Batch` | `[1, INT32_MAX]` | `1` |
| `BatchPlusOne` | `[1, INT32_MAX]` | `1` |
| `HeadDim` | `[128, 256]` | `128` |
| `Heads` | `[1, INT32_MAX]` | `1` |
| `KvAxis1` | `[1, INT32_MAX]` | `1` |
| `KvAxis2` | `[1, INT32_MAX]` | `1` |
| `KvFractals` | `[8, 16]` | `8` |
| `KvHeads` | `[1, INT32_MAX]` | `1` |
| `PackedHeadDim` | `[64, 128]` | `64` |
| `Page` | `[1, INT32_MAX]` | `1` |
| `PageSlots` | `[1, INT32_MAX]` | `1` |
| `Pages` | `[1, INT32_MAX]` | `1` |
| `ScaleAxis1` | `[1, INT32_MAX]` | `1` |
| `ScaleAxis2` | `[1, INT32_MAX]` | `1` |
| `ScaleAxis3` | `[1, INT32_MAX]` | `1` |
| `Schedule` | `[1, INT32_MAX]` | `1` |
| `Tokens` | `[1, INT32_MAX]` | `1` |

## 调用示例

先生成调度表，再将它传给主算子。两次调用使用相同的长度、布局和 mask 参数。

```python
metadata = flashinfer.mixed_quant_flash_attn_metadata(
    num_heads_q, num_heads_kv, head_dim, cu_q, used_kv,
    layout_kv="PA_BNBD", backend="ascendc",
)
output, lse = flashinfer.mixed_quant_flash_attn(
    q, k, v, k_descale, v_descale,
    block_table=page_table, cu_seqlens_q=cu_q, seqused_kv=used_kv,
    metadata=metadata, layout_kv="PA_BNBD", softmax_scale=head_dim**-0.5,
    return_softmax_lse=True, backend="ascendc",
)
```

## 调用选项

`backend`、`kernel_id` 和 `out` 的含义见 [公共入口约定](../README.md#公共入口约定)。可选 kernel ID 见本页 [实现](#实现) 和 [metadata 页的实现](mixed_quant_flash_attn_metadata.md#实现)。

省略 `out` 时由接口分配输出。传入缓冲时，dtype 和 shape 须匹配 [输出说明](#输出说明)，并与输入位于同一 NPU。输出缓冲使用连续 ND，且与其他参数的存储区域互不重叠。

## 图捕获

Ascend950 的混合量化主算子和调度生成器均支持 ACLGraph 固定缓冲区回放。单独捕获主算子时，在图外生成 `metadata`、预分配 `out=(attn_out, softmax_lse)` 并执行 eager warmup。此方式在 replay 期间复用固定调度，验证覆盖原地更新 V 后的多次 replay。 [主算子图验证](../../../tests/operators/test_mixed_quant_flash_attn_graph.py)

同图生成调度的调用条件见 [metadata 的图捕获](mixed_quant_flash_attn_metadata.md#图捕获)。两个实现的回放证据绑定到 Ascend950DT_9572、CANN 9.2.1 和 torch_npu 2.10.0.post7。

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/attention/mixed_quant_flash_attn/native/Ascend950` | aot | 禁止 |

设备源码在 `csrc/kernels/attention/mixed_quant_flash_attn`，算子类型 `FiMixedQuantFlashAttn`，工作区上界 33554432 字节。

本算子的 `csrc/kernels/attention/mixed_quant_flash_attn/op_kernel/arch35/` 和 `csrc/kernels/attention/common/op_kernel/` 下的 FIA V5 头文件源自 ops-transformer 的 FIA V5 arch35 及其头文件依赖，来源提交为 `ec3ea705d1df5a5a9e25c13e5fe044b51691bb3b`。源文件保留版权声明，许可全文见 [CANN Open Software License Agreement Version 2.0](../../../LICENSES/CANN-Open-Software-License-2.0.txt)。

## 数值验证

样例与容差在 [`cases.py`](../../../flashinfer/operators/attention/mixed_quant_flash_attn/cases.py)，脚本是 [`test_mixed_quant_flash_attn.py`](../../../tests/operators/test_mixed_quant_flash_attn.py)。

| 输出 | atol | rtol |
| --- | --- | --- |
| `attn_out` | 0.0001 | 0.0078125 |
| `softmax_lse` | 2.5e-05 | 0.005 |

验收口径见 [测试与支持声明](../../development/testing.md)，本机运行方法见 [tests/README.md](../../../tests/README.md#怎么跑)。
