# quant_flash_attn

## 产品支持情况

Ascend950（A5）、Ascend910B（A2）、Ascend910C（A3）。后端为 `ascendc`。三个 SoC 的实现都声明图捕获能力 `capture_safe`。

## 功能说明

分页或非分页稠密量化注意力，元数据为 C4A4（`quant_mode=5` 或 `14`，Ascend950）或 INT8（`quant_mode=12`，Ascend910B/Ascend910C）。

`flashinfer.quant_flash_attn_metadata` 生成设备侧 INT32 FA/FD 调度表。主算子 `flashinfer.quant_flash_attn` 接收兼容的调度表，返回 BF16 Attention 和可选的 FP32 LSE。两个算子各自构建并发布 AOT 包。

下面的 shape 使用 PyTorch 张量维度。`B` 是请求数，`Tq` 和 `Tkv` 分别是整个 batch 拼接后的 Q 和非分页 KV token 数，`Sq` 和 `Skv` 是定长布局（`BSND`/`BNSD`）下的 Q 和 KV 序列长度，`Hq` 和 `Hkv` 是 Q 和 KV 头数，`G = Hq / Hkv` 是每个 KV 头对应的 Q 头数，`D` 是逻辑 head dim。`P` 是分页 KV cache 的物理页总数，`S` 是每页 token 数，`Pmax` 是每个请求在页表中最多可引用的页数。

`D` 支持 128 和 256。分页模式下 `S` 支持 64、128、256、512 和 1024。`B` 最大为 65535，`Hq` 和 `Hkv` 各最多为 256，`Hq` 须能被 `Hkv` 整除，`G` 最大为 64。FP4×2 对应 `torch.float4_e2m1fn_x2`，每字节存两个 FP4 值。E8M0 对应 `torch.float8_e8m0fnu`。

## 函数原型

```text
flashinfer.quant_flash_attn(
    q,
    k,
    v,
    q_descale,
    k_descale,
    v_descale,
    *,
    metadata,
    block_table=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    quant_mode=5,
    attn_mask=None,
    softmax_scale=1.0,
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_q='TND',
    layout_q_descale=None,
    layout_kv='PA_BBND',
    layout_out='TND',
    return_softmax_lse=False,
    quant_schema=2,
    p_scale=None,
    out=None,
    backend=None,
    kernel_id=None,
)
```

公共入口 `flashinfer.quant_flash_attn`，同一函数也装在 `flashinfer.attention` 下。末尾三个仅关键字参数由框架统一注入，含义见 [公共入口约定](../README.md#公共入口约定)。

## 参数说明

`q`、`k`、`v` 和三个 descale 可以按位置传入。其余参数按名字传入。

| 输入 | dtype | shape | 是否必填及用途 |
| --- | --- | --- | --- |
| `q` | FP4×2 | `TND`: `[Tq,Hq,D/2]`；`BSND`: `[B,Sq,Hq,D/2]`；`BNSD`: `[B,Hq,Sq,D/2]` | 必填。排布由 `layout_q` 指定。 |
| `k`、`v` | FP4×2 | 见下方 KV 布局表 | 必填。K、V 使用相同 shape，支持分页或与 `layout_q` 一致的非分页稠密布局。 |
| `q_descale` | E8M0 | 见下方 Q descale 布局表 | 必填。形状由 `layout_q_descale` 决定（省略时默认与 `layout_q` 一致）。 |
| `k_descale` | E8M0 | 见下方 KV 布局表 | 必填。按 `layout_kv` 存储。 |
| `v_descale` | E8M0 | 模式 5 见下表，模式 14 为 `[Hkv,D,2]` | 必填。由 `quant_mode` 指定排布。 |
| `metadata` | INT32 | `[1,C]` | 必填。与本次输入匹配的 FA/FD 调度表，使用 `quant_flash_attn_metadata` 的返回值。 |
| `block_table` | INT32 | `[B,Pmax]` | 分页 KV（`PA_*`）必填，非分页稠密 KV 须为 `None`。每行列出一个请求使用的物理页，有效页号须指向当前 KV cache，`S * Pmax` 须在正 INT32 范围内。 |
| `cu_seqlens_q` | INT32 | `[B+1]` | `layout_q='TND'` 必填，`BSND`/`BNSD` 须为 `None`。每个请求的 Q 累计长度，从 `0` 开始，末项为 `Tq`。 |
| `cu_seqlens_kv` | INT32 | `[B+1]` | 非分页 `layout_kv='TND'` 必填，其余布局须为 `None`。每个请求的物理 KV 累计长度，从 `0` 开始，末项为 `Tkv`。 |
| `seqused_q` | INT32 | `[B]` | 可选，默认 `None`。提供时指定每个请求实际参与计算的 Q token 数。 |
| `seqused_kv` | INT32 | `[B]` | 分页 KV（`PA_*`）必填；非分页稠密 KV 可选，提供时指定每个请求实际参与计算的 KV token 数。 |
| `attn_mask` | INT8 | `[2048,2048]` | 可选，默认 `None`。`mask_mode=0` 时须为 `None`；`mask_mode=3` 时传 `None` 走零 DMA 隐式右下 causal 掩码，传非空 INT8 `[2048,2048]`（0 保留、非 0 屏蔽）则在跨越对角线窗口中真实读取并施加显式掩码。 |

### Q descale 排布（C4A4）

| `layout_q` | `layout_q_descale` | `q_descale` shape | 路径说明 |
| --- | --- | --- | --- |
| `TND` | `TND`（默认） | `[Tq,Hq,D/64,2]` | 通用标准排布。`G > 1` 且 `1 <= max_seqlen_q <= 16`（且与 `metadata` 一致）时自动路由 Decode ND 合轴路径，否则走 Prefill DN 路径。 |
| `TND` | `N2TGD` | `[Hkv,Tq,G,D/64,2]` | Decode 专用打包排布，始终路由 Decode ND 合轴路径。 |
| `BSND` | `BSND`（默认） | `[B,Sq,Hq,D/64,2]` | 通用标准排布。`G > 1` 且 `1 <= max_seqlen_q <= 16`（且与 `metadata` 一致）时自动路由 Decode ND 合轴路径，否则走 Prefill DN 路径。 |
| `BSND` | `BN2SGD` | `[B,Hkv,Sq,G,D/64,2]` | Decode 专用打包排布，始终路由 Decode ND 合轴路径。 |
| `BNSD` | `BNSD`（默认） | `[B,Hq,Sq,D/64,2]` | 固定走 Prefill DN 路径。 |

### KV 布局表（C4A4）

| `layout_kv` | `k`、`v` 的 shape | `k_descale` 的 shape | `quant_mode=5` 时的 `v_descale` shape |
| --- | --- | --- | --- |
| `PA_BBND` | `[P,S,Hkv,D/2]` | `[P,S,Hkv,D/64,2]` | `[P,S/64,Hkv,D,2]` |
| `PA_BNBD` | `[P,Hkv,S,D/2]` | `[P,Hkv,S,D/64,2]` | `[P,Hkv,S/64,D,2]` |
| `PA_NZ` | `[P,Hkv,D/64,S,32]` | `[P,Hkv,S/16,D/64,16,2]` | `[P,Hkv,D/16,S/64,16,2]` |
| `TND`（非分页，需 `layout_q='TND'`） | `[Tkv,Hkv,D/2]` | `[Tkv,Hkv,D/64,2]` | `[Tvscale,Hkv,D,2]`，其中 `Tvscale = sum_b ceil((cu_seqlens_kv[b+1]-cu_seqlens_kv[b])/64)` |
| `BSND`（非分页，需 `layout_q='BSND'`） | `[B,Skv,Hkv,D/2]` | `[B,Skv,Hkv,D/64,2]` | `[B,ceil(Skv/64),Hkv,D,2]` |
| `BNSD`（非分页，需 `layout_q='BNSD'`） | `[B,Hkv,Skv,D/2]` | `[B,Hkv,Skv,D/64,2]` | `[B,Hkv,ceil(Skv/64),D,2]` |

当 `quant_mode=14` 时，所有分页和非分页 KV 布局均使用连续的 `[Hkv,D,2]`。每个 KV 头的每个通道使用一个固定的 V 反量化系数，所有请求、页和 token 共用。调用方须提前将同一个 E8M0 编码写入末维的两个位置，分别用于每 64 个 token 中的前 32 个和后 32 个。静态模式只改变 `v_descale` 的排布，`k`、`v` 和 `k_descale` 仍按上表存储。

所有 Tensor 位于同一 NPU，物理存储格式为 ND，包括按 `PA_NZ` 逻辑排布的缓存。Q、Q descale、索引、长度、mask、metadata 以及非分页 KV/descale 要求连续存储。分页 KV 缓存及其 descale 的内层维度要求连续，`PA_BBND` 可在物理页轴上保留 stride，`PA_BNBD` 和 `PA_NZ` 可在物理页轴和 KV 头轴上保留 stride。

| 选项 | 类型 | 默认值 | 取值及用途 |
| --- | --- | --- | --- |
| `quant_mode` | `int` | `5` | `5` 为 Ascend950 C4A4 分页/按块 V scale，`14` 为静态 V scale（`[Hkv,D,2]`）；`12` 为 Ascend910B/910C INT8。 |
| `quant_schema` | `int` | `2` | `0` 为 OCP，`1` 为 CX（C7.25），`2` 为 CX Delta（P1.5 + C7.25）。 |
| `softmax_scale` | `float` | `1.0` | 作用于 QK 分数。须为可用 FP32 表示的有限正数，常用 `D**-0.5`。 |
| `mask_mode` | `int` | `0` | `0` 为无 mask，`3` 为右下 causal（支持 `attn_mask=None` 隐式掩码与非 `None` 显式 `[2048,2048]` 掩码）。 |
| `win_left`、`win_right` | `int` | 均为 `-1` | 两项均固定为 `-1`，表示无额外窗口限制。 |
| `max_seqlen_q`、`max_seqlen_kv` | `int` | 均为 `-1` | 取 `-1` 或正 INT32。`-1` 表示未指定，每个请求的有效长度由长度 Tensor 提供。 |
| `layout_q`、`layout_out` | `str` | 均为 `TND` | C4A4 支持 `TND`、`BSND`、`BNSD`，且 `layout_out` 须与 `layout_q` 一致。 |
| `layout_q_descale` | `str` 或 `None` | `None` | 省略时默认等于 `layout_q`。详见上方 Q descale 排布表。 |
| `layout_kv` | `str` | `PA_BBND` | 支持 `PA_BBND`、`PA_BNBD`、`PA_NZ` 及与 `layout_q` 一致的非分页 `TND`/`BSND`/`BNSD`。 |
| `return_softmax_lse` | `bool` | `False` | 为 `True` 时计算并返回每个 Q 头和 token 对应的 LSE。 |
| `out` | 两个 Tensor 组成的 tuple 或 list | `None` | 按 `(attn_out, softmax_lse)` 提供两个输出缓冲。关闭 LSE 时第二项传 FP32 空 Tensor。 |

## 输出说明

返回值始终是 `(attn_out, softmax_lse)`。

| 输出 | dtype | shape | 含义 |
| --- | --- | --- | --- |
| `attn_out` | BF16 | 与 `q` 的逻辑 shape 一致（末维为 `D`）：`TND` 为 `[Tq,Hq,D]`，`BSND` 为 `[B,Sq,Hq,D]`，`BNSD` 为 `[B,Hq,Sq,D]` | Attention 结果。 |
| `softmax_lse` | FP32 | 启用时 `TND` 为 `[Hq,Tq]`、`BSND`/`BNSD` 为 `[B,Hq,Sq]`；关闭时为 `[0]` | log-sum-exp 统计量；全被屏蔽或超出有效长度的行填 `+inf`。 |

## 维度约束

下表是 Ascend950 原生 ABI 的维度符号，与上文公共接口的命名不是一套，仅用于核对绑定声明的上界。

| 维度 | 取值范围 | 倍数 |
| --- | --- | --- |
| `Batch` | `[1, INT32_MAX]` | `1` |
| `BatchPlusOne` | `[1, INT32_MAX]` | `1` |
| `ChannelTiles` | `[1, INT32_MAX]` | `1` |
| `D` | `[1, INT32_MAX]` | `1` |
| `FractalD` | `[1, INT32_MAX]` | `1` |
| `Group` | `[1, INT32_MAX]` | `1` |
| `Heads` | `[1, INT32_MAX]` | `1` |
| `KvAxis1` | `[1, INT32_MAX]` | `1` |
| `KvAxis2` | `[1, INT32_MAX]` | `1` |
| `KvHeads` | `[1, INT32_MAX]` | `1` |
| `KvOuter` | `[1, INT32_MAX]` | `1` |
| `KvTokens` | `[1, INT32_MAX]` | `1` |
| `LseHeads` | `[1, INT32_MAX]` | `1` |
| `LseSeq` | `[1, INT32_MAX]` | `1` |
| `PackedD` | `[1, INT32_MAX]` | `1` |
| `Page` | `[1, INT32_MAX]` | `1` |
| `PageScale` | `[1, INT32_MAX]` | `1` |
| `PageSlots` | `[1, INT32_MAX]` | `1` |
| `PageTiles` | `[1, INT32_MAX]` | `1` |
| `QAxis1` | `[1, INT32_MAX]` | `1` |
| `QAxis2` | `[1, INT32_MAX]` | `1` |
| `QScaleAxis0` | `[1, INT32_MAX]` | `1` |
| `QScaleAxis1` | `[1, INT32_MAX]` | `1` |
| `QScaleAxis2` | `[1, INT32_MAX]` | `1` |
| `ScaleD` | `[1, INT32_MAX]` | `1` |
| `Schedule` | `[1, INT32_MAX]` | `1` |
| `SeqQ` | `[1, INT32_MAX]` | `1` |
| `Tokens` | `[1, INT32_MAX]` | `1` |
| `VScaleAxis1` | `[1, INT32_MAX]` | `1` |
| `VScaleAxis2` | `[1, INT32_MAX]` | `1` |
| `VScaleTokens` | `[1, INT32_MAX]` | `1` |

## 调用示例

默认的 Ascend950 C4A4 分页路径：先生成调度表，再把它传给主算子。两次调用的长度、布局和 mask 参数应保持一致。

```python
metadata = flashinfer.quant_flash_attn_metadata(
    num_heads_q, num_heads_kv, head_dim, cu_q, used_kv,
    max_seqlen_q=max_q, layout_kv="PA_BNBD",
)
output, lse = flashinfer.quant_flash_attn(
    q, k, v, q_descale, k_descale, v_descale,
    block_table=page_table, cu_seqlens_q=cu_q, seqused_kv=used_kv,
    metadata=metadata, max_seqlen_q=max_q, layout_kv="PA_BNBD",
    softmax_scale=head_dim**-0.5, return_softmax_lse=True, backend="ascendc",
)
```

非分页稠密 `BSND`（隐式 causal，无需 `block_table` 和 `attn_mask`）：

```python
metadata = flashinfer.quant_flash_attn_metadata(
    num_heads_q, num_heads_kv, head_dim,
    batch_size=B, max_seqlen_q=Sq, max_seqlen_kv=Skv, mask_mode=3,
    layout_q="BSND", layout_q_descale="BSND", layout_kv="BSND", layout_out="BSND",
)
output, lse = flashinfer.quant_flash_attn(
    q, k, v, q_descale, k_descale, v_descale,
    metadata=metadata, max_seqlen_q=Sq, max_seqlen_kv=Skv, mask_mode=3,
    layout_q="BSND", layout_q_descale="BSND", layout_kv="BSND", layout_out="BSND",
    softmax_scale=head_dim**-0.5, return_softmax_lse=True, backend="ascendc",
)
```

若 V 使用静态反量化系数，可复用上面的 `metadata`。主算子使用 `quant_mode=14`，metadata 接口也接受该值并生成同样的 C4A4 调度表。下面的 `codes` 是 CPU 上形状为 `[Hkv,D]` 的 `torch.uint8` 张量，保存量化 V 时使用的 E8M0 原始编码。使用 ACLGraph 时，在捕图前完成配对和上传。

```python
paired = torch.stack((codes, codes), dim=-1)  # [Hkv, D, 2]
v_descale_static = paired.to(q.device).view(torch.float8_e8m0fnu)
output, lse = flashinfer.quant_flash_attn(
    q, k, v, q_descale, k_descale, v_descale_static,
    block_table=page_table, cu_seqlens_q=cu_q, seqused_kv=used_kv,
    metadata=metadata, layout_kv="PA_BNBD", softmax_scale=head_dim**-0.5,
    quant_mode=14, return_softmax_lse=True, backend="ascendc",
)
```

## arch22 INT8 分页模式

Ascend910B 和 Ascend910C 使用现有的 `flashinfer.quant_flash_attn_metadata` 和 `flashinfer.quant_flash_attn`，两处均传入 `quant_mode=12`。metadata 接口生成连续 INT32 `[2, 4096]` V6 调度表，主算子使用该调度表读取已写入的 INT8 KV cache，并要求传入 `p_scale`。Q 和 BF16 输出为 TND，Q descale 为 NT，K/V 支持 `PA_NZ`、`PA_BNBD` 和 `PA_BBND`。张量须连续，物理格式为 ND。省略 `quant_mode` 时沿用 Ascend950 C4A4 的默认值 `5` 和对应的调度表格式。

原生主算子沿用 `aclnnFiQuantFlashAttnGetWorkspaceSize` 和 `aclnnFiQuantFlashAttn` 的参数顺序。INT8 模式下 `cu_seqlens_kv`、`sinks` 和 `attn_mask` 的参数位置传空指针。

| 参数 | 形状或语义 |
| --- | --- |
| `q_descale` | FP32 `[Hq, T]`，按 token/head |
| `k_descale` | FP32 `[pages, Hkv, page_size]`，按页内 token/head |
| `v_descale` | FP32 `[Hkv]`，按 head |
| `p_scale` | FP32 `[1]`，softmax 概率的 INT8 量化系数 |
| `block_table` | INT32 `[B, Pmax]`，索引 K/V 与 K descale 的同一物理页池 |
| `cu_seqlens_q` / `seqused_kv` | INT32 `[B+1]` Q 前缀和 / `[B]` 有效 KV 长度 |
| `return_softmax_lse` | 开启时返回 FP32 `[Hq, T]`，关闭时第二个输出为空 |

两个调用使用相同的长度、布局和 mask 参数。调用方保证有效页 ID、序列长度与页表容量匹配，并提供有限的反量化系数及转换为 FP16 后仍有限且为正的 `p_scale`。给定 `max_seqlen_q >= 32` 且页长不超过 512 时，满足资源约束的输入走 SplitFuse。此接口的 ACLGraph 能力尚未验证。

TorchNPU 某些版本会把四维或五维 cache 标记为 NCHW 或 NCDHW。可在创建 cache 时用 `torch_npu.npu_format_cast(tensor, 2)` 转为物理 ND，并复用转换后的 cache。

```python
options = dict(quant_mode=12, layout_kv="PA_NZ", mask_mode=3,
               max_seqlen_q=max_q, max_seqlen_kv=max_kv)
metadata = flashinfer.quant_flash_attn_metadata(
    num_heads_q, num_heads_kv, head_dim, cu_seqlens_q, seqused_kv, **options,
)
out, lse = flashinfer.quant_flash_attn(
    q, k, v, q_descale, k_descale, v_descale,
    block_table=block_table, p_scale=p_scale, cu_seqlens_q=cu_seqlens_q,
    seqused_kv=seqused_kv, metadata=metadata, softmax_scale=head_dim**-0.5,
    return_softmax_lse=True, **options,
)
```

## 调用选项

`backend`、`kernel_id` 和 `out` 的通用含义见 [公共入口约定](../README.md#公共入口约定)，可选的 kernel ID 见本页 [实现](#实现) 和 [metadata 页的实现](quant_flash_attn_metadata.md#实现)。

传入的每个输出缓冲须匹配 [输出说明](#输出说明) 的 dtype 和 shape，并与输入位于同一 NPU。输出缓冲使用连续 ND，且各输出与其他参数的存储区域不得重叠。

## 图捕获

两个算子的六个实现都声明 `capture_safe`，各自绑定 `GraphReplaySpec` 证据。其中主算子引用的 `tests/operators/test_quant_flash_attn_graph.py` 已不在本仓，metadata 引用的 `tests/operators/test_quant_flash_attn_metadata.py` 仍在；按声明的设备与软件环境核对，不要按本页外推。

先用一次普通调用完成 Torch 算子注册，再用 `torch.compile(fullgraph=True)` 将 metadata 和主 QFA 放在同一张 PyTorch 图中。Ascend950 上已验证 Inductor。

Ascend950 上可以在同一张 ACLGraph 中先调用 `quant_flash_attn_metadata`，再把返回的调度表传给 `quant_flash_attn`。metadata 支持直接使用返回值，也支持传入预分配的 `out`。每次 replay 前可在原 `seqused_kv` 张量上原位更新有效 KV 长度，长度须在已分配的页表和缓存容量内。回放时 AICPU 重新生成调度表，随后 QFA 消费本次结果。调度固定时，也可以在图外生成 metadata 并复用。

调用方负责维持图所引用张量的生命周期、地址、形状、数据类型和布局，并固定 batch 大小与捕获时的标量参数（含 `quant_schema` 和 `quant_mode`）。QFA 使用预分配的 `out`。 [ACLGraph 调用条件](../../npu_graph_extensions.md)

## 实现

| kernel ID | 编译方式 | 缺包时 JIT |
| --- | --- | --- |
| `ascendc/attention/quant_flash_attn/native/Ascend910B` | aot | 禁止 |
| `ascendc/attention/quant_flash_attn/native/Ascend910C` | aot | 禁止 |
| `ascendc/attention/quant_flash_attn/native/Ascend950` | aot | 禁止 |

设备源码在 `csrc/kernels/attention/quant_flash_attn`，算子类型 `FiQuantFlashAttn`，工作区上界 268435456 字节。

## 数值验证

样例与容差在 [`cases.py`](../../../flashinfer/operators/attention/quant_flash_attn/cases.py)，脚本是 [`test_quant_flash_attn.py`](../../../tests/operators/test_quant_flash_attn.py)。

| 输出 | atol | rtol |
| --- | --- | --- |
| `attn_out` | 0.0001 | 0.0078125 |
| `softmax_lse` | 2.5e-05 | 0.005 |

`cases.py` 另外定义了 `parameters_for`、`tolerances`。

验收口径见 [测试与支持声明](../../development/testing.md)，本机怎么跑见 [tests/README.md](../../../tests/README.md#怎么跑)。
