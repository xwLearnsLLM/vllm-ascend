"""Public contract for Ascend950 BF16-query, FP4-cache GQA."""

import math

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.operators.attention.quant_flash_attn.operator import E8M0, check_tensor

OP = "attention.mixed_quant_flash_attn"
FP4 = "float4_e2m1fn_x2"
INT_MAX = 2**31 - 1
PAGE_SIZES = (64, 128, 256, 512)
KV_LAYOUTS = ("PA_BNBD", "PA_BBND", "PA_NZ")
# Ascend950 reserves up to 108 core records (36 AIC + 72 AIV) per (batch, head) section,
# matching MAX_ASCEND950_CORES and ScheduleCapacity() in mixed_quant_flash_attn_tiling_data.h.
SCHEDULE_RECORD_WORDS = 16
SCHEDULE_RECORDS_PER_BATCH_HEAD = 108
SCHEDULE_ALIGNMENT_WORDS = 4096
INPUTS = (
    "q",
    "k",
    "v",
    "k_descale",
    "v_descale",
    "block_table",
    "cu_seqlens_q",
    "seqused_kv",
    "seqused_q",
    "attn_mask",
    "metadata",
)
ATTRIBUTES = ("softmax_scale", "mask_mode", "max_seqlen_q", "max_seqlen_kv", "layout_kv", "return_softmax_lse")


def schedule_capacity(batch, heads):
    words = SCHEDULE_RECORD_WORDS * (1 + SCHEDULE_RECORDS_PER_BATCH_HEAD * batch * heads)
    capacity = (words + SCHEDULE_ALIGNMENT_WORDS - 1) // SCHEDULE_ALIGNMENT_WORDS * SCHEDULE_ALIGNMENT_WORDS
    if capacity > INT_MAX:
        raise ValueError("metadata exceeds int32 capacity")
    return capacity


def check_configuration(heads, kv_heads, dim, arguments):
    if dim not in (128, 256):
        raise ValueError("head_dim must be 128 or 256")
    if not 1 <= kv_heads <= heads <= 256 or heads % kv_heads or heads // kv_heads > 64:
        raise ValueError("invalid GQA head counts")
    if arguments["layout_kv"] not in KV_LAYOUTS or arguments["mask_mode"] not in (0, 3):
        raise ValueError("layout_kv must be PA_BNBD, PA_BBND or PA_NZ and mask_mode must be 0 or 3")
    if any(n != -1 and not 0 < n <= INT_MAX for n in (arguments["max_seqlen_q"], arguments["max_seqlen_kv"])):
        raise ValueError("maximum lengths must be -1 or positive int32")


def check_lengths(cu_q, used_q, used_kv):
    if cu_q.ndim != 1 or not 2 <= cu_q.shape[0] <= 65536:
        raise ValueError("cu_seqlens_q must have shape [B+1] with B in [1,65535]")
    batch = cu_q.shape[0] - 1
    check_tensor(cu_q, "cu_seqlens_q", "int32", (batch + 1,))
    check_tensor(used_kv, "seqused_kv", "int32", (batch,))
    if used_q is not None:
        check_tensor(used_q, "seqused_q", "int32", (batch,))
    return batch


def check_storage(tensors, layouts, *, caches=(), kv_layout="PA_BNBD"):
    if layouts is None:
        return
    if any(fmt != "ND" for fmt in layouts.values()):
        raise ValueError("tensors must have physical ND format")
    for name, tensor in tensors.items():
        if tensor is None:
            continue
        if name in caches:
            shape, strides = tuple(tensor.shape), tuple(tensor.stride())
            inner = 1
            first_dense_axis = 1 if kv_layout == "PA_BBND" else 2
            for axis in reversed(range(first_dense_axis, len(shape))):
                if strides[axis] != inner:
                    raise ValueError(f"{name} requires contiguous inner axes for {kv_layout}")
                inner *= shape[axis]
            page_stride = strides[0]
            if kv_layout == "PA_BBND":
                if page_stride < inner:
                    raise ValueError(f"{name} requires disjoint page storage")
                continue
            pages, heads = shape[:2]
            head_stride = strides[1]
            # Either page-major or head-major strides can describe a disjoint view.
            page_major = head_stride >= inner and page_stride >= (heads - 1) * head_stride + inner
            head_major = page_stride >= inner and head_stride >= (pages - 1) * page_stride + inner
            if not (page_major or head_major):
                raise ValueError(f"{name} requires disjoint page and KV head storage")
        elif not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")


def infer(arguments, layouts):
    q, k, v, ks, vs = (arguments[name] for name in INPUTS[:5])
    kv_layout = arguments["layout_kv"]
    if kv_layout not in KV_LAYOUTS or q.ndim != 3 or k.ndim != (5 if kv_layout == "PA_NZ" else 4):
        raise ValueError("q must use TND and the KV cache must be rank 4 for PA_BNBD/PA_BBND or rank 5 for PA_NZ")
    tokens, heads, dim = q.shape
    if kv_layout == "PA_BBND":
        pages, page, kv_heads, _ = k.shape
        kv_shape = (pages, page, kv_heads, dim // 2)
        scale_shape = (pages, page, kv_heads, dim // 32)
    elif kv_layout == "PA_NZ":
        pages, kv_heads, _, page, _ = k.shape
        kv_shape = (pages, kv_heads, dim // 16, page, 8)
        scale_shape = (pages, kv_heads, dim // 32, page)
    else:
        pages, kv_heads, page, _ = k.shape
        kv_shape = (pages, kv_heads, page, dim // 2)
        scale_shape = (pages, kv_heads, page, dim // 32)
    if not 1 <= tokens <= INT_MAX or not 1 <= pages <= INT_MAX:
        raise ValueError("token and page counts must be positive int32 values")
    if page not in PAGE_SIZES:
        raise ValueError("page size must be 64, 128, 256 or 512")
    check_configuration(heads, kv_heads, dim, arguments)
    scale_dtype = str(ks.dtype).removeprefix("torch.")
    if scale_dtype not in ("bfloat16", E8M0) or ks.dtype != vs.dtype:
        raise ValueError("K and V scales require the same BF16 or E8M0 dtype")
    for tensor, name, dtype, shape in (
        (q, "q", "bfloat16", (tokens, heads, dim)),
        (k, "k", FP4, kv_shape),
        (v, "v", FP4, kv_shape),
        (ks, "k_descale", scale_dtype, scale_shape),
        (vs, "v_descale", scale_dtype, scale_shape),
    ):
        check_tensor(tensor, name, dtype, shape)
    batch = check_lengths(arguments["cu_seqlens_q"], arguments["seqused_q"], arguments["seqused_kv"])
    table = arguments["block_table"]
    if table.ndim != 2 or not 1 <= table.shape[1] <= INT_MAX // page:
        raise ValueError("block_table needs positive capacity within int32")
    check_tensor(table, "block_table", "int32", (batch, table.shape[1]))
    check_tensor(arguments["metadata"], "metadata", "int32", (1, schedule_capacity(batch, heads)))
    mask = arguments["attn_mask"]
    if arguments["mask_mode"] == 3 and mask is not None:
        check_tensor(mask, "attn_mask", "int8", (2048, 2048))
    elif arguments["mask_mode"] == 3 or mask is not None:
        raise ValueError("pass the causal mask template exactly when mask_mode=3")
    scale = arguments["softmax_scale"]
    if not math.isfinite(scale) or not 2**-149 <= scale <= 3.4028234663852886e38:
        raise ValueError("softmax_scale must be finite, positive and representable in FP32")
    tensors = {name: arguments[name] for name in INPUTS}
    check_storage(tensors, layouts, caches=("k", "v", "k_descale", "v_descale"), kv_layout=kv_layout)
    attrs = {name: arguments[name] for name in ATTRIBUTES}
    return Invocation(
        tuple(tensors.values()),
        (
            OutputSpec((tokens, heads, dim), "bfloat16", q.device),
            OutputSpec((heads, tokens) if attrs["return_softmax_lse"] else (0,), "float32", q.device),
        ),
        attrs,
        inference=None,
    )


OPERATOR = OperatorDefinition(
    name="mixed_quant_flash_attn",
    domain="attention",
    op=OP,
    infer=infer,
    schema=(
        "(Tensor q, Tensor k, Tensor v, Tensor k_descale, Tensor v_descale, "
        "*, Tensor block_table, Tensor cu_seqlens_q, Tensor seqused_kv, Tensor metadata, "
        "Tensor? seqused_q=None, float softmax_scale=1., int mask_mode=0, Tensor? attn_mask=None, "
        "int max_seqlen_q=-1, int max_seqlen_kv=-1, str layout_kv='PA_BNBD', "
        "bool return_softmax_lse=False) -> (Tensor, Tensor)"
    ),
    output_names=("attn_out", "softmax_lse"),
    description="Paged GQA with BF16 Q and FP4 E2M1 KV, with BF16 or E8M0 per-token D-group scales.",
)
