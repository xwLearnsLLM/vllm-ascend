"""Public contract for paged and dense C4A4 and INT8 quantized attention."""

import math

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec

from ._int8 import infer as infer_int8

OP = "attention.quant_flash_attn"
FP4 = "float4_e2m1fn_x2"
E8M0 = "float8_e8m0fnu"
MXFP4_PAGED_QUANT_MODE = 5
MXFP4_STATIC_QUANT_MODE = 14
MXFP4_QUANT_MODES = (MXFP4_PAGED_QUANT_MODE, MXFP4_STATIC_QUANT_MODE)
Q_LAYOUTS = ("TND", "BSND", "BNSD")
PA_KV_LAYOUTS = ("PA_BBND", "PA_BNBD", "PA_NZ")
INPUTS = (
    "q",
    "k",
    "v",
    "q_descale",
    "k_descale",
    "v_descale",
    "block_table",
    "p_scale",
    "cu_seqlens_q",
    "cu_seqlens_kv",
    "seqused_q",
    "seqused_kv",
    "sinks",
    "attn_mask",
    "metadata",
)
ATTRIBUTES = (
    "quant_compute_mode",
    "softmax_scale",
    "mask_mode",
    "win_left",
    "win_right",
    "max_seqlen_q",
    "max_seqlen_kv",
    "layout_q",
    "layout_q_descale",
    "layout_kv",
    "layout_out",
    "return_softmax_lse",
    "quant_schema",
)


def default_q_descale_layout(layout_q, layout_q_descale):
    if layout_q_descale is not None:
        return layout_q_descale
    return layout_q


def check_layouts(layout_q, layout_q_descale, layout_kv, layout_out, mask_mode):
    if layout_q not in Q_LAYOUTS or layout_out != layout_q:
        raise ValueError("C4A4 requires matching TND, BSND or BNSD query and output layouts")
    valid_q_descale = (
        (layout_q == "TND" and layout_q_descale in ("TND", "N2TGD"))
        or (layout_q == "BSND" and layout_q_descale in ("BSND", "BN2SGD"))
        or (layout_q == "BNSD" and layout_q_descale == "BNSD")
    )
    if not valid_q_descale:
        raise ValueError(f"unsupported layout_q_descale={layout_q_descale!r} for layout_q={layout_q!r}")
    if layout_kv not in PA_KV_LAYOUTS and layout_kv != layout_q:
        raise ValueError("C4A4 requires PA_BBND/PA_BNBD/PA_NZ or dense KV matching layout_q")
    if mask_mode not in (0, 3):
        raise ValueError("mask_mode must be 0 or 3 for C4A4")


def paged_kv_shapes(layout, pages, page, heads, dim, static_v_scale):
    if layout == "PA_BBND":
        kv_shape = (pages, page, heads, dim // 2)
        ks_shape = (pages, page, heads, dim // 64, 2)
        paged_vs_shape = (pages, page // 64, heads, dim, 2)
    elif layout == "PA_BNBD":
        kv_shape = (pages, heads, page, dim // 2)
        ks_shape = (pages, heads, page, dim // 64, 2)
        paged_vs_shape = (pages, heads, page // 64, dim, 2)
    else:
        kv_shape = (pages, heads, dim // 64, page, 32)
        ks_shape = (pages, heads, page // 16, dim // 64, 16, 2)
        paged_vs_shape = (pages, heads, dim // 16, page // 64, 16, 2)
    vs_shape = (heads, dim, 2) if static_v_scale else paged_vs_shape
    return kv_shape, ks_shape, vs_shape


def check_tensor(tensor, name, expected_dtype, expected_shape):
    if (
        tensor is None
        or tuple(tensor.shape) != expected_shape
        or str(tensor.dtype).removeprefix("torch.") != expected_dtype
    ):
        raise ValueError(f"{name} must have dtype {expected_dtype} and shape {expected_shape}")


def infer(arguments, layouts):
    quant_mode = arguments["quant_mode"]
    if quant_mode == 12:
        return infer_int8(arguments, layouts)
    if arguments["p_scale"] is not None:
        raise ValueError("p_scale is supported only with quant_mode=12")

    q, k, v, qs, ks, vs = (arguments[name] for name in INPUTS[:6])
    table, cu_q, cu_kv, used_q, used_kv, mask, metadata = (
        arguments[name]
        for name in ("block_table", "cu_seqlens_q", "cu_seqlens_kv", "seqused_q", "seqused_kv", "attn_mask", "metadata")
    )
    layout_q = arguments["layout_q"]
    layout_kv = arguments["layout_kv"]
    qscale_layout = default_q_descale_layout(layout_q, arguments["layout_q_descale"])
    mask_mode = arguments["mask_mode"]
    check_layouts(layout_q, qscale_layout, layout_kv, arguments["layout_out"], mask_mode)
    if (
        quant_mode not in MXFP4_QUANT_MODES
        or arguments["quant_schema"] not in (0, 1, 2)
        or arguments["win_left"] != -1
        or arguments["win_right"] != -1
    ):
        raise ValueError("C4A4 requires quant_mode=5 or 14, quant_schema=0..2 and unrestricted windows")
    scale = arguments["softmax_scale"]
    if not math.isfinite(scale) or not 0 < scale <= 3.4028234663852886e38:
        raise ValueError("softmax_scale must be positive, finite and representable as float32")
    if any(n != -1 and not 0 < n <= 2**31 - 1 for n in (arguments["max_seqlen_q"], arguments["max_seqlen_kv"])):
        raise ValueError("maximum lengths must be positive or -1")

    if layout_q == "TND":
        if q.ndim != 3:
            raise ValueError("TND query must be 3D")
        tokens, q_heads, packed_dim = q.shape
        batch_from_q, seq_q = None, None
        q_shape = (tokens, q_heads, packed_dim)
        out_shape = (tokens, q_heads, 2 * packed_dim)
    elif layout_q == "BSND":
        if q.ndim != 4:
            raise ValueError("BSND query must be 4D")
        batch_from_q, seq_q, q_heads, packed_dim = q.shape
        tokens = batch_from_q * seq_q
        q_shape = (batch_from_q, seq_q, q_heads, packed_dim)
        out_shape = (batch_from_q, seq_q, q_heads, 2 * packed_dim)
    else:
        if q.ndim != 4:
            raise ValueError("BNSD query must be 4D")
        batch_from_q, q_heads, seq_q, packed_dim = q.shape
        tokens = batch_from_q * seq_q
        q_shape = (batch_from_q, q_heads, seq_q, packed_dim)
        out_shape = (batch_from_q, q_heads, seq_q, 2 * packed_dim)

    dim = 2 * packed_dim
    if (
        dim not in (128, 256)
        or min(tokens, q_heads) <= 0
        or (batch_from_q is not None and min(batch_from_q, seq_q) <= 0)
    ):
        raise ValueError("invalid Q shape or head dimension (C4A4 supports D=128/256)")

    static_v_scale = quant_mode == MXFP4_STATIC_QUANT_MODE
    is_paged = layout_kv in PA_KV_LAYOUTS
    if is_paged:
        if k.ndim != (5 if layout_kv == "PA_NZ" else 4):
            raise ValueError("invalid paged KV rank")
        pages = k.shape[0]
        if layout_kv == "PA_BBND":
            page, kv_heads = k.shape[1:3]
        else:
            kv_heads, page = k.shape[1], k.shape[-2]
        if page not in (64, 128, 256, 512, 1024) or min(pages, kv_heads) <= 0:
            raise ValueError("invalid paged KV page size or head count")
        kv_shape, ks_shape, vs_shape = paged_kv_shapes(layout_kv, pages, page, kv_heads, dim, static_v_scale)
    elif layout_kv == "TND":
        if k.ndim != 3:
            raise ValueError("dense TND KV must be 3D")
        kv_tokens, kv_heads = k.shape[0], k.shape[1]
        if min(kv_tokens, kv_heads) <= 0:
            raise ValueError("invalid dense TND KV shape")
        kv_shape = (kv_tokens, kv_heads, packed_dim)
        ks_shape = (kv_tokens, kv_heads, dim // 64, 2)
        if static_v_scale:
            vs_shape = (kv_heads, dim, 2)
        else:
            if vs is None or vs.ndim != 4 or vs.shape[0] <= 0:
                raise ValueError("dense TND v_descale must be 4D [T_vscale, N_kv, D, 2]")
            vs_shape = (vs.shape[0], kv_heads, dim, 2)
        page = None
    elif layout_kv == "BSND":
        if k.ndim != 4:
            raise ValueError("dense BSND KV must be 4D")
        seq_kv, kv_heads = k.shape[1], k.shape[2]
        if k.shape[0] != batch_from_q or min(seq_kv, kv_heads) <= 0:
            raise ValueError("invalid dense BSND KV shape")
        kv_shape = (batch_from_q, seq_kv, kv_heads, packed_dim)
        ks_shape = (batch_from_q, seq_kv, kv_heads, dim // 64, 2)
        vs_shape = (kv_heads, dim, 2) if static_v_scale else (batch_from_q, (seq_kv + 63) // 64, kv_heads, dim, 2)
        page = None
    else:
        if k.ndim != 4:
            raise ValueError("dense BNSD KV must be 4D")
        kv_heads, seq_kv = k.shape[1], k.shape[2]
        if k.shape[0] != batch_from_q or min(seq_kv, kv_heads) <= 0:
            raise ValueError("invalid dense BNSD KV shape")
        kv_shape = (batch_from_q, kv_heads, seq_kv, packed_dim)
        ks_shape = (batch_from_q, kv_heads, seq_kv, dim // 64, 2)
        vs_shape = (kv_heads, dim, 2) if static_v_scale else (batch_from_q, kv_heads, (seq_kv + 63) // 64, dim, 2)
        page = None

    if q_heads % kv_heads:
        raise ValueError("q_heads must be divisible by kv_heads")
    groups = q_heads // kv_heads
    if q_heads > 256 or kv_heads > 256 or groups > 64:
        raise ValueError("C4A4 supports at most 256 Q and KV heads and 64 Q heads per KV head")

    if qscale_layout == "TND":
        qs_shape = (tokens, q_heads, dim // 64, 2)
    elif qscale_layout == "N2TGD":
        qs_shape = (kv_heads, tokens, groups, dim // 64, 2)
    elif qscale_layout == "BSND":
        qs_shape = (batch_from_q, seq_q, q_heads, dim // 64, 2)
    elif qscale_layout == "BN2SGD":
        qs_shape = (batch_from_q, kv_heads, seq_q, groups, dim // 64, 2)
    else:
        qs_shape = (batch_from_q, q_heads, seq_q, dim // 64, 2)
    for tensor, name, dtype, shape in (
        (q, "q", FP4, q_shape),
        (k, "k", FP4, kv_shape),
        (v, "v", FP4, kv_shape),
        (qs, "q_descale", E8M0, qs_shape),
        (ks, "k_descale", E8M0, ks_shape),
        (vs, "v_descale", E8M0, vs_shape),
    ):
        check_tensor(tensor, name, dtype, shape)

    if layout_q == "TND":
        if cu_q is None or cu_q.ndim != 1 or cu_q.shape[0] < 2:
            raise ValueError("TND query requires cu_seqlens_q of shape [B+1]")
        batch = cu_q.shape[0] - 1
        check_tensor(cu_q, "cu_seqlens_q", "int32", (batch + 1,))
    else:
        if cu_q is not None:
            raise ValueError("BSND/BNSD query does not accept cu_seqlens_q")
        batch = batch_from_q

    if batch <= 0 or batch >= 65536:
        raise ValueError("C4A4 batch size must be in [1, 65535]")

    if used_q is not None:
        check_tensor(used_q, "seqused_q", "int32", (batch,))

    if is_paged:
        if (
            table is None
            or table.ndim != 2
            or table.shape[0] != batch
            or table.shape[1] <= 0
            or page * table.shape[1] > 2**31 - 1
        ):
            raise ValueError("paged KV requires block_table of positive shape [B, Pmax]")
        check_tensor(table, "block_table", "int32", tuple(table.shape))
        if cu_kv is not None:
            raise ValueError("paged KV does not accept cu_seqlens_kv")
        check_tensor(used_kv, "seqused_kv", "int32", (batch,))
    else:
        if table is not None:
            raise ValueError("non-paged KV does not accept block_table")
        if layout_kv == "TND":
            check_tensor(cu_kv, "cu_seqlens_kv", "int32", (batch + 1,))
        elif cu_kv is not None:
            raise ValueError("dense BSND/BNSD KV does not accept cu_seqlens_kv")
        if used_kv is not None:
            check_tensor(used_kv, "seqused_kv", "int32", (batch,))

    if metadata is None or metadata.ndim != 2 or metadata.shape[0] != 1 or metadata.shape[1] < 16:
        raise ValueError("metadata requires int32 [1, C] with a complete header")
    check_tensor(metadata, "metadata", "int32", tuple(metadata.shape))
    if mask_mode == 3:
        if mask is not None:
            check_tensor(mask, "attn_mask", "int8", (2048, 2048))
    elif mask is not None:
        raise ValueError("provide a causal mask template only with mask_mode=3")

    tensors = tuple(arguments.get(name) for name in INPUTS)
    strided_allowed = {"k", "v", "k_descale", "v_descale"} if is_paged else set()
    if layouts is not None and (
        any(kind != "ND" for kind in layouts.values())
        or any(
            not tensor.is_contiguous()
            for name, tensor in zip(INPUTS, tensors)
            if tensor is not None and name not in strided_allowed
        )
    ):
        raise ValueError("C4A4 requires physical ND and contiguous inputs except at paged KV page/head axes")
    attrs = {name: arguments[name] for name in ATTRIBUTES[1:]}
    attrs["quant_compute_mode"] = quant_mode
    attrs["layout_q_descale"] = qscale_layout
    if attrs["return_softmax_lse"]:
        lse_shape = (q_heads, tokens) if layout_q == "TND" else (batch, q_heads, seq_q)
    else:
        lse_shape = (0,)
    return Invocation(
        tensors,
        (
            OutputSpec(out_shape, "bfloat16", q.device),
            OutputSpec(lse_shape, "float32", q.device),
        ),
        attrs,
        inference=None,
    )


OPERATOR = OperatorDefinition(
    name="quant_flash_attn",
    domain="attention",
    op=OP,
    infer=infer,
    schema=(
        "(Tensor q, Tensor k, Tensor v, Tensor q_descale, Tensor k_descale, Tensor v_descale, "
        "*, Tensor metadata, Tensor? block_table=None, Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_kv=None, "
        "Tensor? seqused_q=None, Tensor? seqused_kv=None, int quant_mode=5, Tensor? attn_mask=None, "
        "float softmax_scale=1., int mask_mode=0, int win_left=-1, int win_right=-1, "
        "int max_seqlen_q=-1, int max_seqlen_kv=-1, str layout_q='TND', str? layout_q_descale=None, "
        "str layout_kv='PA_BBND', str layout_out='TND', bool return_softmax_lse=False, int quant_schema=2, "
        "Tensor? p_scale=None) -> (Tensor, Tensor)"
    ),
    output_names=("attn_out", "softmax_lse"),
    description="Paged or dense quantized attention with C4A4 (quant_mode=5 or 14) or INT8 (quant_mode=12) metadata.",
)
