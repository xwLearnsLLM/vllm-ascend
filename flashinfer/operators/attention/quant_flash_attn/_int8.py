"""Direct INT8 paged QuantFlashAttn on arch22."""

import math

from flashinfer.operators import Invocation, OutputSpec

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
SHARED_ATTRIBUTES = (
    "softmax_scale",
    "mask_mode",
    "win_left",
    "win_right",
    "max_seqlen_q",
    "max_seqlen_kv",
    "layout_q",
    "layout_kv",
    "layout_out",
    "return_softmax_lse",
    "quant_schema",
)
LAYOUTS = ("PA_NZ", "PA_BNBD", "PA_BBND")
MAX_LENGTH = 2**31 - 1
METADATA_SHAPE = (2, 4096)
MAX_BATCH = 256
STRIDED_INPUTS = frozenset(("k", "v", "k_descale", "v_descale"))


def check_options(args):
    if args["layout_q"] != "TND" or args["layout_out"] != "TND" or args["layout_q_descale"] not in (None, "NT"):
        raise ValueError("INT8 QFA requires TND Q/output and NT Q descale")
    if args["layout_kv"] not in LAYOUTS or args["mask_mode"] not in (0, 3):
        raise ValueError("INT8 QFA requires PA_NZ, PA_BNBD or PA_BBND and mask_mode 0 or 3")
    for name in ("max_seqlen_q", "max_seqlen_kv"):
        value = args[name]
        if value != -1 and not 0 < value <= MAX_LENGTH:
            raise ValueError(f"{name} must be positive or -1")


def check_tensor(tensor, name, dtype, shape):
    if tuple(tensor.shape) != shape or str(tensor.dtype).removeprefix("torch.") != dtype:
        raise ValueError(f"{name} requires {dtype} and shape {shape}")


def check_storage(layouts, tensors, *, allowed_strided=()):
    if layouts is not None and any(kind != "ND" for kind in layouts.values()):
        raise ValueError("INT8 QFA requires physical ND storage")
    for name, tensor in zip(INPUTS, tensors):
        if tensor is not None and not tensor.is_contiguous() and name not in allowed_strided:
            raise ValueError(f"INT8 QFA requires contiguous storage for {name}")


def infer(args, layouts):
    check_options(args)
    if args["p_scale"] is None:
        raise ValueError("quant_mode=12 requires p_scale")
    if args["attn_mask"] is not None or args["win_left"] != -1 or args["win_right"] != -1:
        raise ValueError("INT8 QFA uses mask_mode and requires unrestricted windows")
    if args["quant_schema"] != 2:
        raise ValueError("quant_schema is configurable only for MXFP4")
    scale = args["softmax_scale"]
    if not math.isfinite(scale) or not 0 < scale <= 3.4028234663852886e38:
        raise ValueError("softmax_scale must be positive and finite as float32")

    q, k = args["q"], args["k"]
    layout = args["layout_kv"]
    if q.ndim != 3 or k.ndim != (5 if layout == "PA_NZ" else 4):
        raise ValueError("expected a TND query and a paged KV tensor")
    tokens, q_heads, dim = q.shape
    pages = k.shape[0]
    page, kv_heads = k.shape[1:3] if layout == "PA_BBND" else (k.shape[-2], k.shape[1])
    if not 0 < dim <= 256 or min(tokens, q_heads, kv_heads, pages) <= 0 or q_heads % kv_heads:
        raise ValueError("invalid head dimension, page count or GQA group")
    if not 16 <= page <= 1024 or page % 16 or (page > 512 and dim not in (64, 128) and page % 128):
        raise ValueError("unsupported KV page size")
    if layout == "PA_NZ":
        kv_shape = (pages, kv_heads, (dim + 31) // 32, page, 32)
    elif layout == "PA_BNBD":
        kv_shape = (pages, kv_heads, page, dim)
    else:
        kv_shape = (pages, page, kv_heads, dim)

    table = args["block_table"]
    if table is None or args["cu_seqlens_q"] is None or args["seqused_kv"] is None:
        raise ValueError("INT8 QFA requires block_table, cu_seqlens_q and seqused_kv")
    if table.ndim != 2 or not 0 < table.shape[0] <= MAX_BATCH or not 0 < table.shape[1] <= MAX_LENGTH // page:
        raise ValueError("block_table requires positive [B, Pmax] with B <= 256")
    batch, page_slots = table.shape
    if args["max_seqlen_q"] > tokens or args["max_seqlen_kv"] > page * page_slots:
        raise ValueError("maximum sequence lengths exceed the query or block-table capacity")
    for name, dtype, shape in (
        ("q", "int8", (tokens, q_heads, dim)),
        ("k", "int8", kv_shape),
        ("v", "int8", kv_shape),
        ("q_descale", "float32", (q_heads, tokens)),
        ("k_descale", "float32", (pages, kv_heads, page)),
        ("v_descale", "float32", (kv_heads,)),
        ("p_scale", "float32", (1,)),
        ("block_table", "int32", (batch, page_slots)),
        ("cu_seqlens_q", "int32", (batch + 1,)),
        ("seqused_kv", "int32", (batch,)),
        ("metadata", "int32", METADATA_SHAPE),
    ):
        check_tensor(args[name], name, dtype, shape)
    if args["seqused_q"] is not None:
        check_tensor(args["seqused_q"], "seqused_q", "int32", (batch,))
    # Preserve the three unused input slots in the common ACLNN signature.
    tensors = tuple(args.get(name) for name in INPUTS)
    check_storage(layouts, tensors, allowed_strided=STRIDED_INPUTS)
    attributes = {name: args[name] for name in SHARED_ATTRIBUTES}
    attributes.update(quant_compute_mode=args["quant_mode"], layout_q_descale="NT")
    return Invocation(
        tensors,
        (
            OutputSpec((tokens, q_heads, dim), "bfloat16", q.device),
            OutputSpec((q_heads, tokens) if args["return_softmax_lse"] else (0,), "float32", q.device),
        ),
        attributes,
        inference=None,
    )
