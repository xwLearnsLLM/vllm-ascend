"""Generate the V6 schedule for arch22 paged INT8 QFA."""

from flashinfer.operators import Invocation, OutputSpec
from flashinfer.operators.attention.quant_flash_attn._int8 import (
    MAX_BATCH,
    MAX_LENGTH,
    METADATA_SHAPE,
    check_options,
    check_storage,
    check_tensor,
)


def infer(args, layouts):
    check_options(args)
    heads, kv_heads, dim = (args[name] for name in ("num_heads_q", "num_heads_kv", "head_dim"))
    if (
        not 0 < kv_heads <= heads <= MAX_LENGTH
        or heads % kv_heads
        or not 0 < dim <= 256
        or args["head_dim_v"] not in (None, dim)
    ):
        raise ValueError("INT8 QFA metadata requires matching D/Dv and valid GQA heads")
    cu_q, used_q, used_kv = (args[name] for name in ("cu_seqlens_q", "seqused_q", "seqused_kv"))
    if cu_q is None or used_kv is None:
        raise ValueError("INT8 QFA metadata requires cu_seqlens_q and seqused_kv")
    if cu_q.ndim != 1 or not 2 <= cu_q.shape[0] <= MAX_BATCH + 1:
        raise ValueError("cu_seqlens_q requires shape [B+1] with B in [1, 256]")
    batch = cu_q.shape[0] - 1
    check_tensor(cu_q, "cu_seqlens_q", "int32", (batch + 1,))
    check_tensor(used_kv, "seqused_kv", "int32", (batch,))
    if used_q is not None:
        check_tensor(used_q, "seqused_q", "int32", (batch,))
    tensors = (cu_q, used_q, used_kv)
    check_storage(layouts, tensors)
    return Invocation(
        (cu_q, None, used_q, used_kv),
        (OutputSpec(METADATA_SHAPE, "int32", cu_q.device),),
        {
            "batch_size": batch,
            "max_seqlen_q": args["max_seqlen_q"],
            "max_seqlen_kv": args["max_seqlen_kv"],
            "num_heads_q": heads,
            "num_heads_kv": kv_heads,
            "head_dim": dim,
            "head_dim_v": dim,
            "quant_mode": args["quant_mode"],
            "mask_mode": args["mask_mode"],
            "win_left": -1,
            "win_right": -1,
            "layout_q": args["layout_q"],
            "layout_q_descale": "NT",
            "layout_kv": args["layout_kv"],
            "layout_out": args["layout_out"],
            "is_grad_enabled": False,
        },
        inference=None,
    )
