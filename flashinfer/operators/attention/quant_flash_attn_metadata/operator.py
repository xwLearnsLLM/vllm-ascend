"""Public contract for C4A4 and INT8 attention schedule generation."""

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.operators.attention.quant_flash_attn.operator import (
    MXFP4_PAGED_QUANT_MODE,
    MXFP4_QUANT_MODES,
    PA_KV_LAYOUTS,
    check_layouts,
    check_tensor,
    default_q_descale_layout,
)
from ._int8 import infer as infer_int8

# Ascend 950DT has up to 36 Cube and 72 Vector cores. The AICPU uses the
# effective core counts when writing records into this device-independent capacity.
MAX_ASCEND950_CORES = 108
METADATA_STRIDE = 16
METADATA_ALIGNMENT = 4096


def infer(arguments, layouts):
    if arguments["quant_mode"] == 12:
        return infer_int8(arguments, layouts)

    cu_seqlens_q = arguments["cu_seqlens_q"]
    cu_seqlens_kv = arguments["cu_seqlens_kv"]
    seqused_q = arguments["seqused_q"]
    seqused_kv = arguments["seqused_kv"]
    num_heads_q = arguments["num_heads_q"]
    num_heads_kv = arguments["num_heads_kv"]
    head_dim = arguments["head_dim"]
    quant_mode = arguments["quant_mode"]
    max_seqlen_q = arguments["max_seqlen_q"]
    max_seqlen_kv = arguments["max_seqlen_kv"]
    mask_mode = arguments["mask_mode"]
    layout_q = arguments["layout_q"]
    layout_q_descale = default_q_descale_layout(layout_q, arguments["layout_q_descale"])
    layout_kv = arguments["layout_kv"]
    layout_out = arguments["layout_out"]
    batch_size_arg = arguments["batch_size"]

    check_layouts(layout_q, layout_q_descale, layout_kv, layout_out, mask_mode)
    if (
        quant_mode not in MXFP4_QUANT_MODES
        or head_dim not in (128, 256)
        or arguments["head_dim_v"] not in (None, head_dim)
        or not 0 < num_heads_kv <= num_heads_q <= 2**31 - 1
        or num_heads_q % num_heads_kv
    ):
        raise ValueError("metadata requires mode 5 or 14, matching D/Dv and valid GQA heads")
    if any(length != -1 and not 0 < length <= 2**31 - 1 for length in (max_seqlen_q, max_seqlen_kv)):
        raise ValueError("maximum lengths must be positive or -1")
    if batch_size_arg != -1 and not 0 < batch_size_arg <= 65535:
        raise ValueError("batch_size must be -1 or in [1, 65535]")

    if layout_q == "TND":
        if cu_seqlens_q is None or cu_seqlens_q.ndim != 1 or cu_seqlens_q.shape[0] < 2:
            raise ValueError("TND metadata requires cu_seqlens_q of shape [B+1]")
        batch_size = cu_seqlens_q.shape[0] - 1
    else:
        if cu_seqlens_q is not None:
            raise ValueError("BSND/BNSD metadata does not accept cu_seqlens_q")
        if max_seqlen_q < 0 and seqused_q is None:
            raise ValueError("BSND/BNSD metadata requires max_seqlen_q or seqused_q")
        if seqused_q is not None and seqused_q.ndim == 1:
            batch_size = seqused_q.shape[0]
        elif seqused_kv is not None and seqused_kv.ndim == 1:
            batch_size = seqused_kv.shape[0]
        elif batch_size_arg > 0:
            batch_size = batch_size_arg
        else:
            raise ValueError("BSND/BNSD metadata requires batch_size or a 1D seqused tensor")

    if batch_size_arg != -1 and batch_size_arg != batch_size:
        raise ValueError("batch_size disagrees with sequence length tensor shape")
    if not 0 < batch_size <= 65535:
        raise ValueError("metadata batch size must be in [1, 65535]")

    if cu_seqlens_q is not None:
        check_tensor(cu_seqlens_q, "cu_seqlens_q", "int32", (batch_size + 1,))
    if seqused_q is not None:
        check_tensor(seqused_q, "seqused_q", "int32", (batch_size,))

    if layout_kv == "TND":
        if cu_seqlens_kv is None:
            raise ValueError("dense TND KV metadata requires cu_seqlens_kv")
        check_tensor(cu_seqlens_kv, "cu_seqlens_kv", "int32", (batch_size + 1,))
        if seqused_kv is not None:
            check_tensor(seqused_kv, "seqused_kv", "int32", (batch_size,))
    elif layout_kv in PA_KV_LAYOUTS:
        if cu_seqlens_kv is not None:
            raise ValueError("paged KV metadata does not accept cu_seqlens_kv")
        check_tensor(seqused_kv, "seqused_kv", "int32", (batch_size,))
    else:
        if cu_seqlens_kv is not None:
            raise ValueError("dense BSND/BNSD KV metadata does not accept cu_seqlens_kv")
        if max_seqlen_kv < 0 and seqused_kv is None:
            raise ValueError("dense BSND/BNSD KV metadata requires max_seqlen_kv or seqused_kv")
        if seqused_kv is not None:
            check_tensor(seqused_kv, "seqused_kv", "int32", (batch_size,))

    present_tensors = tuple(t for t in (cu_seqlens_q, cu_seqlens_kv, seqused_q, seqused_kv) if t is not None)
    if layouts is not None and (
        any(layout != "ND" for layout in layouts.values())
        or any(not tensor.is_contiguous() for tensor in present_tensors)
    ):
        raise ValueError("metadata lengths must be contiguous ND on one device")

    if present_tensors:
        device = present_tensors[0].device
    else:
        import torch

        device = (
            torch.device("npu", torch.npu.current_device())
            if hasattr(torch, "npu") and torch.npu.is_available()
            else torch.device("cpu")
        )

    records = 1 + MAX_ASCEND950_CORES * batch_size * num_heads_q
    elements = METADATA_STRIDE * records
    row_size = (elements + METADATA_ALIGNMENT - 1) // METADATA_ALIGNMENT * METADATA_ALIGNMENT
    if row_size > 2**31 - 1:
        raise ValueError("metadata schedule exceeds int32 capacity")

    return Invocation(
        inputs=(cu_seqlens_q, cu_seqlens_kv, seqused_q, seqused_kv),
        outputs=(OutputSpec((1, row_size), "int32", device),),
        attributes=dict(
            batch_size=batch_size,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_kv=max_seqlen_kv,
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            head_dim_v=head_dim,
            # Both MXFP4 modes use the same native FA/FD schedule.
            quant_mode=MXFP4_PAGED_QUANT_MODE,
            mask_mode=mask_mode,
            layout_q=layout_q,
            layout_q_descale=layout_q_descale,
            layout_kv=layout_kv,
            layout_out=layout_out,
        ),
        inference=None,
    )


OPERATOR = OperatorDefinition(
    name="quant_flash_attn_metadata",
    domain="attention",
    op="attention.quant_flash_attn_metadata",
    schema=(
        "(int num_heads_q, int num_heads_kv, int head_dim, "
        "Tensor? cu_seqlens_q=None, Tensor? seqused_kv=None, Tensor? seqused_q=None, "
        "int max_seqlen_q=-1, int max_seqlen_kv=-1, int? head_dim_v=None, int mask_mode=0, "
        "str layout_q='TND', str? layout_q_descale=None, str layout_kv='PA_BBND', str layout_out='TND', "
        "int quant_mode=5, Tensor? cu_seqlens_kv=None, int batch_size=-1) -> Tensor"
    ),
    output_names=("metadata",),
    infer=infer,
    description="Generate a C4A4 FA/FD schedule (quant_mode=5 or 14) or INT8 V6 schedule (quant_mode=12).",
)
