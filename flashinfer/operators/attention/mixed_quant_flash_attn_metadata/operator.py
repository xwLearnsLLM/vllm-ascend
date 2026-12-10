"""Public declaration of the mixed quantized flash attention schedule generator."""

from enum import IntEnum

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.operators.attention.mixed_quant_flash_attn.operator import (
    check_configuration,
    check_lengths,
    check_storage,
    schedule_capacity,
)

OP = "attention.mixed_quant_flash_attn_metadata"
INPUTS = ("cu_seqlens_q", "seqused_kv", "seqused_q")
ATTRIBUTES = (
    "num_heads_q",
    "num_heads_kv",
    "head_dim",
    "max_seqlen_q",
    "max_seqlen_kv",
    "mask_mode",
    "layout_kv",
    "bn_split_mode",
)


class KernelSplitMode(IntEnum):
    BN2_S1G_S2 = 0
    BN1_S1_S2 = 1


def infer(arguments, layouts):
    heads, kv_heads, dim = (arguments[name] for name in ATTRIBUTES[:3])
    check_configuration(heads, kv_heads, dim, arguments)
    if arguments["layout_q"] != "TND" or arguments["layout_out"] != "TND":
        raise ValueError("metadata requires layout_q='TND' and layout_out='TND'")
    if arguments["bn_split_mode"] not in (KernelSplitMode.BN2_S1G_S2, KernelSplitMode.BN1_S1_S2):
        raise ValueError("bn_split_mode must be 0 (BN2_S1G_S2) or 1 (BN1_S1_S2)")
    tensors = {name: arguments[name] for name in INPUTS}
    cu_q, used_kv, used_q = tensors.values()
    batch = check_lengths(cu_q, used_q, used_kv)
    check_storage(tensors, layouts)
    attrs = {name: arguments[name] for name in ATTRIBUTES}
    attrs["batch_size"] = batch
    return Invocation(
        tuple(tensors.values()),
        (OutputSpec((1, schedule_capacity(batch, heads)), "int32", cu_q.device),),
        attrs,
        inference=None,
    )


OPERATOR = OperatorDefinition(
    name="mixed_quant_flash_attn_metadata",
    domain="attention",
    op=OP,
    infer=infer,
    schema=(
        "(int num_heads_q, int num_heads_kv, int head_dim, Tensor cu_seqlens_q, Tensor seqused_kv, "
        "*, Tensor? seqused_q=None, int max_seqlen_q=-1, int max_seqlen_kv=-1, "
        "int mask_mode=0, str layout_q='TND', str layout_kv='PA_BNBD', str layout_out='TND', "
        "int bn_split_mode=0) -> Tensor"
    ),
    output_names=("metadata",),
    description="Build a device-resident schedule for mixed_quant_flash_attn.",
)
