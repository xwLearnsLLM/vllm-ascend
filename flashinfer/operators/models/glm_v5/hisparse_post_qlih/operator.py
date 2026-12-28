"""Commit demand-fill copies to physical tags and evict cold slots using pooled scores."""

import torch

from flashinfer.operators import OperatorDefinition

NAME = "hisparse_post_qlih"
OP = "glm_v5." + NAME
INT32_MAX = 2**31 - 1
TORCH_SCHEMA = (
    "(Tensor meta, Tensor scores, Tensor src, Tensor dst, Tensor counts, Tensor source, Tensor "
    "inverse, Tensor(a!) tags, Tensor(b!) empty, int reserve, int group_size, int "
    "kv_block_size=128) -> ()"
)
MUTATES_ARGS = ("tags", "empty")
INPUT_NAMES = (
    "meta",
    "scores",
    "src",
    "dst",
    "counts",
    "source",
    "inverse",
    "tags",
    "empty",
)


def _axis(tensor, axis):
    if tensor.ndim <= axis:
        raise ValueError("Missing tensor axis")
    return tensor.size(axis)


def evict_arguments(
    meta,
    scores,
    src,
    dst,
    counts,
    source,
    inverse,
    tags,
    empty,
    reserve,
    group_size,
    kv_block_size=128,
):
    """Check metadata without reading device data and pack the ACLNN arguments."""
    if any(
        type(x) is not int
        for x in (
            reserve,
            group_size,
            kv_block_size,
        )
    ):
        raise ValueError("Scalar parameters must be integers")
    if not 1 <= kv_block_size <= 4096 or kv_block_size & (kv_block_size - 1):
        raise ValueError("kv_block_size must be a power of two in [1,4096]")
    b, p, d = _axis(meta, 0), _axis(tags, 0), _axis(tags, 1)
    if (
        not 1 <= b <= p <= INT32_MAX
        or not 1 <= d <= 32768
        or not 0 <= reserve <= 32768
        or not 1 <= group_size <= INT32_MAX
    ):
        raise ValueError("Invalid batch, tags, reserve or group_size")
    if (
        not 1 <= _axis(scores, 1) <= 2**21
        or not 1 <= _axis(inverse, 1) <= 2**31 // kv_block_size
        or not 1 <= _axis(source, 1) <= INT32_MAX
    ):
        raise ValueError("Invalid scores or page tables")
    attributes = {
        "reserve": reserve,
        "group_size": group_size,
        "kv_block_size": kv_block_size,
    }
    specs = (
        (meta, torch.int32, (b, 6)),
        (scores, torch.uint16, (b, scores.size(1))),
        (src, torch.int32, (b, 32768)),
        (dst, torch.int32, (b, 32768)),
        (counts, torch.int32, (b,)),
        (source, torch.int32, (b, source.size(1))),
        (inverse, torch.int32, (b, inverse.size(1))),
        (tags, torch.int32, (p, d)),
        (empty, torch.int32, (b, d)),
    )
    device = meta.device
    if device.type not in ("meta", torch._C._get_privateuse1_backend_name()):
        raise ValueError("Expected NPU or Meta tensors")
    for name, (tensor, dtype, shape) in zip(INPUT_NAMES, specs):
        if tensor.device != device or tensor.dtype != dtype or tuple(tensor.shape) != shape:
            raise ValueError(f"{name} must be {dtype} {shape} on {device}")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    tensors = tuple(spec[0] for spec in specs)
    return tensors, attributes


def _dispatch(
    meta,
    scores,
    src,
    dst,
    counts,
    source,
    inverse,
    tags,
    empty,
    reserve,
    group_size,
    kv_block_size=128,
):
    from flashinfer.runtime import build_signature, current_hardware, dispatch
    from flashinfer.runtime.runner import run_selected

    tensors, attributes = evict_arguments(
        meta,
        scores,
        src,
        dst,
        counts,
        source,
        inverse,
        tags,
        empty,
        reserve,
        group_size,
        kv_block_size,
    )
    decision = dispatch(build_signature(OP, tensors), current_hardware())
    run_selected(decision.kernel_id, *tensors, **attributes)


def _meta(
    meta,
    scores,
    src,
    dst,
    counts,
    source,
    inverse,
    tags,
    empty,
    reserve,
    group_size,
    kv_block_size=128,
):
    evict_arguments(
        meta,
        scores,
        src,
        dst,
        counts,
        source,
        inverse,
        tags,
        empty,
        reserve,
        group_size,
        kv_block_size,
    )


def torch_declarations():
    from flashinfer.jit.torch_library import AscendCOp

    return (AscendCOp("flashinfer::" + NAME, TORCH_SCHEMA, _dispatch, _meta, MUTATES_ARGS),)


OPERATOR = OperatorDefinition(
    name=NAME,
    domain="glm_v5",
    model="glm_v5",
    op=OP,
    public_entry="flashinfer.operators.models.glm_v5." + NAME + ".interface:" + NAME,
    torch_declarations=torch_declarations,
    description="Commit demand-fill copies to physical tags and evict cold slots using pooled scores.",
)
