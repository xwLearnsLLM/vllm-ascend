"""Prepare demand-fill tables, physical tags, inverse page mappings and empty slots in place."""

import torch

from flashinfer.operators import OperatorDefinition

NAME = "hisparse_pre_qlih"
OP = "glm_v5." + NAME
INT32_MAX = 2**31 - 1
_SCHEMA_INPUTS = (
    "(Tensor starts, Tensor requests, Tensor lengths, Tensor states, Tensor source, Tensor "
    "resident, Tensor hot, "
    "Tensor(d!) tables, Tensor(e!) valid, Tensor(f!) ends, Tensor(g!) tags, Tensor(h!) inverse, "
    "Tensor(i!) slots, Tensor(j!) empty, Tensor(k!) meta, int page_stride, int kv_block_size=128, "
    "int resident_hot_block_null_value=0"
)
TORCH_SCHEMA = _SCHEMA_INPUTS + ", Tensor(a!)? projection_state=None) -> ()"
MUTATES_ARGS = (
    "tables",
    "valid",
    "ends",
    "tags",
    "inverse",
    "slots",
    "empty",
    "meta",
    "projection_state",
)
INPUT_NAMES = (
    "starts",
    "requests",
    "lengths",
    "states",
    "source",
    "resident",
    "hot",
    "tables",
    "valid",
    "ends",
    "tags",
    "inverse",
    "slots",
    "empty",
    "meta",
)


def _axis(tensor, axis):
    if tensor.ndim <= axis:
        raise ValueError("Missing tensor axis")
    return tensor.size(axis)


def plan_arguments(
    starts,
    requests,
    lengths,
    states,
    source,
    resident,
    hot,
    tables,
    valid,
    ends,
    tags,
    inverse,
    slots,
    empty,
    meta,
    page_stride,
    kv_block_size=128,
    resident_hot_block_null_value=0,
    projection_state=None,
):
    """Check metadata without reading device data and pack the ACLNN arguments."""
    if any(
        type(x) is not int
        for x in (
            page_stride,
            kv_block_size,
            resident_hot_block_null_value,
        )
    ):
        raise ValueError("Scalar parameters must be integers")
    if not 1 <= kv_block_size <= 4096 or kv_block_size & (kv_block_size - 1):
        raise ValueError("kv_block_size must be a power of two in [1,4096]")
    b, p = lengths.numel(), states.numel()
    if not 1 <= b <= p <= INT32_MAX or not 1 <= page_stride <= INT32_MAX or requests.numel() < 1:
        raise ValueError("Invalid plan batch or page_stride")
    spans = []
    widths = []
    attributes = {"page_stride": page_stride}
    for name, table, rows in (
        ("source", source, b),
        ("resident", resident, p),
        ("hot", hot, b),
    ):
        if (
            table.ndim != 2
            or table.size(0) < rows
            or not 1 <= table.size(1) <= INT32_MAX
            or table.stride(1) != 1
            or table.stride(0) < table.size(1)
        ):
            raise ValueError(f"{name} requires non-overlapping row-major pages")
        width, stride = table.size(1), table.stride(0)
        widths.append(width)
        spans.append(table.as_strided(((rows - 1) * stride + width,), (1,)))
        attributes[name + "_width"] = width
        attributes[name + "_stride"] = stride
    source, resident, hot = spans
    w = max(widths)
    d = _axis(tags, 1)
    if not 1 <= d <= 32768 or w * kv_block_size > 2**21 or not 1 <= _axis(inverse, 1) <= INT32_MAX // kv_block_size:
        raise ValueError("Invalid tags, slot pitch or inverse table")
    if not -(2**31) <= resident_hot_block_null_value <= INT32_MAX:
        raise ValueError("Null block must fit int32")
    attributes.update(
        kv_block_size=kv_block_size,
        resident_hot_block_null_value=resident_hot_block_null_value,
    )
    specs = (
        (starts, torch.int32, (b + 1,)),
        (requests, torch.int32, (requests.numel(),)),
        (lengths, torch.int32, (b,)),
        (states, torch.int32, (p,)),
        (source, torch.int32, (source.numel(),)),
        (resident, torch.int32, (resident.numel(),)),
        (hot, torch.int32, (hot.numel(),)),
        (tables, torch.int32, (3, p, w)),
        (valid, torch.int32, (1,)),
        (ends, torch.int32, (b,)),
        (tags, torch.int32, (p, d)),
        (inverse, torch.int32, (b, inverse.size(1))),
        (slots, torch.int16, (b, (w * kv_block_size + 127) // 128 * 128)),
        (empty, torch.int32, (b, (d + 127) // 128 * 128)),
        (meta, torch.int32, (b, 6)),
    )
    device = starts.device
    if device.type not in ("meta", torch._C._get_privateuse1_backend_name()):
        raise ValueError("Expected NPU or Meta tensors")
    for name, (tensor, dtype, shape) in zip(INPUT_NAMES, specs):
        if tensor.device != device or tensor.dtype != dtype or tuple(tensor.shape) != shape:
            raise ValueError(f"{name} must be {dtype} {shape} on {device}")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    tensors = tuple(spec[0] for spec in specs)
    # The fixed ACLNN signature uses tags as the no-projection sentinel.
    if projection_state is not None and (
        projection_state.device != device
        or projection_state.dtype != torch.int32
        or projection_state.shape != (p, d + 3)
        or not projection_state.is_contiguous()
        or torch._C._is_alias_of(projection_state, tags)
    ):
        raise ValueError("projection_state requires independent contiguous int32 [P, D+3] storage")
    history = tags if projection_state is None else projection_state
    return tensors[:7] + (history,) + tensors[7:], attributes


def _dispatch(
    starts,
    requests,
    lengths,
    states,
    source,
    resident,
    hot,
    tables,
    valid,
    ends,
    tags,
    inverse,
    slots,
    empty,
    meta,
    page_stride,
    kv_block_size=128,
    resident_hot_block_null_value=0,
    projection_state=None,
):
    from flashinfer.runtime import build_signature, current_hardware, dispatch
    from flashinfer.runtime.runner import run_selected

    tensors, attributes = plan_arguments(
        starts,
        requests,
        lengths,
        states,
        source,
        resident,
        hot,
        tables,
        valid,
        ends,
        tags,
        inverse,
        slots,
        empty,
        meta,
        page_stride,
        kv_block_size,
        resident_hot_block_null_value,
        projection_state,
    )
    decision = dispatch(build_signature(OP, tensors), current_hardware())
    run_selected(decision.kernel_id, *tensors, **attributes)


def _meta(
    starts,
    requests,
    lengths,
    states,
    source,
    resident,
    hot,
    tables,
    valid,
    ends,
    tags,
    inverse,
    slots,
    empty,
    meta,
    page_stride,
    kv_block_size=128,
    resident_hot_block_null_value=0,
    projection_state=None,
):
    plan_arguments(
        starts,
        requests,
        lengths,
        states,
        source,
        resident,
        hot,
        tables,
        valid,
        ends,
        tags,
        inverse,
        slots,
        empty,
        meta,
        page_stride,
        kv_block_size,
        resident_hot_block_null_value,
        projection_state,
    )


def torch_declarations():
    from flashinfer.jit.torch_library import AscendCOp

    # PyTorch 2.10 drops trailing defaults before ADInplaceOrView indexes the
    # writable arguments. Keep the absent tensor out of that mutation list.
    return (
        AscendCOp("flashinfer::" + NAME, TORCH_SCHEMA, _dispatch, _meta, MUTATES_ARGS),
        AscendCOp(
            "flashinfer::" + NAME + "_out",
            _SCHEMA_INPUTS + ") -> ()",
            _dispatch,
            _meta,
            MUTATES_ARGS[:-1],
        ),
    )


OPERATOR = OperatorDefinition(
    name=NAME,
    domain="glm_v5",
    model="glm_v5",
    op=OP,
    public_entry="flashinfer.operators.models.glm_v5." + NAME + ".interface:" + NAME,
    torch_declarations=torch_declarations,
    description="Prepare demand-fill tables, physical tags, inverse page mappings and empty slots in place.",
)
