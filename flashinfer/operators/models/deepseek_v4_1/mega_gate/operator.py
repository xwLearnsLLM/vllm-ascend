"""Mega Gate public contract, including the read/write logical routing buffer."""

import inspect
import math
from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec

INPUTS = (
    "x",
    "weight",
    "mask",
    "bias",
    "image_bias",
    "image_token_mask",
    "fix_routing_mask",
    "to_physical_map",
    "logical_count",
    "unmapped_topk_idx",
    "force_random",
)
OUTPUTS = ("topk_idx", "topk_weights")
DTYPES = (
    "bfloat16",
    "bfloat16",
    "bool",
    "float32",
    "float32",
    "bool",
    "bool",
    "int32",
    "int32",
    "int64",
    "bool",
    "int64",
    "float32",
)
SHAPES = (
    ("M", "K"),
    ("N", "K"),
    ("M",),
    ("N",),
    ("N",),
    ("M",),
    ("M",),
    ("E", "D"),
    ("E",),
    ("M", "T"),
    ("M",),
    ("M", "P"),
    ("M", "P"),
)
LIMIT = 3.4028234663852886e38


def infer(arguments, layouts):
    import torch

    tensors = tuple(arguments[key] for key in INPUTS)
    x, w = tensors[:2]
    if x.ndim != 2 or w.ndim != 2:
        raise ValueError("x and weight must be matrices")
    m, k = x.shape
    n = w.shape[0]
    t = arguments["num_topk"]
    s = arguments["num_shared_experts"] if arguments["use_shared_as_routed"] else 0
    if not 0 <= m <= 1048576 or k <= 0 or k % 128 or not 4 <= n <= 512 or n % 4:
        raise ValueError("invalid M, K or N")
    if not 1 <= t <= min(n, 32) or (
        arguments["use_shared_as_routed"] and (s not in (1, 2) or t % s or n % (t // s) or t + s > 32)
    ):
        raise ValueError("invalid topk or shared expert grouping")
    scale = arguments["routed_scaling_factor"]
    if (
        arguments["ep_rank"] < 0
        or arguments["scoring_func"] != "sqrtsoftplus"
        or not math.isfinite(scale)
        or abs(scale) > LIMIT
    ):
        raise ValueError("invalid rank, scoring function or scaling factor")
    if (tensors[4] is None) != (tensors[5] is None) or (tensors[7] is None) != (tensors[8] is None):
        raise ValueError("image bias/mask and physical map/count must be supplied in pairs")
    if tensors[6] is not None and tensors[9] is None:
        raise ValueError("fixed routing requires unmapped_topk_idx")
    table = tensors[7]
    if table is not None and (table.ndim != 2 or table.shape[1] < 1):
        raise ValueError("invalid physical map width")
    sizes = dict(M=m, K=k, N=n, E=n + s, D=1 if table is None else table.shape[1], T=t)
    for name, value, dtype, shape in zip(INPUTS, tensors, DTYPES, SHAPES):
        if value is None:
            continue
        if value.dtype != getattr(torch, dtype) or tuple(value.shape) != tuple(sizes[key] for key in shape):
            raise ValueError(f"invalid {name} shape or dtype")
        if name == "unmapped_topk_idx":
            if value.stride(1) != 1 or (m > 1 and value.stride(0) < t):
                raise ValueError("invalid logical index strides")
        elif not value.is_contiguous() or (layouts is not None and layouts[name] != "ND"):
            raise ValueError(f"{name} must be contiguous ND")
    attrs = dict(
        num_topk=t,
        shared=s,
        scale=scale,
        ep_rank=arguments["ep_rank"],
        deterministic=torch.are_deterministic_algorithms_enabled(),
    )
    return Invocation(tensors, tuple(OutputSpec((m, t + s), ty, x.device) for ty in DTYPES[-2:]), attrs, None)


def mega_gate(
    x,
    weight,
    num_topk,
    use_shared_as_routed,
    num_shared_experts,
    routed_scaling_factor,
    ep_rank,
    scoring_func="sqrtsoftplus",
    mask=None,
    bias=None,
    image_bias=None,
    image_token_mask=None,
    fix_routing_mask=None,
    to_physical_map=None,
    logical_count=None,
    unmapped_topk_idx=None,
    force_random=None,
    out=None,
    *,
    backend=None,
    kernel_id=None,
):
    """Return routed expert IDs and weights, optionally updating logical IDs."""
    arguments = locals().copy()
    import torch
    from flashinfer.aclnn._ops import ensure_registered

    ensure_registered()
    arguments.pop("out")
    arguments["backend"] = getattr(backend, "value", backend)
    if out is None:
        return torch.ops.flashinfer.mega_gate(**arguments)
    if not isinstance(out, (tuple, list)) or len(out) != 2:
        raise ValueError("out must contain both IDs and weights")
    torch.ops.flashinfer.mega_gate_out(**arguments, topk_idx=out[0], topk_weights=out[1])
    return tuple(out)


def _handler(meta, provided):
    def invoke(*args, **kwargs):
        from flashinfer.operators.runtime import execute, fake, metadata

        if provided:
            kwargs["out"] = args[:2]
            args = args[2:]
        # Torch strips trailing defaults before versioning write aliases. Keep the
        # nullable mutation slot required in the internal dispatcher schema.
        kwargs["unmapped_topk_idx"] = args[0]
        args = args[1:]
        if len(args) > 15:
            kwargs["force_random"] = args[15]
            args = args[:15]
        bound = inspect.signature(mega_gate).bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = dict(bound.arguments)
        # Empty inputs bypass backend dispatch, so check the device before that fast path.
        if not meta:
            from flashinfer.runtime import current_hardware

            soc = current_hardware().soc_model
            if soc != "Ascend950":
                raise RuntimeError(f"Mega Gate requires Ascend950, got {soc}")
        if meta or arguments["x"].numel() == 0:
            result = fake("deepseek_v4_1.mega_gate", arguments)
        else:
            logical = arguments["unmapped_topk_idx"]
            if logical is not None and not logical.is_contiguous():
                metadata("deepseek_v4_1.mega_gate", arguments)
                arguments["unmapped_topk_idx"] = logical.contiguous()
            result = execute("deepseek_v4_1.mega_gate", arguments)
            if logical is not arguments["unmapped_topk_idx"]:
                logical.copy_(arguments["unmapped_topk_idx"])
        return None if provided else result

    return invoke


def torch_declarations():
    from flashinfer.jit.torch_library import AscendCOp

    inputs = (
        "Tensor(a!)? unmapped_topk_idx, Tensor x, Tensor weight, int num_topk, bool use_shared_as_routed, int num_shared_experts, "
        "float routed_scaling_factor, int ep_rank, str scoring_func='sqrtsoftplus', Tensor? mask=None, Tensor? bias=None, "
        "Tensor? image_bias=None, Tensor? image_token_mask=None, Tensor? fix_routing_mask=None, Tensor? to_physical_map=None, "
        "Tensor? logical_count=None, Tensor? force_random=None, *, "
    )
    options = "str? backend=None, str? kernel_id=None"
    return (
        AscendCOp(
            "flashinfer::mega_gate",
            f"({inputs}{options}) -> (Tensor, Tensor)",
            _handler(False, False),
            _handler(True, False),
            ("unmapped_topk_idx",),
        ),
        AscendCOp(
            "flashinfer::mega_gate_out",
            f"(Tensor(b!) topk_idx, Tensor(c!) topk_weights, {inputs}{options}) -> ()",
            _handler(False, True),
            _handler(True, True),
            ("unmapped_topk_idx", *OUTPUTS),
        ),
    )


OPERATOR = OperatorDefinition(
    name="mega_gate",
    domain="deepseek_v4_1",
    model="deepseek_v4_1",
    op="deepseek_v4_1.mega_gate",
    public_entry="flashinfer.operators.models.deepseek_v4_1.mega_gate.operator:mega_gate",
    torch_declarations=torch_declarations,
    output_names=OUTPUTS,
    infer=infer,
    tensor_shapes=SHAPES,
    description="Fuse BF16 gate projection, scoring, expert selection and replica mapping.",
)
