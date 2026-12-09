"""Mixed W2/W4 expert feed-forward projection with one BF16 output."""

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

NAME = "mixed_quant_group_matmul_activation_quant_down"
INPUTS = (
    "x",
    "gate_up_weight",
    "gate_up_weight_table",
    "gate_up_weight_scale",
    "down_weight",
    "down_weight_table",
    "down_weight_scale",
    "x_scale",
    "group_list",
    "is_gate_up_weight_w4",
    "is_down_weight_w4",
)
AXES = (
    ("M", "K"),
    ("GW",),
    ("GA",),
    ("GR", "N"),
    ("DW",),
    ("DA",),
    ("DR", "D"),
    ("M", "KG", "PAIR"),
    ("E",),
    ("WORDS",),
    ("WORDS",),
    ("M", "D"),
)
DTYPES = (
    "float8_e4m3fn",
    "uint8",
    "uint8",
    "uint8",
    "uint8",
    "uint8",
    "uint8",
    "float8_e8m0fnu",
    "int64",
    "uint32",
    "uint32",
    "bfloat16",
)


def _check_storage(name, tensor, layouts):
    if not tensor.is_contiguous() or (layouts is not None and layouts.get(name) != "ND"):
        raise ValueError(f"{name} must use contiguous ND storage")
    if layouts is not None and tensor.numel():
        end = (tensor.storage_offset() + tensor.numel()) * tensor.element_size()
        if end > tensor.untyped_storage().nbytes():
            raise ValueError(f"{name} view exceeds its backing storage")


def infer(arguments, layouts):
    tensors = tuple(arguments[key] for key in INPUTS)
    for key, tensor, axes, dtype in zip(INPUTS, tensors, AXES, DTYPES):
        if tensor is None and key in ("gate_up_weight_table", "down_weight_table"):
            continue
        if tensor is None:
            raise ValueError(f"{key} is required")
        _check_storage(key, tensor, layouts)
        if tensor.ndim != len(axes) or str(tensor.dtype).removeprefix("torch.") != dtype:
            raise ValueError(f"{key} requires rank {len(axes)} and dtype {dtype}")
    if arguments.get("out") is not None:
        out = arguments["out"]
        if isinstance(out, (tuple, list)) and len(out) == 1:
            out = out[0]
        if layouts is not None and "out" not in layouts:
            import torch

            if out.device.type == torch._C._get_privateuse1_backend_name():
                import torch_npu

                layouts = dict(layouts, out="ND" if torch_npu.get_npu_format(out) == 2 else "unknown")
            else:
                layouts = dict(layouts, out="ND")
        _check_storage("out", out, layouts)
    attrs = {key: arguments[key] for key in ("activation_type", "group_list_type")}
    if attrs["activation_type"] not in ("swiglu", "swiglu_clamped", "situ_glu"):
        raise ValueError("activation_type must be swiglu, swiglu_clamped or situ_glu")
    if attrs["group_list_type"] != 1:
        raise ValueError("group_list_type must be 1 (counts)")
    x, gw, ga, gs, dw, da, ds, xs, groups, gb, db = tensors
    m, k = x.shape
    e = groups.shape[0]
    n, d = gs.shape[1], ds.shape[1]
    if min(m, k, n, d, e) < 1 or k % 64 or n % 128 or d % 32:
        raise ValueError("positive dimensions and K/N/D alignment of 64/128/32 are required")
    if xs.shape != (m, k // 64, 2):
        raise ValueError("scale dimensions disagree with token, channel or expert counts")
    if gb.shape != ((e + 31) // 32,) or db.shape != gb.shape:
        raise ValueError("each route bitmap requires ceil(E / 32) words")
    for w, table, scales, inner, channels in (
        (gw, ga, gs, k, n),
        (dw, da, ds, n // 2, d),
    ):
        base = inner * channels // 4
        blocks, rem = divmod(w.numel(), base)
        if rem or not e <= blocks <= 2 * e:
            raise ValueError("packed weight size is incompatible with the expert dimensions")
        w4 = blocks - e
        w2 = e - w4
        if (table.numel() if table is not None else 0) != w2 * (inner // 32) * channels:
            raise ValueError("the compact FP8 table must contain exactly the W2 expert segments")
        if scales.shape[0] != 8 * w2 + (inner // 32) * w4:
            raise ValueError("weight_scale has an incorrect number of packed rows")
    return Invocation(
        tensors,
        (OutputSpec((m, d), "bfloat16", x.device),),
        attrs,
        InferenceSpec(compute_dtype="float8_e4m3fn", accumulator_dtype="float32"),
    )


def _check_weight_scale(scale, words, experts, inner, stage):
    # Rows follow expert order. W2 uses little-endian uint64 channel words;
    # W4 uses one E8M0 byte per channel and K32 group.

    rows = scale.numpy()
    offset = 0
    for expert in range(experts):
        w4 = (words[expert // 32] >> (expert % 32)) & 1
        stop = offset + (inner // 32 if w4 else 8)
        segment = rows[offset:stop].reshape(-1)
        if w4:
            invalid = (segment == 0xFF).any()
        else:
            values = segment.view("<u8")
            invalid = ((values & 0xFFFFFFFF00001FFF) != 0).any() or ((values & 0x7F800000) == 0x7F800000).any()
        if invalid:
            raise ValueError(f"{stage}_weight_scale contains an invalid W{4 if w4 else 2} scale at expert {expert}")
        offset = stop


def validate_values(arguments):
    # The Torch frontend requires every tensor on the same device. Match the
    # ACLNN host-placement checks without reading device payloads during inference.
    if arguments["group_list"].device.type != "cpu":
        return

    import torch

    if (arguments["x_scale"].view(torch.uint8) == 0xFF).any().item():
        raise ValueError("x_scale contains invalid E8M0 code 0xFF")
    counts = arguments["group_list"].tolist()
    if min(counts) < 0 or sum(counts) != arguments["x"].shape[0]:
        raise ValueError("group_list must contain nonnegative counts that sum to M")
    e = len(counts)
    masks = []
    for stage, inner in (
        ("gate_up", arguments["x"].shape[1]),
        ("down", arguments["gate_up_weight_scale"].shape[1] // 2),
    ):
        words = arguments[f"is_{stage}_weight_w4"].tolist()
        if e % 32 and words[-1] >> (e % 32):
            raise ValueError("unused route bitmap bits must be zero")
        w4 = sum(bin(word).count("1") for word in words)
        channels = arguments[f"{stage}_weight_scale"].shape[1]
        if arguments[f"{stage}_weight"].numel() != (e + w4) * inner * channels // 4:
            raise ValueError(f"{stage} packed weight length disagrees with its route bitmap")
        _check_weight_scale(arguments[f"{stage}_weight_scale"], words, e, inner, stage)
        masks.append(words)
    if any(g & ~d for g, d in zip(*masks)):
        raise ValueError("a W4 gate/up expert requires a W4 down projection")


OPERATOR = OperatorDefinition(
    name=NAME,
    domain="gemm",
    op="gemm." + NAME,
    schema="(Tensor x, Tensor gate_up_weight, Tensor gate_up_weight_scale, "
    "Tensor down_weight, Tensor down_weight_scale, Tensor x_scale, Tensor group_list, "
    "Tensor is_gate_up_weight_w4, Tensor is_down_weight_w4, *, Tensor? gate_up_weight_table=None, "
    'Tensor? down_weight_table=None, str activation_type="swiglu", int group_list_type=1) -> Tensor',
    output_names=("y",),
    tensor_shapes=AXES,
    infer=infer,
    validate_values=validate_values,
    description="Grouped W2/W4 Gate/Up projection, gated activation, MXFP8 quantization and Down projection.",
)
