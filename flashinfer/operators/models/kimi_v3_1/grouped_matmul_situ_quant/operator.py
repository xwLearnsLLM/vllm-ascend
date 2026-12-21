"""Public MXFP4 W13 grouped GEMM, SiTU and MXFP8 output contract."""

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

OP = "kimi_v3_1.grouped_matmul_situ_quant"
INPUTS = ("x", "weight", "weight_scale", "x_scale", "group_list")
FUSION = ("grouped_matmul", "dequantize", "situ", "dynamic_quantize")


def infer(arguments, layouts):
    inputs = tuple(arguments[name] for name in INPUTS)
    x, weight, weight_scale, x_scale, groups = inputs
    if x.ndim != 2 or groups.ndim != 1:
        raise ValueError("x must have rank 2 and group_list rank 1")
    m, e = x.shape[0], groups.shape[0]
    if e not in (14, 28) or not 1 <= m <= 4096:
        raise ValueError("expected 14 or 28 experts with M=1..4096")
    transposed = weight.ndim == 3 and weight.shape[1] == 1792
    weight_view = weight.transpose(1, 2) if transposed else weight
    scale_view = weight_scale.transpose(1, 2) if transposed and weight_scale.ndim == 4 else weight_scale
    scale_types = ("float8_e8m0fnu", "uint8", "int8")
    specs = (
        ("x", x, (m, 3584), ("float8_e4m3fn",)),
        ("weight", weight_view, (e, 6144, 1792), ("float4_e2m1fn_x2", "uint8", "int8")),
        ("weight_scale", scale_view, (e, 6144, 56, 2), scale_types),
        ("x_scale", x_scale, (m, 56, 2), scale_types),
        ("group_list", groups, (e,), ("int64",)),
    )
    for name, tensor, shape, dtypes in specs:
        if tuple(tensor.shape) != shape or str(tensor.dtype).removeprefix("torch.") not in dtypes:
            raise ValueError(f"{name} requires source shape {shape} and dtype in {dtypes}")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} requires a contiguous source or a matching weight/scale transpose view")
    group_list_type = arguments["group_list_type"]
    if group_list_type not in (0, 1):
        raise ValueError("group_list_type must be 0 (cumulative row ends) or 1 (per-expert row counts)")
    return Invocation(
        inputs,
        (OutputSpec((m, 3072), "float8_e4m3fn", x.device), OutputSpec((m, 48, 2), "float8_e8m0fnu", x.device)),
        {"group_list_type": group_list_type},
        InferenceSpec(fusion_ops=FUSION, auxiliary_outputs=("output_scale",)),
    )


def validate_values(arguments):
    if arguments["x"].device.type == "npu":
        import torch_npu

        if torch_npu.get_npu_format(arguments["weight"]) not in (0, 2, 29, 50):
            raise ValueError("weight requires ND, FRACTAL_NZ or FRACTAL_NZ_C0_16 storage")
        outputs = arguments.get("out") or ()
        dense = (arguments["x"], arguments["x_scale"], arguments["weight_scale"], arguments["group_list"], *outputs)
        if any(torch_npu.get_npu_format(t) not in (0, 2) for t in dense):
            raise ValueError("activations, scales, group_list and outputs require dense storage")
        if any(not t.is_contiguous() or t.data_ptr() % 4 for t in outputs):
            raise ValueError("W13 output buffers must be contiguous and 4-byte aligned")
    groups = arguments["group_list"].tolist()
    rows = arguments["x"].shape[0]
    if arguments["group_list_type"] == 0:
        if groups[0] < 0 or groups[-1] != rows or any(a > b for a, b in zip(groups, groups[1:])):
            raise ValueError("group_list must partition M rows using nonnegative, nondecreasing ends terminating at M")
    elif min(groups) < 0 or sum(groups) != rows:
        raise ValueError("group_list must partition M rows using nonnegative counts summing to M")


OPERATOR = OperatorDefinition(
    name="grouped_matmul_situ_quant",
    domain="kimi_v3_1",
    model="kimi_v3_1",
    op=OP,
    schema=(
        "(Tensor x, Tensor weight, Tensor weight_scale, Tensor x_scale, Tensor group_list, "
        "int group_list_type) -> (Tensor, Tensor)"
    ),
    output_names=("output", "output_scale"),
    tensor_shapes=(("M", "K"),),
    infer=infer,
    validate_values=validate_values,
    description=(
        "Fuse grouped projection, SiTU and MXFP8 quantization for Kimi MoE inference.\n\n"
        "Pass x, weight, weight_scale, x_scale, group_list and group_list_type. "
        "Set group_list_type=0 for cumulative row ends or group_list_type=1 for per-expert row counts. "
        "Both formats allow empty experts. "
        "The input row count and local expert count determine the internal tile size. Returns (output, output_scale)."
    ),
)
