"""Public contract for the GLM v5 fused gather + QSFA operator."""

from math import isfinite

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec, QuantSpec

DEFAULT_SOFTMAX_SCALE = 1.0 / 24.0
RECORD_BYTES = 656
TOPK = 2048
MAX_HOST_PAGES = 16385

KV_QUANTIZATION = QuantSpec(
    scheme="symmetric",
    storage_dtype="float8_e4m3fn",
    compute_dtype="bfloat16",
    accumulator_dtype="float32",
    scale_dtype="float32",
    granularity="group",
    group_size=(128,),
    axis=(-1,),
    physical_layout="PA_BSND_FP8_BF16_FP32_INTERLEAVED",
)

INPUT_NAMES = (
    "query",
    "hot_kv",
    "miss_host_physical_rows",
    "miss_device_physical_rows",
    "host_kv",
    "miss_counts",
)


def _dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def infer(arguments, _layouts):
    """Validate tensor metadata only, including when called by FakeTensor."""
    q = arguments["query"]
    hot = arguments["hot_kv"]
    miss_host = arguments["miss_host_physical_rows"]
    miss_device = arguments["miss_device_physical_rows"]
    host_kv = arguments.get("host_kv")
    miss_counts = arguments.get("miss_counts")
    host_device_address = arguments["host_device_address"]
    host_rows = arguments["host_rows"]
    scale = arguments.get("softmax_scale", DEFAULT_SOFTMAX_SCALE)
    sparse_mode = arguments.get("sparse_mode", 3)
    decode_batch = arguments.get("decode_batch", False)

    if q.ndim != 3 or q.shape[-1] != 576:
        raise ValueError("query must be BF16 [T,H,576]")
    tokens, heads = q.shape[0], q.shape[1]
    if tokens < 1 or not 1 <= heads <= 64 or _dtype(q) != "bfloat16":
        raise ValueError("query must be BF16 [T,H,576] with 1 <= H <= 64")
    if not q.is_contiguous() or q.requires_grad:
        raise ValueError("query must be a contiguous inference tensor")
    if type(host_device_address) is not int or host_device_address <= 0:
        raise ValueError("host_device_address must be a positive integer")
    if type(host_rows) is not int or not 0 < host_rows <= MAX_HOST_PAGES * 128 or host_rows % 128:
        raise ValueError("host_rows must be a positive multiple of 128 within the fused Host limit")
    if host_kv is not None:
        if (
            host_kv.device.type != "cpu"
            or _dtype(host_kv) != "uint8"
            or tuple(host_kv.shape) != (host_rows, RECORD_BYTES)
            or not host_kv.is_contiguous()
        ):
            raise ValueError("host_kv must be contiguous uint8 [host_rows,656] on CPU")
    if (
        hot.ndim != 4
        or tuple(hot.shape[1:]) != (128, 1, RECORD_BYTES)
        or not 1 <= hot.shape[0] < (1 << 25)
        or _dtype(hot) != "uint8"
        or not hot.is_contiguous()
    ):
        raise ValueError("hot_kv must be contiguous uint8 [pages,128,1,656]")
    for name, value in (
        ("miss_host_physical_rows", miss_host),
        ("miss_device_physical_rows", miss_device),
    ):
        if (
            value.ndim != 2
            or tuple(value.shape) != (tokens, TOPK)
            or _dtype(value) != "int32"
            or not value.is_contiguous()
        ):
            raise ValueError(f"{name} must be contiguous int32 [T,2048]")
    if miss_counts is not None and (
        miss_counts.ndim != 1
        or tuple(miss_counts.shape) != (tokens,)
        or _dtype(miss_counts) != "int32"
        or not miss_counts.is_contiguous()
    ):
        raise ValueError("miss_counts must be contiguous int32 [T]")
    tensors = (q, hot, miss_host, miss_device, host_kv, miss_counts)
    if any(t is not None and t.requires_grad for t in tensors):
        raise ValueError("mixed_qsfa_gather is inference-only")
    if any(t is not None and t is not host_kv and t.device != q.device for t in tensors):
        raise ValueError("all device tensors must be on the same NPU")
    if type(sparse_mode) is not int or sparse_mode not in (0, 3):
        raise ValueError("sparse_mode must be 0 (full) or 3 (bottom-right causal)")
    if type(decode_batch) is not bool:
        raise ValueError("decode_batch must be bool")
    scale = float(scale)
    if not isfinite(scale) or abs(scale) > 3.4028234663852886e38:
        raise ValueError("softmax_scale must be finite in float32")
    return Invocation(
        tensors,
        (OutputSpec((tokens, heads, 512), "bfloat16", q.device),),
        {
            "host_device_address": host_device_address,
            "host_rows": host_rows,
            "softmax_scale": scale,
            "sparse_mode": sparse_mode,
            "decode_batch": decode_batch,
        },
        InferenceSpec(
            compute_dtype="bfloat16",
            accumulator_dtype="float32",
            attention_variant="mla",
            kv_cache_type="paged",
            sparse_format="token_sparse",
            causal=sparse_mode == 3,
            quantization=((1, KV_QUANTIZATION),),
        ),
        host_input_indices=(4,),
    )


OPERATOR = OperatorDefinition(
    name="mixed_qsfa_gather",
    domain="glm_v5",
    model="glm_v5",
    op="glm_v5.mixed_qsfa_gather",
    schema=(
        "(Tensor query, int host_device_address, int host_rows, Tensor hot_kv, "
        "Tensor miss_host_physical_rows, Tensor miss_device_physical_rows, *, "
        "Tensor? host_kv=None, Tensor? miss_counts=None, "
        f"float softmax_scale={DEFAULT_SOFTMAX_SCALE!r}, int sparse_mode=3, "
        "bool decode_batch=False) -> Tensor"
    ),
    output_names=("attention_out",),
    infer=infer,
    description=(
        "Fused Host-pool gather/refill and quant_mode=2 sparse flash attention over "
        "the full 2048-token selection on Ascend950."
    ),
)
