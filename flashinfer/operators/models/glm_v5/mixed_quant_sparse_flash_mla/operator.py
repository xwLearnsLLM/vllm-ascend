"""GLM CSA with interleaved FP8/BF16/FP32 records and live request boundaries."""

from math import isfinite

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.operators.models.glm_v5._attention_dispatch import SparseAttention
from flashinfer.operators.models.glm_v5._kv_layout import has_contiguous_pages
from flashinfer.runtime import InferenceSpec, QuantSpec

INPUTS = (
    "query",
    "ori_kv",
    "cmp_kv",
    "ori_block_table",
    "cmp_block_table",
    "cmp_sparse_indices",
    "ori_lengths",
    "cmp_lengths",
)
DEFAULT_SOFTMAX_SCALE = 1.0 / 24.0
KV_DTYPES = ("uint8", "float8_e4m3fn")
INT8_HEAD_COUNTS = (4, 8, 16, 64)
KV_QUANTIZATION = QuantSpec(
    scheme="symmetric",
    storage_dtype="float8_e4m3fn",
    scale_dtype="float32",
    granularity="group",
    group_size=(128,),
    axis=(-1,),
    physical_layout="PA_BSND_FP8_BF16_FP32_INTERLEAVED",
    compute_dtype="bfloat16",
    accumulator_dtype="float32",
)
INT8_KV_QUANTIZATION = QuantSpec(
    scheme="symmetric",
    storage_dtype="int8",
    scale_dtype="float32",
    granularity="group",
    group_size=(128,),
    axis=(-1,),
    physical_layout="PA_BSND_INT8_BF16_FP32_INTERLEAVED",
    compute_dtype="bfloat16",
    accumulator_dtype="float32",
)


def _dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def infer(arguments, _layouts):
    """Validate tensor metadata only, including when called by FakeTensor."""
    tensors = tuple(arguments[name] for name in INPUTS)
    query, ori, cmp, ori_table, cmp_table, indices, ori_lengths, cmp_lengths = tensors
    if any(t.requires_grad for t in tensors):
        raise ValueError("mixed_quant_sparse_flash_mla is inference-only")
    if not all(t.is_contiguous() for t in (query, *tensors[3:])):
        raise ValueError("all QSMLA inputs except ori_kv and cmp_kv must be contiguous")

    is_int8 = _dtype(ori) == "int8" or _dtype(cmp) == "int8"
    if is_int8:
        if (
            query.ndim != 3
            or query.shape[1] not in INT8_HEAD_COUNTS
            or query.shape[2] != 576
            or _dtype(query) != "bfloat16"
        ):
            raise ValueError("int8 QSMLA query must be BF16 [T,N1,576] with N1 in {4, 8, 16, 64}")
        for name, kv in (("ori_kv", ori), ("cmp_kv", cmp)):
            if kv.ndim != 4 or tuple(kv.shape[1:]) != (128, 1, 656) or not 1 <= kv.shape[0] < (1 << 25):
                raise ValueError(f"{name} must be [P,128,1,656] with 1 <= P < 2**25")
            if _dtype(kv) != "int8":
                raise ValueError("int8 QSMLA requires both ori_kv and cmp_kv to be signed int8")
            if not kv.is_contiguous():
                raise ValueError(f"{name} must be contiguous for int8 QSMLA")
        kv_quant = INT8_KV_QUANTIZATION
    else:
        if query.ndim != 3 or tuple(query.shape[1:]) != (64, 576) or _dtype(query) != "bfloat16":
            raise ValueError("query must be BF16 [T,64,576]")
        for name, kv in (("ori_kv", ori), ("cmp_kv", cmp)):
            if kv.ndim != 4 or tuple(kv.shape[1:]) != (128, 1, 656) or not 1 <= kv.shape[0] < (1 << 25):
                raise ValueError(f"{name} must be [P,128,1,656] with 1 <= P < 2**25")
            if not has_contiguous_pages(kv):
                raise ValueError(f"{name} must have contiguous, non-overlapping pages")
            if _dtype(kv) not in KV_DTYPES:
                raise ValueError(f"{name} must contain packed FP8/BF16/FP32 bytes (uint8 or float8_e4m3fn view)")
        kv_quant = KV_QUANTIZATION
    for name, table in (("ori_block_table", ori_table), ("cmp_block_table", cmp_table)):
        if table.ndim != 2 or table.shape[0] < 1 or not 1 <= table.shape[1] <= 8192:
            raise ValueError(f"{name} must be [B,W] with B >= 1 and 1 <= W <= 8192")

    tokens = query.shape[0]
    heads = query.shape[1]
    batch = ori_table.shape[0]
    offsets = arguments.get("cu_seqlens_q")
    if cmp_table.shape[0] != batch or not 0 < tokens < 2**31 or batch >= 2**31:
        raise ValueError("both page tables must share B; B and T must be positive int32 values")
    if offsets is None:
        if tokens % batch:
            raise ValueError("both page tables must share B and equal query lengths require T=B*S1")
    elif tuple(offsets.shape) != (batch + 1,) or _dtype(offsets) != "int32" or not offsets.is_contiguous():
        raise ValueError("cu_seqlens_q must be contiguous int32 [B+1]")
    elif offsets.device != query.device:
        raise ValueError("cu_seqlens_q and query must be on the same device")
    if tuple(indices.shape) not in ((tokens, 2048), (tokens, 1, 2048)):
        raise ValueError("cmp_sparse_indices must be [T,2048] or [T,1,2048]")
    if tuple(ori_lengths.shape) != (batch,) or tuple(cmp_lengths.shape) != (batch,):
        raise ValueError("ori_lengths and cmp_lengths must be [B]")
    if any(_dtype(tensor) != "int32" for tensor in tensors[3:]):
        raise ValueError("page tables, sparse indices and actual lengths must be int32")
    if any(tensor.device != query.device for tensor in tensors[1:]):
        raise ValueError("mixed_quant_sparse_flash_mla requires one device for all tensors")

    want_lse = arguments.get("return_softmax_lse", False)
    scale = arguments.get("softmax_scale", DEFAULT_SOFTMAX_SCALE)
    if not isfinite(scale) or abs(scale) > 3.4028234663852886e38:
        raise ValueError("softmax_scale must be finite in float32")
    return Invocation(
        (*tensors, offsets),
        (
            OutputSpec((tokens, heads, 512), "bfloat16", query.device),
            OutputSpec((1, tokens, heads) if want_lse else (0,), "float32", query.device),
        ),
        {"return_softmax_lse": want_lse, "softmax_scale": scale},
        InferenceSpec(
            compute_dtype="bfloat16",
            accumulator_dtype="float32",
            attention_variant="mla",
            kv_cache_type="paged",
            sparse_format="token_sparse",
            causal=True,
            sliding_window=True,
            quantization=((1, kv_quant), (2, kv_quant)),
            auxiliary_outputs=("softmax_lse",) if want_lse else (),
        ),
    )


_CONTRACT = OperatorDefinition(
    name="mixed_quant_sparse_flash_mla",
    domain="glm_v5",
    model="glm_v5",
    op="glm_v5.mixed_quant_sparse_flash_mla",
    schema=(
        "(Tensor query, Tensor ori_kv, Tensor cmp_kv, Tensor ori_block_table, Tensor cmp_block_table, "
        "Tensor cmp_sparse_indices, Tensor ori_lengths, Tensor cmp_lengths, *, Tensor? cu_seqlens_q=None, "
        f"bool return_softmax_lse=False, float softmax_scale={DEFAULT_SOFTMAX_SCALE!r}) -> (Tensor, Tensor)"
    ),
    output_names=("attention_out", "softmax_lse"),
    infer=infer,
    description=(
        "Group-128 FP8 (Ascend950) / signed INT8 (Ascend910B, Ascend910C) sparse MLA "
        "for GLM V5 CSA with a 128-token original-KV window."
    ),
)

_dispatch = SparseAttention(_CONTRACT)


def mixed_quant_sparse_flash_mla(
    query,
    ori_kv,
    cmp_kv,
    ori_block_table,
    cmp_block_table,
    cmp_sparse_indices,
    ori_lengths,
    cmp_lengths,
    *,
    cu_seqlens_q=None,
    return_softmax_lse=False,
    softmax_scale=DEFAULT_SOFTMAX_SCALE,
    out=None,
    backend=None,
    kernel_id=None,
):
    tensors = (
        query,
        ori_kv,
        cmp_kv,
        ori_block_table,
        cmp_block_table,
        cmp_sparse_indices,
        ori_lengths,
        cmp_lengths,
        cu_seqlens_q,
    )
    attrs = dict(return_softmax_lse=return_softmax_lse, softmax_scale=softmax_scale)
    return _dispatch(tensors, attrs, out, backend, kernel_id)


OPERATOR = _dispatch.definition(mixed_quant_sparse_flash_mla)
