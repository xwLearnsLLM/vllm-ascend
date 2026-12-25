"""Public contract for paged quantized sparse MLA attention."""

from math import isfinite

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.operators.models.glm_v5._attention_dispatch import SparseAttention
from flashinfer.operators.models.glm_v5._kv_layout import has_contiguous_pages
from flashinfer.runtime import InferenceSpec, QuantSpec

DEFAULT_SCALE = 576**-0.5
KV_DTYPES = ("uint8", "float8_e4m3fn")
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


def _dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def infer(arguments, layouts):
    q, kv, indices, table, lengths = (
        arguments[name] for name in ("query", "kv", "sparse_indices", "block_table", "kv_lengths")
    )
    offsets, topk, sinks = (arguments.get(name) for name in ("cu_seqlens_q", "topk_lengths", "sinks"))
    if q.ndim != 3 or tuple(q.shape[1:]) != (64, 576) or _dtype(q) != "bfloat16":
        raise ValueError("query must be BF16 [T,64,576]")
    if (
        kv.ndim != 4
        or tuple(kv.shape[1:]) != (128, 1, 656)
        or not 0 < kv.shape[0] < (1 << 25)
        or _dtype(kv) not in KV_DTYPES
    ):
        raise ValueError("kv must be uint8 or FP8 E4M3FN [pages,128,1,656]")
    if table.ndim != 2 or table.shape[0] < 1 or not 1 <= table.shape[1] <= 8192 or _dtype(table) != "int32":
        raise ValueError("block_table must be int32 [B,W] with 1 <= W <= 8192")
    tokens, batch = q.shape[0], table.shape[0]
    if max(tokens, batch) >= 2**31:
        raise ValueError("B and T must fit in int32")
    if tuple(indices.shape) not in ((tokens, 2048), (tokens, 1, 2048)) or _dtype(indices) != "int32":
        raise ValueError("sparse_indices must be int32 [T,2048] or [T,1,2048]")
    if tuple(lengths.shape) != (batch,) or _dtype(lengths) != "int32":
        raise ValueError("kv_lengths must be int32 [B]")
    if offsets is None:
        if tokens == 0 or tokens % batch:
            raise ValueError("uniform query lengths require positive T divisible by B or supply cu_seqlens_q")
    elif tuple(offsets.shape) != (batch + 1,) or _dtype(offsets) != "int32":
        raise ValueError("cu_seqlens_q must be int32 [B+1], including the initial zero")
    if topk is not None and (tuple(topk.shape) not in ((tokens,), (tokens, 1)) or _dtype(topk) != "int32"):
        raise ValueError("topk_lengths must be int32 [T] or [T,1]")
    if sinks is not None and (tuple(sinks.shape) != (64,) or _dtype(sinks) != "float32"):
        raise ValueError("sinks must be float32 [64]")
    inputs = (q, kv, indices, table, lengths, offsets, topk, sinks)
    if any(t.requires_grad for t in inputs if t is not None):
        raise ValueError("quant_sparse_flash_attention is inference-only")
    if not has_contiguous_pages(kv):
        raise ValueError("kv must have contiguous, non-overlapping pages")
    if any(t.device != q.device for t in inputs if t is not None):
        raise ValueError("all QSFA tensors must be on the same device")
    if any(not t.is_contiguous() for t in (q, *inputs[2:]) if t is not None):
        raise ValueError("all QSFA inputs except kv must be contiguous")
    mask = arguments.get("sparse_mode", 3)
    if mask not in (0, 3):
        raise ValueError("sparse_mode must be 0 (full) or 3 (bottom-right causal)")
    scale = arguments.get("softmax_scale", DEFAULT_SCALE)
    if not isfinite(scale) or abs(scale) > 3.4028234663852886e38:
        raise ValueError("softmax_scale must be finite in float32")
    lse = arguments.get("return_softmax_lse", False)
    return Invocation(
        inputs,
        (
            OutputSpec((tokens, 64, 512), "bfloat16", q.device),
            OutputSpec((1, tokens, 64) if lse else (0,), "float32", q.device),
        ),
        {"softmax_scale": scale, "sparse_mode": mask, "return_softmax_lse": lse},
        InferenceSpec(
            compute_dtype="bfloat16",
            accumulator_dtype="float32",
            attention_variant="mla",
            kv_cache_type="paged",
            sparse_format="token_sparse",
            causal=(mask == 3),
            quantization=((1, KV_QUANTIZATION),),
            auxiliary_outputs=("softmax_lse",) if lse else (),
        ),
    )


_CONTRACT = OperatorDefinition(
    name="quant_sparse_flash_attention",
    domain="glm_v5",
    model="glm_v5",
    op="glm_v5.quant_sparse_flash_attention",
    schema=(
        "(Tensor query, Tensor kv, Tensor sparse_indices, Tensor block_table, Tensor kv_lengths, *, "
        "Tensor? cu_seqlens_q=None, Tensor? topk_lengths=None, Tensor? sinks=None, "
        f"float softmax_scale={DEFAULT_SCALE!r}, int sparse_mode=3, bool return_softmax_lse=False) -> (Tensor, Tensor)"
    ),
    output_names=("attention_out", "softmax_lse"),
    infer=infer,
    description="TND BF16 MLA with paged per-token FP8 KV and inline FP32 scales on Ascend950.",
)

_dispatch = SparseAttention(_CONTRACT)


def quant_sparse_flash_attention(
    query,
    kv,
    sparse_indices,
    block_table,
    kv_lengths,
    *,
    cu_seqlens_q=None,
    topk_lengths=None,
    sinks=None,
    softmax_scale=DEFAULT_SCALE,
    sparse_mode=3,
    return_softmax_lse=False,
    out=None,
    backend=None,
    kernel_id=None,
):
    tensors = (query, kv, sparse_indices, block_table, kv_lengths, cu_seqlens_q, topk_lengths, sinks)
    attrs = dict(softmax_scale=softmax_scale, sparse_mode=sparse_mode, return_softmax_lse=return_softmax_lse)
    return _dispatch(tensors, attrs, out, backend, kernel_id)


OPERATOR = _dispatch.definition(quant_sparse_flash_attention)
