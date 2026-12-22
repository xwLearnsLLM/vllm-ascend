"""Public contract for unified MXFP8 Quantized Lightning Indexer."""

import operator

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

OP = "attention.quant_lightning_indexer"
HEADS = 32
DIM = 128
PAGE = 128
TOPK = 2048
MAX_DCP_KV_LEN = 131200
MAX_FUSED_KV_LEN = 4_194_304
FP8 = "float8_e4m3fn"
E8M0 = "float8_e8m0fnu"


def _dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def _check_query_scale(tensor, tokens):
    if _dtype(tensor) != E8M0 or not tensor.is_contiguous():
        raise ValueError("query_scale must be contiguous float8_e8m0fnu")
    expected = (tokens, HEADS, 2, 2)
    if tuple(tensor.shape) != expected:
        raise ValueError(f"query_scale must have shape {expected}, got {tuple(tensor.shape)}")


def _check_key_and_scale(key, key_scale):
    if _dtype(key) != FP8:
        raise ValueError("key must have dtype float8_e4m3fn")
    if key.ndim != 4 or key.shape[1:] != (PAGE, 1, DIM):
        raise ValueError("key must have shape [P, 128, 1, 128]")
    if key.stride(1) != DIM or key.stride(3) != 1:
        raise ValueError("key must be contiguous within each 128-token page")
    pages = key.shape[0]
    if pages < 1:
        raise ValueError("key must have at least 1 page")
    if key.stride(0) < PAGE * DIM or key.stride(0) % 4 != 0:
        raise ValueError("key stride(0) must be >= 16384 and divisible by 4")

    if _dtype(key_scale) != E8M0:
        raise ValueError("key_scale must have dtype float8_e8m0fnu")
    expected_ks = (pages, PAGE, 1, 2, 2)
    if tuple(key_scale.shape) != expected_ks:
        raise ValueError(f"key_scale must have shape {expected_ks}, got {tuple(key_scale.shape)}")
    if key_scale.stride(1) != 4 or key_scale.stride(3) != 2 or key_scale.stride(4) != 1:
        raise ValueError("key_scale must be contiguous within each 128-token page")
    if key_scale.stride(0) < PAGE * 4 or key_scale.stride(0) % 4 != 0:
        raise ValueError("key_scale stride(0) must be >= 512 and divisible by 4")


def infer(arguments, layouts):
    query = arguments["query"]
    key = arguments["key"]
    weights = arguments["weights"]
    query_scale = arguments["query_scale"]
    key_scale = arguments["key_scale"]
    cu_seqlens_q = arguments["cu_seqlens_q"]
    seqused_k = arguments["seqused_k"]
    block_table = arguments["block_table"]
    causal_global = arguments["causal_seqlens_kv_global"]

    if _dtype(query) != FP8 or not query.is_contiguous():
        raise ValueError("query must be contiguous float8_e4m3fn")
    if query.ndim != 3 or query.shape[1:] != (HEADS, DIM):
        raise ValueError("query must have shape [T, 32, 128]")
    tokens = query.shape[0]
    if tokens < 1:
        raise ValueError("query must have T >= 1")

    _check_key_and_scale(key, key_scale)
    _check_query_scale(query_scale, tokens)

    if _dtype(weights) not in ("float32", "bfloat16"):
        raise ValueError("weights must have dtype float32 or bfloat16")
    if weights.ndim != 2 or tuple(weights.shape) != (tokens, HEADS) or weights.stride(1) != 1:
        raise ValueError("weights must have shape [T, 32] with stride(1) == 1")

    if block_table.ndim != 2 or _dtype(block_table) != "int32" or not block_table.is_contiguous():
        raise ValueError("block_table must be contiguous int32 with shape [B, pages]")
    batches, table_pages = block_table.shape
    if batches < 1 or table_pages < 1:
        raise ValueError("block_table must have B >= 1 and pages >= 1")

    if (
        cu_seqlens_q.ndim != 1
        or _dtype(cu_seqlens_q) != "int32"
        or not cu_seqlens_q.is_contiguous()
        or cu_seqlens_q.shape[0] != batches + 1
    ):
        raise ValueError("cu_seqlens_q must be contiguous int32 with shape [B + 1]")
    if (
        seqused_k.ndim != 1
        or _dtype(seqused_k) != "int32"
        or not seqused_k.is_contiguous()
        or seqused_k.shape[0] != batches
    ):
        raise ValueError("seqused_k must be contiguous int32 with shape [B]")

    tensors = [query, key, weights, query_scale, key_scale, cu_seqlens_q, seqused_k, block_table]
    if causal_global is not None:
        if (
            causal_global.ndim != 1
            or _dtype(causal_global) != "int32"
            or not causal_global.is_contiguous()
            or causal_global.shape[0] != batches
        ):
            raise ValueError("causal_seqlens_kv_global must be contiguous int32 with shape [B]")
        tensors.append(causal_global)

    device = str(query.device)
    if any(str(t.device) != device for t in tensors):
        raise ValueError("all tensor inputs must reside on the same device")

    topk = operator.index(arguments["topk"])
    if topk != TOPK:
        raise ValueError("topk must be 2048")

    max_kv_len = arguments["max_kv_len"]
    if max_kv_len is not None and operator.index(max_kv_len) < 1:
        raise ValueError("max_kv_len must be >= 1 when specified")

    is_dcp = causal_global is not None
    if is_dcp:
        if not 1 <= tokens <= 256 or not 1 <= batches <= 64:
            raise ValueError("DCP mode requires 1 <= T <= 256 and 1 <= B <= 64")
        if table_pages > 8256:
            raise ValueError("DCP mode requires block_table pages <= 8256")
        world = operator.index(arguments["cp_world"])
        rank = operator.index(arguments["cp_rank"])
        interleave = operator.index(arguments["cp_kv_cache_interleave_size"])
        if world < 1 or not 0 <= rank < world or interleave < 1 or world * interleave > 2**31 - 1:
            raise ValueError("invalid cp_world, cp_rank, or cp_kv_cache_interleave_size")
    else:
        if not 1 <= tokens <= 4096 or not 1 <= batches <= 256:
            raise ValueError("non-DCP mode requires 1 <= T <= 4096 and 1 <= B <= 256")
        cap = table_pages * PAGE
        if max_kv_len is not None:
            cap = min(cap, ((operator.index(max_kv_len) + PAGE - 1) // PAGE) * PAGE)
        if cap > MAX_FUSED_KV_LEN:
            raise ValueError(f"effective KV capacity {cap} exceeds maximum {MAX_FUSED_KV_LEN}")

    if layouts is not None and any(layout == "NZ" for layout in layouts.values()):
        raise ValueError("quant_lightning_indexer requires ND physical layouts")

    input_names = (
        "query",
        "key",
        "weights",
        "query_scale",
        "key_scale",
        "cu_seqlens_q",
        "seqused_k",
        "block_table",
        "causal_seqlens_kv_global",
    )
    attr_names = (
        "cp_world",
        "cp_rank",
        "cp_kv_cache_interleave_size",
        "topk",
        "max_kv_len",
    )
    indices_spec = OutputSpec((tokens, 1, TOPK), "int32", query.device)
    scores_spec = OutputSpec((tokens, 1, TOPK) if is_dcp else (0,), "bfloat16", query.device)
    return Invocation(
        tuple(arguments[name] for name in input_names),
        (indices_spec, scores_spec),
        {name: arguments[name] for name in attr_names},
        InferenceSpec(compute_dtype="float8_e4m3fn", accumulator_dtype="float32"),
    )


OPERATOR = OperatorDefinition(
    name="quant_lightning_indexer",
    domain="attention",
    op=OP,
    schema=(
        "("
        "Tensor query, Tensor key, Tensor weights, Tensor query_scale, Tensor key_scale, "
        "Tensor cu_seqlens_q, Tensor seqused_k, Tensor block_table, *, "
        "Tensor? causal_seqlens_kv_global=None, int cp_world=1, int cp_rank=0, "
        "int cp_kv_cache_interleave_size=128, int topk=2048, int? max_kv_len=None) -> (Tensor, Tensor)"
    ),
    infer=infer,
    output_names=("indices", "scores"),
    description=(
        "Unified MXFP8 quantized lightning indexer for paged KV caches (PA128) supporting non-DCP and DCP modes."
    ),
)
