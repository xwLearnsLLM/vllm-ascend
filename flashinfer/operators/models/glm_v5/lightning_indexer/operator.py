"""Dense LightningIndexer, returning full-visible or causal TopK key indices."""

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

_INFERENCE_SPECS = {
    (dtype, causal, rv): InferenceSpec(
        compute_dtype=dtype,
        accumulator_dtype="float32",
        causal=causal,
        auxiliary_outputs=("sparse_values",) if rv else (),
    )
    for dtype in ("float16", "bfloat16")
    for causal in (False, True)
    for rv in (False, True)
}
_DTYPE_CACHE = {"float16": "float16", "bfloat16": "bfloat16"}


def _dtype_name(dtype_obj):
    cached = _DTYPE_CACHE.get(dtype_obj)
    if cached is not None:
        return cached
    name = str(dtype_obj).removeprefix("torch.")
    if name in ("float16", "bfloat16"):
        _DTYPE_CACHE[dtype_obj] = name
    return name


def _is_fake_or_meta(tensor):
    device = getattr(tensor, "device", None)
    if getattr(device, "type", None) == "meta":
        return True
    try:
        from torch._subclasses.fake_tensor import FakeTensor
    except ImportError:
        return False
    return isinstance(tensor, FakeTensor)


def _validate_length_tensor(tensor, name):
    if not hasattr(tensor, "shape") or not hasattr(tensor, "dtype"):
        raise ValueError(f"{name} must be a 1D int32 Tensor")
    if len(tensor.shape) != 1 or tensor.shape[0] < 1 or str(tensor.dtype).removeprefix("torch.") != "int32":
        raise ValueError(f"{name} must be a non-empty 1D int32 Tensor")


def _read_int_tuple(tensor):
    if hasattr(tensor, "detach"):
        tensor = tensor.detach()
    device = getattr(tensor, "device", None)
    if hasattr(tensor, "cpu") and getattr(device, "type", None) != "cpu":
        tensor = tensor.cpu()
    return tuple(int(v) for v in tensor.tolist())


def _is_row_major_layout(tensor, layout):
    if layout in ("ND", "strided"):
        return True
    # TorchNPU labels freshly allocated 4D tensors (e.g. torch.randn or .contiguous())
    # as ACL_FORMAT_NCHW (0), whose physical storage is identical to dense row-major ND.
    if (
        layout == "unknown"
        and len(getattr(tensor, "shape", ())) == 4
        and getattr(getattr(tensor, "device", None), "type", None) in ("npu", "privateuseone")
    ):
        try:
            import torch_npu
        except ImportError:
            return False
        return int(torch_npu.get_npu_format(tensor)) == 0
    return False


def _validate_prefix_sums(ends, total, name):
    prev = 0
    for val in ends:
        if val < prev:
            raise ValueError(f"{name} must be non-decreasing non-negative prefix sums")
        prev = val
    if ends[-1] != total:
        raise ValueError("TND cumulative lengths must cover T1 and T2 with equal batch counts")


def infer(arguments, layouts):
    q = arguments["query"]
    k = arguments["key"]
    w = arguments["weights"]
    layout = arguments["layout"]
    if layout not in ("BSND", "TND"):
        raise ValueError("supported layouts are BSND and TND")
    q_shape = q.shape
    k_shape = k.shape
    expected_rank = 4 if layout == "BSND" else 3
    if len(q_shape) != expected_rank or len(k_shape) != expected_rank:
        raise ValueError(f"{layout} requires {expected_rank}D query and key tensors")
    if layout == "BSND" and (q_shape[0] < 1 or q_shape[0] != k_shape[0]):
        raise ValueError("BSND requires matching positive batch size")

    s1, s2 = q_shape[-3], k_shape[-3]
    if s1 < 1 or s2 < 1:
        raise ValueError("query and key sequence lengths must be positive")

    n_head, head_dim = q_shape[-2], q_shape[-1]
    k_head, k_dim = k_shape[-2], k_shape[-1]
    if not (1 <= n_head <= 128):
        raise ValueError("query head count N1 must be in [1, 128]")
    if k_head != 1:
        raise ValueError("key head count N2 must be 1")
    if k_dim != head_dim or not (16 <= head_dim <= 256 and head_dim % 16 == 0):
        raise ValueError("head_dim D must be a multiple of 16 in [16, 256] and match between query and key")
    if w.shape != q_shape[:-1]:
        raise ValueError("weights shape must match query[:-1]")

    q_dtype = q.dtype
    dtype = _dtype_name(q_dtype)
    q_dev = q.device
    if (
        dtype not in ("float16", "bfloat16")
        or k.dtype != q_dtype
        or w.dtype != q_dtype
        or k.device != q_dev
        or w.device != q_dev
    ):
        raise ValueError("query, key and weights must share device and FP16/BF16 dtype")

    topk_length = arguments["topk_length"]
    if type(topk_length) is not int or not (1 <= topk_length <= 8192):
        raise ValueError("topk_length must be an int in [1, 8192]")

    sparse_mode = arguments["sparse_mode"]
    if type(sparse_mode) is not int or sparse_mode not in (0, 1):
        raise ValueError(
            "this implementation supports sparse_mode=0 (full-visible) and sparse_mode=1 (right-aligned causal)"
        )
    return_value = arguments["return_value"]
    if type(return_value) is not bool:
        raise ValueError("return_value must be bool")
    if layouts:
        for name, value in layouts.items():
            if value not in ("ND", "strided") and not _is_row_major_layout(arguments.get(name), value):
                raise ValueError("LightningIndexer requires ND storage")

    q_ends_t = arguments.get("actual_seq_lengths_query")
    k_ends_t = arguments.get("actual_seq_lengths_key")
    attributes = {"topk_length": topk_length, "return_value": return_value, "sparse_mode": sparse_mode}
    if layout == "BSND":
        if q_ends_t is not None or k_ends_t is not None:
            raise ValueError("BSND does not currently support actual_seq_lengths_query/actual_seq_lengths_key")
    elif q_ends_t is not None or k_ends_t is not None:
        if q_ends_t is None or k_ends_t is None:
            raise ValueError("TND requires both cumulative length tensors when either is supplied")
        _validate_length_tensor(q_ends_t, "actual_seq_lengths_query")
        _validate_length_tensor(k_ends_t, "actual_seq_lengths_key")
        if q_ends_t.shape[0] != k_ends_t.shape[0]:
            raise ValueError("TND cumulative lengths must cover T1 and T2 with equal batch counts")
        if not (_is_fake_or_meta(q_ends_t) or _is_fake_or_meta(k_ends_t)):
            q_ends = _read_int_tuple(q_ends_t)
            k_ends = _read_int_tuple(k_ends_t)
            _validate_prefix_sums(q_ends, s1, "actual_seq_lengths_query")
            _validate_prefix_sums(k_ends, s2, "actual_seq_lengths_key")
            attributes["actual_seq_lengths_query"] = q_ends
            attributes["actual_seq_lengths_key"] = k_ends

    out_shape = (*q_shape[:-2], 1, topk_length)
    values_shape = out_shape if return_value else (0,)
    # Disabled sparse_values keeps its output slot and collapses to a rank-1
    # empty tensor, matching how this repository reports optional outputs.
    return Invocation(
        (q, k, w),
        (
            OutputSpec(out_shape, "int32", q_dev),
            OutputSpec(values_shape, dtype, q_dev),
        ),
        attributes,
        _INFERENCE_SPECS[(dtype, sparse_mode == 1, return_value)],
    )


OPERATOR = OperatorDefinition(
    name="lightning_indexer",
    domain="glm_v5",
    model="glm_v5",
    op="glm_v5.lightning_indexer",
    schema=(
        "(Tensor query, Tensor key, Tensor weights, *, "
        "Tensor? actual_seq_lengths_query=None, Tensor? actual_seq_lengths_key=None, "
        "str layout='BSND', int topk_length=2048, int sparse_mode=1, "
        "bool return_value=False) -> (Tensor, Tensor)"
    ),
    output_names=("sparse_indices", "sparse_values"),
    infer=infer,
    # TND prefix sums become Python runner attributes. Read them on every call.
    fastpath_guard=lambda args: args["actual_seq_lengths_query"] is None and args["actual_seq_lengths_key"] is None,
    description=(
        "Full-visible (sparse_mode=0) or right-aligned causal (sparse_mode=1) TopK of the "
        "head-weighted sum of ReLU(QK). "
        "Supports Ascend950PR and Ascend950DT with arbitrary positive B/S1/S2/T1/T2, "
        "N1 in [1, 128], N2=1, head_dim D multiple of 16 in [16, 256], topk_length in [1, 8192], "
        "contiguous and non-contiguous ND inputs in BSND and packed TND. "
        "Returns (sparse_indices, sparse_values) where sparse_indices holds unordered "
        "sequence-relative key indices with -1 for missing slots, and sparse_values holds "
        "the aligned TopK scores (-inf for missing slots) when return_value=True or an "
        "empty tensor when return_value=False."
    ),
)
