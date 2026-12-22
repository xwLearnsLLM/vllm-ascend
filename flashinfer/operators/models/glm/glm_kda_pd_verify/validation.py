"""GLM ordinary PD Verify after the model's input-projection communication."""

import math
import struct


def _validate_strided_cache(tensor, name):
    """Validate outer-non-contiguous cache view (unit last stride, non-overlapping)."""
    strides = tensor.stride()
    shape = tensor.shape
    if not strides or strides[-1] != 1:
        raise ValueError(f"{name} requires unit stride on its last dimension")
    if any(s < 0 for s in strides):
        raise ValueError(f"{name} requires nonnegative strides")
    if tensor.storage_offset() < 0:
        raise ValueError(f"{name} requires a nonnegative storage_offset")
    if tensor.numel() == 0:
        return 0
    axes = []
    for size, stride in zip(shape, strides):
        if size <= 1:
            continue
        if stride <= 0:
            raise ValueError(f"{name} requires positive strides on non-singleton dimensions")
        axes.append((stride, size - 1))
    axes.sort()
    max_elems = (2**63 - 1) // tensor.element_size()
    occupied = 1
    for stride, steps in axes:
        if stride < occupied:
            raise ValueError(f"{name} view has internally overlapping elements")
        if stride > (max_elems - occupied) // steps:
            raise ValueError(f"{name} span exceeds the signed address range")
        occupied += steps * stride
    return occupied


def validate(
    qkv,
    g1,
    beta,
    g2,
    conv_weights,
    conv_history,
    a_log,
    dt_bias,
    norm_weight,
    checkpoint,
    query_start_loc,
    state_indices,
    conv_num_accepted,
    correction,
    key_gate,
    decay_cache,
    normalized_key_cache,
    *,
    lower_bound=-5.0,
    norm_eps=1e-6,
    storage=False,
):
    """Validate static metadata without synchronizing or reading device values."""
    import torch

    if qkv.ndim != 2 or qkv.shape[1] != 24576:
        raise ValueError("expected post-projection qkv [C,24576]")
    c = qkv.size(0)
    if state_indices.ndim != 1 or correction.ndim != 4 or checkpoint.ndim != 4:
        raise ValueError("expected page IDs [B], records [R,N,S,D] and checkpoint [P,N,V,K]")
    b, r, p = state_indices.numel(), correction.size(0), checkpoint.size(0)
    bf, fp, i32 = torch.bfloat16, torch.float32, torch.int32

    def check(x, shape, dtype, contiguous=True):
        if x.shape != shape or x.dtype != dtype or x.device != qkv.device:
            raise ValueError(f"expected {shape} {dtype} on {qkv.device}")
        if contiguous and not x.is_contiguous():
            raise ValueError(f"expected a contiguous {shape} tensor")

    check(qkv, (c, 24576), bf)
    check(g1, (1, c, 64, 128), bf)
    check(beta, (1, c, 64), bf)
    check(g2, (c, 64, 128), bf)
    check(conv_weights, (4, 24576), bf)
    check(conv_history, (p, 8, 24576), bf, False)
    check(checkpoint, (p, 64, 128, 128), bf, False)
    check(a_log, (64,), fp)
    check(dt_bias, (8192,), fp)
    if norm_weight.dtype not in (bf, fp):
        raise ValueError("norm_weight requires BF16 or FP32")
    check(norm_weight, (128,), norm_weight.dtype)
    check(query_start_loc, (b + 1,), i32)
    check(state_indices, (b,), i32, False)
    check(conv_num_accepted, (b,), i32)
    check(correction, (r, 64, 6, 128), fp, False)
    check(key_gate, (r, 64, 6, 256), bf, False)
    check(decay_cache, correction.shape, bf, False)
    check(normalized_key_cache, correction.shape, bf, False)
    if (
        type(lower_bound) not in (int, float)
        or type(norm_eps) not in (int, float)
        or not math.isfinite(lower_bound)
        or not -5 <= lower_bound < 0
        or not math.isfinite(norm_eps)
        or norm_eps <= 0
    ):
        raise ValueError("invalid gate/normalization attributes: lower_bound must be in [-5, 0) and norm_eps > 0")
    if p < 1 or r < b:
        raise ValueError("invalid page or record capacity")

    for name, cache in (
        ("conv_history", conv_history),
        ("checkpoint", checkpoint),
        ("correction", correction),
        ("key_gate", key_gate),
        ("decay_cache", decay_cache),
        ("normalized_key_cache", normalized_key_cache),
    ):
        _validate_strided_cache(cache, name)
    if not (128 <= checkpoint.stride(2) <= 65535):
        raise ValueError("checkpoint V-dimension stride must be in [128, 65535] for CATLASS ND2NZ transfer")

    max_i32 = 2**31 - 1
    if c > max_i32 // 128 or b > max_i32 // 64 or p > max_i32 or r > max_i32:
        raise ValueError("capacity, batch, pages, or records exceed signed INT32 device range")
    if state_indices.stride(0) < 1:
        raise ValueError("state_indices must have a positive stride")
    try:
        device_lower = struct.unpack("f", struct.pack("f", lower_bound))[0]
        device_eps = struct.unpack("f", struct.pack("f", norm_eps))[0]
    except OverflowError as error:
        raise ValueError("lower_bound and norm_eps must be finite FP32 values") from error
    if not math.isfinite(device_lower) or not -5.0 <= device_lower < 0.0:
        raise ValueError("lower_bound must remain in [-5, 0) in FP32")
    if not math.isfinite(device_eps) or device_eps <= 0:
        raise ValueError("norm_eps must be a positive finite FP32 value")

    tensors = (
        qkv,
        g1,
        beta,
        g2,
        conv_weights,
        conv_history,
        a_log,
        dt_bias,
        norm_weight,
        checkpoint,
        query_start_loc,
        state_indices,
        conv_num_accepted,
        correction,
        key_gate,
        decay_cache,
        normalized_key_cache,
    )
    spans = []
    for tensor in tensors:
        span = 1 + sum((n - 1) * stride for n, stride in zip(tensor.shape, tensor.stride())) if tensor.numel() else 0
        if span < 0 or span > (2**63 - 1) // tensor.element_size():
            raise ValueError("tensor span exceeds the signed address range")
        if storage:
            if (
                tensor.storage_offset() < 0
                or tensor.storage_offset() + span > tensor.untyped_storage().nbytes() // tensor.element_size()
            ):
                raise ValueError("tensor view exceeds its storage allocation")
            start = tensor.data_ptr()
            spans.append((start, start + span * tensor.element_size()))
    if storage:
        import torch_npu

        if qkv.device.type != "npu":
            raise ValueError("glm_kda_pd_verify requires NPU tensors")
        if any(int(torch_npu.get_npu_format(t)) not in (0, 1, 2, 30) for t in tensors):
            raise ValueError("Verify requires dense base storage, not a fractal format")
        # Input mutation aliases are distinct by contract; the generic adapter
        # only rejects overlap with the fresh output, so check mutable inputs here.
        for i in (5, 13, 14, 15, 16):
            for j in range(len(tensors)):
                if i != j and spans[i][0] < spans[j][1] and spans[j][0] < spans[i][1]:
                    raise ValueError("mutable history and records must not overlap any other input")
    return c, b
