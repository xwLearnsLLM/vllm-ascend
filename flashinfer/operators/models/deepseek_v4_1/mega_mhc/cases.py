"""Independent CPU reference, deterministic samples and tolerances for deepseek_v4_1.mega_mhc.

The reference follows the formula of the layer with the constants that are passed to the operator
(CPU float64, exact device input values). The points at which the device rounds to BF16 (the new
residual, and the summed previous mix that the final norm consumes) are rounded here with
round-to-nearest-even as well, so that the reference differs from the device only by the order of
the FP32 operations.

The last two outputs are the reference of the FP8 output and of its scale factors, quantized from
the reference y as the device quantizes its y; the tests check the device outputs against the
device's own y with ``quantize_fp8``.
"""

MF = 24
STREAMS = 4
# Constants of the samples; they are passed to the operator as its attributes
CASE_CONSTANTS = dict(
    hc_norm_eps=2e-5,
    hc_pre_eps=3e-4,
    hc_post_scale=1.25,
    sinkhorn_eps=2e-6,
    sinkhorn_iters=20,
    rmsnorm_eps=7e-6,
)


def _bf16_rne(torch, value):
    """Round an FP64 tensor to BF16 with round-to-nearest-even; return FP64."""
    mantissa, exponent = torch.frexp(value)
    return torch.ldexp(torch.round(mantissa * 256.0) / 256.0, exponent)


def ceil_to_ue8m0(torch, value):
    """The smallest power of two that is not smaller than ``value``."""
    return torch.exp2(torch.ceil(torch.log2(value)))


def quantize_fp8(torch, y, layout="row"):
    """The FP8 quantization of the device: every 32 elements of a row share the scale
    2^ceil(log2(amax / 448)), with amax at least 1e-4; two adjacent scale exponents form one int16.

    ``y`` is the BF16 output. ``layout`` is ``"row"`` for ``[T, H / 64]``, or ``"col"`` for the view of
    that shape with the strides ``(1, 4 * ceil(T / 4))`` that the operator returns.
    """
    tokens, hidden = y.shape
    groups = y.float().reshape(tokens, hidden // 32, 32)
    scale = ceil_to_ue8m0(torch, groups.abs().amax(-1).clamp_min(1e-4) / 448.0)
    y_fp8 = (
        (groups.double() * scale.double().reciprocal().unsqueeze(-1))
        .float()
        .to(torch.float8_e4m3fn)
        .reshape(tokens, hidden)
    )
    # The exponent of the FP32 scale, as the device keeps it
    packed = (scale.contiguous().view(torch.int32) // 2**23).to(torch.uint8).view(torch.int16)
    if layout == "col":
        packed = column_major_storage(torch, packed)
    return y_fp8, packed


def quantize_fp4(torch, y, layout="row", dst_type_max=7.25):
    """aclnnDynamicMxQuantV3 scaleAlg=2 with a custom dstTypeMax: S = amax / dstTypeMax."""
    num_tokens, hidden = y.shape
    assert hidden % 128 == 0
    groups = y.float().reshape(num_tokens, hidden // 32, 32)
    amax = groups.abs().amax(-1)

    # S = amax * (1 / dstTypeMax), then RINT the scale exponent up when the mantissa is nonzero
    s = amax * (1.0 / dst_type_max)
    bits = s.contiguous().view(torch.int32)
    exponent = (bits // 2**23) % 256
    mantissa = bits % 2**23
    scale_byte = exponent + (mantissa != 0).int()
    scale_byte = torch.where(exponent == 0, torch.zeros_like(scale_byte), scale_byte)
    scale_byte = torch.where(exponent == 255, torch.full_like(scale_byte, 255), scale_byte)

    # inverse = 2^(127 - scale exponent); zero blocks use 0 and non-finite blocks keep NaN
    inverse_bits = (254 - scale_byte).clamp_min(0) * 2**23
    inverse = torch.where(amax == 0, torch.zeros_like(inverse_bits), inverse_bits).view(torch.float)
    inverse = torch.where(exponent == 255, torch.full_like(inverse, float('nan')), inverse)

    # BF16 multiply matches the kernel; ties round to even on the E2M1 grid
    scaled = y.reshape(num_tokens, hidden // 32, 32) * inverse.to(torch.bfloat16).unsqueeze(-1)
    ax = scaled.abs()
    code = torch.zeros_like(ax, dtype=torch.uint8)
    for boundary in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0):
        code += (ax > boundary).to(torch.uint8)
    code += ((ax == 0.75) | (ax == 1.75) | (ax == 3.5)).to(torch.uint8)
    code = code | (torch.signbit(scaled).to(torch.uint8) * 8)
    code = code.reshape(num_tokens, hidden // 2, 2)
    y_fp4 = (code[..., 0] | (code[..., 1] * 16)).view(torch.int8)
    # Two adjacent H32 exponent bytes form one H64 int16 scale word.
    packed_sf = scale_byte.to(torch.uint8).view(torch.int16)
    if layout == "col":
        packed_sf = column_major_storage(torch, packed_sf)
    return y_fp4, packed_sf


def column_major_storage(torch, words):
    """The column-major storage of ``y_gemm_sf`` in DeepGEMM-Ascend, as the view the operator returns:
    word ``[t, c]`` lies at offset ``t + c * 4 * ceil(T / 4)``; the other offsets are padding.
    """
    tokens, columns = words.shape
    stride = (tokens + 3) // 4 * 4
    stored = torch.zeros(stride * columns, dtype=torch.int16)
    offsets = torch.arange(tokens).unsqueeze(1) + torch.arange(columns).unsqueeze(0) * stride
    stored[offsets.flatten()] = words.flatten()
    return stored.as_strided((tokens, columns), (1, stride))


def golden(
    torch,
    x,
    residual,
    previous_mix,
    post_mix,
    comb_res_mix,
    fn,
    mix_scales,
    mix_bases,
    rmsnorm_weight,
    **constants,
):
    values = dict(CASE_CONSTANTS)
    values.update(constants)
    scales = torch.cat(
        (
            mix_scales[0].expand(STREAMS),
            mix_scales[1].expand(STREAMS),
            mix_scales[2].expand(STREAMS * STREAMS),
        )
    )
    pieces = []
    # The new residual of all tokens takes 4*H FP64 values per token; compute it in slices
    for start in range(0, x.shape[0], 512):
        stop = min(start + 512, x.shape[0])
        r = (
            torch.einsum(
                "tij,tih->tjh",
                comb_res_mix[start:stop].double(),
                residual[start:stop].double(),
            )
            + x[start:stop].double().unsqueeze(1) * post_mix[start:stop].double()
        )
        r = _bf16_rne(torch, r)
        u = (r * previous_mix[start:stop].double().unsqueeze(-1)).sum(1)
        u = _bf16_rne(torch, u)
        flat = r.flatten(1)
        logits = (flat @ fn.double().T) * torch.rsqrt(flat.square().mean(1) + values["hc_norm_eps"]).unsqueeze(1)
        logits = logits * scales + mix_bases.double()
        new_pre = logits[:, :STREAMS].sigmoid() + values["hc_pre_eps"]
        new_post = (logits[:, STREAMS : 2 * STREAMS].sigmoid() * values["hc_post_scale"]).unsqueeze(-1)
        new_comb = logits[:, 2 * STREAMS :].reshape(-1, STREAMS, STREAMS).softmax(-1) + values["sinkhorn_eps"]
        new_comb = new_comb / (new_comb.sum(-2, keepdim=True) + values["sinkhorn_eps"])
        for _ in range(values["sinkhorn_iters"] - 1):
            new_comb = new_comb / (new_comb.sum(-1, keepdim=True) + values["sinkhorn_eps"])
            new_comb = new_comb / (new_comb.sum(-2, keepdim=True) + values["sinkhorn_eps"])
        y = (
            u.double()
            * torch.rsqrt(u.double().square().mean(1) + values["rmsnorm_eps"]).unsqueeze(1)
            * rmsnorm_weight.double()
            * values.get("rmsnorm_scale", 1.0)
        ).bfloat16()
        y_fp8, y_sf = quantize_fp8(torch, y)
        pieces.append((r.bfloat16(), new_post, new_comb, y, new_pre, y_fp8, y_sf))
    outputs = tuple(torch.cat(column) for column in zip(*pieces))
    if values.get("y_sf_layout", "row") == "col":
        # The scale factors of every slice are laid out row by row; the column-major storage is
        # filled from all of them at once
        outputs = outputs[:6] + (column_major_storage(torch, outputs[6]),)
    return outputs


def sample(torch, torch_npu, *, t=96, h=5120, **constants):
    """Deterministic inputs of shape [t, h] and the reference outputs for the constants."""
    rng = torch.Generator().manual_seed(20261208 + t + h)
    x, residual, rmsnorm_weight = (
        torch.randn(shape, generator=rng).to(torch.bfloat16) for shape in ((t, h), (t, STREAMS, h), (h,))
    )
    previous_mix, post_mix, comb_res_mix = (
        torch.rand(shape, generator=rng) for shape in ((t, STREAMS), (t, STREAMS, 1), (t, STREAMS, STREAMS))
    )
    fn = torch.rand((MF, STREAMS * h), generator=rng) * 0.1 - 0.05
    mix_scales = torch.rand((3,), generator=rng) * 0.2 - 0.1
    mix_bases = torch.rand((MF,), generator=rng) * 0.2 - 0.1
    inputs = (
        x,
        residual,
        previous_mix,
        post_mix,
        comb_res_mix,
        fn,
        mix_scales,
        mix_bases,
        rmsnorm_weight,
    )
    expected = golden(torch, *inputs, **constants)
    npu_inputs = tuple(tensor.npu() for tensor in inputs)
    return npu_inputs, dict(constants), expected


# Token counts at which the host plan of the kernel changes its configuration: two lanes per
# split below 97 tokens, Norm/Quant blocks of several widths, M blocks of 16 and 32 rows, Mix on
# separate AIVs or on the tail AIVs, and the whole range of buffered coefficient blocks.
# h is one of the hidden sizes the kernel variants are compiled for: the multiples of 512 from
# 2048 to 7168. The cases at 5120 cover the token counts; one case per other hidden size covers
# the block widths that the plan chooses there. The last case passes a constant of the layer that
# differs from its default: one Sinkhorn iteration instead of twenty.
CASE_PARAMETERS = (
    dict(t=1, h=5120),
    dict(t=33, h=5120),
    dict(t=96, h=5120),
    dict(t=97, h=5120),
    dict(t=128, h=5120),
    dict(t=191, h=5120),
    dict(t=256, h=5120),
    dict(t=1024, h=5120),
    dict(t=3072, h=5120),
    dict(t=3073, h=5120),
    dict(t=1, h=7168),
    dict(t=97, h=2560),
    dict(t=128, h=4608),
    dict(t=512, h=3584),
    dict(t=1024, h=6656),
    dict(t=2048, h=3072),
    dict(t=2048, h=2048),
    dict(t=96, h=5120, sinkhorn_iters=1),
    dict(t=128, h=4096, rmsnorm_scale=1.25),
)

# One (atol, rtol) pair for each of the first five outputs: BF16 new_residual and y, FP32
# new_post_mix, new_comb_res_mix and new_previous_mix. The reference differs from the device by the
# order of the FP32 operations and by the BF16 rounding of intermediate sums. y_fp8 and y_sf are
# compared exactly against the quantization of the device's own y by the tests of the operator.
TOLERANCES = ((0.02, 0.01),) * 5
