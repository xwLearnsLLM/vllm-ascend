"""Independent CPU oracle and deterministic cases for DeepSeek MLA prolog 950.

The operator is fixed to the DeepSeek V4.1 dimensions: H=5120, R=1280, N=64,
D=512 and Dr=64.  The oracle models the MXFP8 dequantization, FP32 projection
accumulation with BF16 materialization, RMSNorm, MXFP8 QR quantization with the
kernel's exponent rounding, interleaved tail RoPE and the packed KV row.  All
arithmetic is on CPU and never calls the device kernel.
"""

TOLERANCES = ((0.02, 0.01), (0.02, 0.01), (0, 0))

CASE_PARAMETERS = (
    {"tokens": 32},
    {"tokens": 129},
    {"tokens": 257},
)

HIDDEN = 5120
Q_LORA = 1280
KV_LORA = 512
Q_HEADS = 64
HEAD_DIM = 512
ROPE_DIM = 64
Q_B_OUT = 32768
KV_CACHE_ROW_BYTES = 528


def _dequantize(torch, value, scale):
    groups = value.float().unflatten(-1, (-1, 32))
    factors = torch.exp2(
        scale.contiguous().view(torch.uint8).reshape(*value.shape[:-1], value.shape[-1] // 32).float() - 127.0
    )
    return (groups * factors.unsqueeze(-1)).flatten(-2)


def _quantize_mxfp8(torch, values):
    """Return (E4M3 payload, E8M0 exponent bytes) using the kernel's group rule."""
    groups = values.float().unflatten(-1, (-1, 32))
    peak = groups.abs().amax(dim=-1)
    ratio = torch.clamp(peak, min=1e-4) * (1.0 / 448.0)
    exponent = (ratio.contiguous().view(torch.int32) + 0x7FFFFF) >> 23
    inv_scale = ((254 - exponent) << 23).view(torch.float32)
    payload = (groups * inv_scale.unsqueeze(-1)).clamp(-448.0, 448.0).flatten(-2).to(torch.float8_e4m3fn)
    return payload, exponent.to(torch.uint8)


def _rms_norm(torch, values_bf16, weight_bf16, eps):
    values = values_bf16.float()
    inv_rms = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)
    return (values * inv_rms) * weight_bf16.float()


def _rotate(torch, values, sin, cos):
    even, odd = values[..., 0::2], values[..., 1::2]
    sin_even, sin_odd = sin[..., 0::2], sin[..., 1::2]
    cos_even, cos_odd = cos[..., 0::2], cos[..., 1::2]
    return torch.stack((even * cos_even - odd * sin_even, odd * cos_odd + even * sin_odd), dim=-1).flatten(-2)


def _reference(
    torch,
    x,
    descale_x,
    wqa,
    wqb,
    wkv,
    descale_wqa,
    descale_wqb,
    descale_wkv,
    norm_weight_qr,
    norm_weight_kv,
    rope_sin,
    rope_cos,
    cache_index,
    kv_cache,
    *,
    norm_eps=1e-6,
):
    tokens = x.shape[0]
    xd = _dequantize(torch, x, descale_x)
    qa = (xd @ _dequantize(torch, wqa, descale_wqa).T).bfloat16()
    kv = (xd @ _dequantize(torch, wkv, descale_wkv).T).bfloat16()

    qr_out = _rms_norm(torch, qa, norm_weight_qr, norm_eps).bfloat16()
    qr_fp8, qr_exponent = _quantize_mxfp8(torch, qr_out.float())
    q_out = (
        _dequantize(torch, qr_fp8, qr_exponent.contiguous().view(torch.float8_e8m0fnu))
        @ _dequantize(torch, wqb, descale_wqb).T
    ).bfloat16()
    q_out = q_out.view(tokens, Q_HEADS, HEAD_DIM)

    sin = rope_sin.float().reshape(tokens, ROPE_DIM)
    cos = rope_cos.float().reshape(tokens, ROPE_DIM)
    q_tail = _rotate(
        torch, q_out[..., -ROPE_DIM:].float(), sin.reshape(tokens, 1, ROPE_DIM), cos.reshape(tokens, 1, ROPE_DIM)
    ).bfloat16()
    q_out = torch.cat((q_out[..., :-ROPE_DIM], q_tail), dim=-1)

    kv_norm = _rms_norm(torch, kv, norm_weight_kv, norm_eps).bfloat16().float()
    kv_tail = _rotate(torch, kv_norm[..., -ROPE_DIM:], sin, cos).bfloat16().float()
    kv_rotated = torch.cat((kv_norm[..., :-ROPE_DIM], kv_tail), dim=-1)
    kv_payload, kv_exponent = _quantize_mxfp8(torch, kv_rotated)
    kv_rows = torch.cat((kv_payload.view(torch.uint8), kv_exponent), dim=-1)

    updated = kv_cache.clone()
    flat = updated.view(torch.uint8).view(-1, KV_CACHE_ROW_BYTES)
    slots = cache_index.long()
    valid = (slots >= 0) & (slots < flat.shape[0])
    flat[slots[valid]] = kv_rows[valid]

    descale_qr_out = qr_exponent.contiguous().view(torch.float8_e8m0fnu)
    return q_out.contiguous(), qr_out.contiguous(), descale_qr_out, updated


def golden(
    torch,
    x,
    descale_x,
    wqa,
    wqb,
    wkv,
    descale_wqa,
    descale_wqb,
    descale_wkv,
    norm_weight_qr,
    norm_weight_kv,
    rope_sin,
    rope_cos,
    cache_index,
    kv_cache,
    *,
    norm_eps=1e-6,
):
    q_out, qr_out, descale_qr_out, _ = _reference(
        torch,
        x,
        descale_x,
        wqa,
        wqb,
        wkv,
        descale_wqa,
        descale_wqb,
        descale_wkv,
        norm_weight_qr,
        norm_weight_kv,
        rope_sin,
        rope_cos,
        cache_index,
        kv_cache,
        norm_eps=norm_eps,
    )
    return q_out, qr_out, descale_qr_out


def golden_cache(
    torch,
    x,
    descale_x,
    wqa,
    wqb,
    wkv,
    descale_wqa,
    descale_wqb,
    descale_wkv,
    norm_weight_qr,
    norm_weight_kv,
    rope_sin,
    rope_cos,
    cache_index,
    kv_cache,
    *,
    norm_eps=1e-6,
):
    return _reference(
        torch,
        x,
        descale_x,
        wqa,
        wqb,
        wkv,
        descale_wqa,
        descale_wqb,
        descale_wkv,
        norm_weight_qr,
        norm_weight_kv,
        rope_sin,
        rope_cos,
        cache_index,
        kv_cache,
        norm_eps=norm_eps,
    )[3]


def _inputs(torch, tokens):
    rng = torch.Generator().manual_seed(20261221 + tokens)

    def fp8(*shape):
        return (torch.randint(-8, 9, shape, generator=rng).float() / 16).to(torch.float8_e4m3fn)

    def scale(rows, k):
        return torch.randint(125, 129, (rows, k // 64, 2), generator=rng, dtype=torch.uint8).view(torch.float8_e8m0fnu)

    pages = max(1, (tokens + 7) // 8)
    slots = torch.arange(tokens, dtype=torch.int64)
    if tokens >= 3:
        slots[0] = -1
        slots[1] = pages * 8 + 3
    cache = torch.full((pages, 8, 1, KV_CACHE_ROW_BYTES), 0x35, dtype=torch.uint8).view(torch.float8_e4m3fn)
    angles = torch.randn(tokens, ROPE_DIM, generator=rng)
    sin = angles.sin().reshape(tokens, 1, 1, ROPE_DIM)
    cos = angles.cos().reshape(tokens, 1, 1, ROPE_DIM)
    return (
        fp8(tokens, HIDDEN),
        scale(tokens, HIDDEN),
        fp8(Q_LORA, HIDDEN),
        fp8(Q_B_OUT, Q_LORA),
        fp8(KV_LORA, HIDDEN),
        scale(Q_LORA, HIDDEN),
        scale(Q_B_OUT, Q_LORA),
        scale(KV_LORA, HIDDEN),
        (torch.rand(Q_LORA, generator=rng) + 0.5).bfloat16(),
        (torch.rand(KV_LORA, generator=rng) + 0.5).bfloat16(),
        sin,
        cos,
        slots,
        cache,
    )


def sample_with_cache(torch, torch_npu, *, tokens):
    args = _inputs(torch, tokens)
    options = {"norm_eps": 1e-6}
    q_out, qr_out, descale_qr_out, updated = _reference(torch, *args, **options)
    expected = (q_out, qr_out, descale_qr_out)
    if torch_npu is None:
        return args, options, expected, updated
    return tuple(arg.npu() for arg in args), options, expected, updated


def sample(torch, torch_npu, *, tokens):
    args, options, expected, _ = sample_with_cache(torch, torch_npu, tokens=tokens)
    return args, options, expected
