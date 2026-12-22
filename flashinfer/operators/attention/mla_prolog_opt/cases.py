"""Deterministic Ascend 950 inputs and a CPU oracle for MXFP8 MLA Prolog."""

# (hidden size, query rank, head count, per-head NoPE width)
_MODELS = {"dcp": (7168, 1536, 12, 128), "ltp": (7168, 1536, 96, 128), "h6144": (6144, 2048, 64, 192)}
CASE_PARAMETERS = (
    dict(model="dcp", tokens=128, storage="nd"),
    dict(model="ltp", tokens=32, storage="nz"),
    dict(model="ltp", tokens=36, storage="nz"),
    dict(model="h6144", tokens=6, storage="packed"),
    dict(model="h6144", tokens=512, storage="packed"),
)
# Packed KV has three distinct numerical domains. Its BF16 RoPE and FP32
# scales use the query_rope and scale tolerances, respectively.
_BF16 = (0.02, 0.01)
_FP8 = (1.0, 0.05)
TOLERANCES = (_BF16, _BF16, _FP8, (0, 0), (0, 0), _FP8, (0, 0))
CACHE_SCALE_TOLERANCE = (1e-7, 1e-5)


def golden(
    torch,
    token_x,
    weight_dq,
    weight_uq_qr,
    weight_uk,
    weight_dkv_kr,
    gamma_cq,
    gamma_ckv,
    rope_sin,
    rope_cos,
    kv_cache,
    kr_cache,
    cache_index,
    scale_x,
    scale_w_dq,
    scale_w_uq_qr,
    scale_w_dkv_kr,
    *,
    eps_cq=1e-5,
    eps_ckv=1e-5,
    qc_qr_scale=1.0,
    kc_scale=1.0,
    query_layout=0,
    query_head_major=0,
):
    """Compute on CPU with logical (K,N) weights before any NZ conversion."""

    def dequantize(value, scale):
        groups = value.float().unflatten(-1, (-1, 32))
        factors = torch.exp2(scale.view(torch.uint8).float() - 127)
        return (groups * factors.unsqueeze(-1)).flatten(-2)

    def rms_norm(x, gamma, eps):
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * gamma.float()

    def rotate(x):
        even, odd = x.float()[..., ::2], x.float()[..., 1::2]
        sin, cos = rope_sin.float(), rope_cos.float()
        if x.ndim == 3:
            sin, cos = sin.unsqueeze(1), cos.unsqueeze(1)
        low = even * cos[..., :32] - odd * sin[..., :32]
        high = even * sin[..., 32:] + odd * cos[..., 32:]
        return torch.cat((low, high), dim=-1).bfloat16()

    x = dequantize(token_x, scale_x)
    cq = x @ dequantize(weight_dq.T, scale_w_dq).T
    groups = (rms_norm(cq, gamma_cq, eps_cq) * qc_qr_scale).unflatten(-1, (-1, 32))
    peak = groups.abs().amax(dim=-1)
    exponent = torch.floor(torch.log2(torch.where(peak > 0, peak, 1))) - 8
    codes = torch.where(peak > 0, exponent + 127, 0).to(torch.uint8)
    norm_scale = codes.view(torch.float8_e8m0fnu)
    quantized = (groups / torch.exp2(exponent).unsqueeze(-1)).clamp(-448, 448)
    query_norm = quantized.flatten(-2).to(torch.float8_e4m3fn)

    # Both branches consume the rounded BF16 output of the up projection.
    up = dequantize(query_norm, norm_scale) @ dequantize(weight_uq_qr.T, scale_w_uq_qr).T
    heads, width, _ = weight_uk.shape
    qc, qr = up.bfloat16().unflatten(-1, (heads, width + 64)).split((width, 64), dim=-1)
    query = torch.einsum("thd,hdk->thk", qc.float(), weight_uk.float()).bfloat16()
    query_rope = rotate(qr)
    if query_layout or query_head_major:
        query = torch.cat((query, query_rope), dim=-1)
        query_rope = torch.empty(0, dtype=torch.bfloat16)
    if query_head_major:
        query = query.transpose(0, 1).contiguous()

    kv, kr = (x @ dequantize(weight_dkv_kr.T, scale_w_dkv_kr).T).split((512, 64), dim=-1)
    tiles = (rms_norm(kv, gamma_ckv, eps_ckv) * kc_scale).unflatten(-1, (4, 128))
    scales = tiles.abs().amax(dim=-1).clamp_min(1e-4) / 448
    kv = (tiles / scales.unsqueeze(-1)).clamp(-448, 448).flatten(-2).to(torch.float8_e4m3fn)
    packed = torch.cat([v.contiguous().view(torch.uint8) for v in (kv, rotate(kr), scales)], dim=-1)
    updated = kv_cache.clone()
    valid = cache_index >= 0
    updated.view(torch.uint8).view(-1, 656)[cache_index[valid].long()] = packed[valid]
    return query, query_rope, updated, kr_cache, torch.empty(0, dtype=torch.float32), query_norm, norm_scale


def _inputs(torch, model, tokens):
    hidden, rank, heads, width = _MODELS[model]
    up = heads * (width + 64)
    rng = torch.Generator().manual_seed(20261216 + tokens)

    def fp8(*shape):
        return (torch.randint(-8, 9, shape, generator=rng).float() / 16).to(torch.float8_e4m3fn)

    def scale(rows, k):
        return torch.randint(125, 129, (rows, k // 32), generator=rng, dtype=torch.uint8).view(torch.float8_e8m0fnu)

    # LTP uses four tokens per request, one page per request. Reserve holes
    # and skip a token in decode to check indexed writes and negative indices.
    per_page = 4 if model == "ltp" else 128
    page_count = (tokens + per_page - 1) // per_page
    slots = torch.arange(tokens, dtype=torch.int32 if model == "ltp" else torch.int64)
    slots = (slots // per_page) * 128 + slots % per_page
    if model == "h6144":
        slots[1] = -1
    cache = torch.full((page_count, 128, 1, 656), 0x35, dtype=torch.uint8).view(torch.float8_e4m3fn)
    angles = torch.randn(tokens, 64, generator=rng)
    x = fp8(tokens, hidden)
    if model == "dcp":
        x[0].view(torch.uint8).zero_()  # Zero MX groups and KV's minimum scale.
    return (
        x,
        fp8(hidden, rank),
        fp8(rank, up),
        (torch.randn(heads, width, 512, generator=rng) * 0.05).bfloat16(),
        fp8(hidden, 576),
        (torch.rand(rank, generator=rng) + 0.5).bfloat16(),
        (torch.rand(512, generator=rng) + 0.5).bfloat16(),
        angles.sin().bfloat16(),
        angles.cos().bfloat16(),
        cache,
        torch.empty(0, dtype=torch.bfloat16),
        slots,
        scale(tokens, hidden),
        scale(rank, hidden),
        scale(up, rank),
        scale(576, hidden),
    )


def sample(torch, torch_npu, *, model, tokens, storage):
    args = _inputs(torch, model, tokens)
    options = {}
    if model == "ltp":
        options.update(query_layout=1)
    elif model == "h6144":
        options.update(eps_cq=0.01, eps_ckv=0.02, qc_qr_scale=0.75, kc_scale=1.25)
    expected = golden(torch, *args, **options)
    device_args = [arg.npu() for arg in args]
    if storage != "nd":
        options["weight_layout"] = 1
        for i in (1, 2, 4):
            if storage == "nz":
                device_args[i] = torch_npu.npu_format_cast(device_args[i], 29)
            else:
                k, n = args[i].shape
                device_args[i] = args[i].reshape(k // 16, 16, n // 32, 32).permute(2, 0, 1, 3).contiguous().npu()
    return tuple(device_args), options, expected


def check_close(torch, actual, reference, tolerance):
    """Allow rare quantization-bin changes but reject isolated large errors."""
    atol, rtol = tolerance
    if atol == rtol == 0:
        assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))
        return
    actual, reference = actual.float(), reference.float()
    if tolerance == CACHE_SCALE_TOLERANCE:
        torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol)
        return
    error = (actual - reference).abs()
    matched = (error <= atol + rtol * reference.abs()).float().mean().item()
    worst = error.max().item()
    cap = 32.0 if tolerance == _FP8 else 1.0
    assert matched >= 0.99 and worst <= cap, f"matched={matched:.6f}, max error={worst}, cap={cap}"
