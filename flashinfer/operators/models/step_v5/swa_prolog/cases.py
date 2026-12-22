"""Independent CPU oracle for the Step5 BF16 SWA prologue."""


def golden(torch, x, weight, q_norm, k_norm, cos, sin, positions, eps, *, zero_centered):
    """Model the BF16 rounding points at projection, normalization and RoPE."""
    t, pairs = x.size(0), cos.size(1)
    projected = (x.double() @ weight.double().T).bfloat16()
    q, k, v, gate = projected.split((3072, 192, 192, 16), dim=-1)
    c, s = (table[positions.long()].double().unsqueeze(1) for table in (cos, sin))

    def norm_rope(values, gamma):
        heads = values.reshape(t, values.size(1) // 192, 192).double()
        normalized = heads * torch.rsqrt(heads.square().mean(-1, keepdim=True) + eps)
        scaled = (normalized * (gamma.double() + float(zero_centered))).bfloat16().double()
        lo, hi, tail = scaled.split((pairs, pairs, 192 - 2 * pairs), dim=-1)
        return torch.cat((lo * c - hi * s, hi * c + lo * s, tail), dim=-1).reshape_as(values).bfloat16()

    return norm_rope(q, q_norm), norm_rope(k, k_norm), v, gate


def sample_with_reference(
    torch,
    torch_npu,
    *,
    tokens=16,
    pairs=96,
    nz=False,
    fp32=False,
    long_indices=False,
    zero_centered=True,
    adjacent=False,
):
    rng = torch.Generator().manual_seed(32 + tokens)
    # Power-of-two scales keep the projection exact in FP32, including the raw V and gate.
    x = torch.randint(-8, 9, (tokens, 4096), generator=rng, dtype=torch.int16).bfloat16() / 8
    weight = torch.randint(-8, 9, (3472, 4096), generator=rng, dtype=torch.int16).bfloat16() / 128
    dtype = torch.float32 if fp32 else torch.bfloat16
    gamma = torch.randn(2, 192, generator=rng) * 0.15 + (0 if zero_centered else 1)
    q_norm, k_norm = gamma.to(dtype).unbind()
    angles = torch.randn(1024, pairs, generator=rng)
    cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)
    positions = torch.randint(0, 1024, (tokens,), generator=rng, dtype=torch.int64 if long_indices else torch.int32)
    eps = 1.0e-6
    options = dict(zero_centered=zero_centered)
    expected = golden(torch, x, weight, q_norm, k_norm, cos, sin, positions, eps, **options)
    w = torch_npu.npu_format_cast(weight.npu(), 29 if nz else 2)
    if adjacent:
        c, s = torch.cat((cos, sin), dim=1).npu().chunk(2, dim=1)
    else:
        c, s = cos.npu(), sin.npu()
    args = (x.npu(), w, q_norm.npu(), k_norm.npu(), c, s, positions.npu(), eps)
    page_size = 16
    pages = max(1, (tokens + page_size - 1) // page_size)
    cache_shape = (pages, page_size, 1, 192)
    scale_shape = (pages, page_size, 1)
    options.update(
        slot_mapping=torch.arange(tokens, dtype=torch.int32).npu(),
        k_cache=torch.zeros(cache_shape, dtype=torch.uint8).view(torch.float8_e4m3fn).npu(),
        v_cache=torch.zeros(cache_shape, dtype=torch.uint8).view(torch.float8_e4m3fn).npu(),
        k_scale=torch.zeros(scale_shape).npu(),
        v_scale=torch.zeros(scale_shape).npu(),
    )
    return args, options, expected


def sample(torch, torch_npu, **configuration):
    args, options, (q, _, _, gate) = sample_with_reference(torch, torch_npu, **configuration)
    return args, options, (q, gate)


CASE_PARAMETERS = (
    dict(tokens=0),
    dict(tokens=1, pairs=32, fp32=True),
    dict(tokens=16, nz=True),
    dict(tokens=64, pairs=32, long_indices=True, zero_centered=False),
    dict(tokens=128, nz=True, adjacent=True),
    dict(tokens=129, fp32=True, long_indices=True),
    dict(tokens=257, nz=True, pairs=32, zero_centered=False),
)
TOLERANCES = ((0.02, 0.01), (0, 0))
