"""Independent CPU oracle for the Step5 GBSA prologue."""


def _norm_rope(torch, values, gamma, cos, sin, positions, eps, *, bias, pairs, layer=False, beta=None):
    t = values.size(0)
    heads = values.reshape(t, values.size(1) // gamma.numel(), gamma.numel()).double()
    if layer:
        mean = heads.mean(-1, keepdim=True)
        variance = heads.square().mean(-1, keepdim=True) - mean.square()
        scaled = (heads - mean) * torch.rsqrt(variance + eps) * gamma.double() + beta.double()
    else:
        scaled = heads * torch.rsqrt(heads.square().mean(-1, keepdim=True) + eps) * (gamma.double() + float(bias))
    scaled = scaled.bfloat16().double()
    c = cos[positions.long()].double().unsqueeze(1)
    s = sin[positions.long()].double().unsqueeze(1)
    lo, hi, tail = scaled.split((pairs, pairs, gamma.numel() - 2 * pairs), dim=-1)
    rotated = torch.cat((lo * c - hi * s, hi * c + lo * s, tail), dim=-1)
    return rotated.reshape_as(values).bfloat16()


def golden(
    torch,
    x,
    weight,
    score_weight,
    q_norm,
    k_norm,
    iq_norm,
    ik_norm,
    ik_bias,
    cos,
    sin,
    index_cos,
    index_sin,
    positions,
    eps,
    index_eps,
    *,
    zero_centered,
    index_zero_centered,
):
    """Model the BF16 rounding points at projection, normalization and RoPE."""
    projected = (x.double() @ weight.double().T).bfloat16()
    q, k, v, iq, ik, z, gate = projected.split((3072, 192, 192, 1024, 256, 256, 16), dim=-1)
    q = _norm_rope(torch, q, q_norm, cos, sin, positions, eps, bias=zero_centered, pairs=32)
    k = _norm_rope(torch, k, k_norm, cos, sin, positions, eps, bias=zero_centered, pairs=32)
    iq = _norm_rope(
        torch, iq, iq_norm, index_cos, index_sin, positions, index_eps, bias=index_zero_centered, pairs=16
    ).to(torch.float8_e4m3fn)
    ik = _norm_rope(
        torch, ik, ik_norm, index_cos, index_sin, positions, index_eps, bias=False, pairs=16, layer=True, beta=ik_bias
    )
    scores = ((x.double() @ score_weight.double().T).bfloat16().float() * 0.5).reshape(-1, 1, 4)
    return (
        q.reshape(-1, 16, 192),
        k,
        v,
        iq.reshape(-1, 1, 4, 256),
        ik.reshape(-1, 1, 256),
        z.reshape(-1, 1, 256),
        scores,
        gate,
    )


def _quantize_rows(torch, rows):
    data = rows.float()
    scale = data.abs().amax(-1).clamp_min(1.0e-10) * (1.0 / 448)
    fp8 = (data / scale[:, None]).clamp(-448, 448).bfloat16().float().to(torch.float8_e4m3fn)
    return fp8, scale


def apply_verify(torch, index_k, z, slots, query_start_loc, seq_lens, ring_base, ring, capacity, mean):
    """Replay the fused TailRing and region-summary update on CPU tensors."""
    ring = ring.clone()
    mean = mean.clone()
    regions = mean.size(1)
    block = regions * 8
    starts = query_start_loc.tolist()
    lengths = seq_lens.tolist()
    for request, seq in enumerate(lengths):
        start, end = starts[request], starts[request + 1]
        if start >= end or int(ring_base[start]) < 0:
            continue
        base = int(ring_base[start])
        for token in range(start, end):
            slot = int(slots[token])
            if slot < 0:
                continue
            position = seq - end + token
            row = base + position % capacity
            ring[row, :256] = index_k[token, 0]
            ring[row, 256:] = z[token, 0]
            if position % 8 == 7 and slot < mean.size(0) * block:
                window = []
                for replay in range(8):
                    source = base + (position - 7 + replay) % capacity
                    window.append(ring[source])
                window = torch.stack(window).float()
                keys, gates = window[:, :256], window[:, 256:]
                maximum = gates.max()
                weights = (gates - maximum).exp()
                summary = (weights * keys).sum(0) / weights.sum(0).clamp_min(1e-20)
                page, region = slot // block, (slot % block) // 8
                mean[page, region] = summary.bfloat16().to(torch.float8_e4m3fn)
    return ring, mean


def _request_lengths(tokens, lengths):
    if lengths is None:
        return (tokens,) if tokens else ()
    lengths = tuple(int(length) for length in lengths)
    if any(length < 0 for length in lengths):
        raise ValueError("request lengths must be nonnegative")
    return lengths


def _slot_tensor(torch, rng, tokens, mode, index_dtype, page_size):
    if tokens == 0:
        return torch.empty(0, dtype=index_dtype)
    if mode == "identity":
        slots = torch.arange(tokens, dtype=index_dtype)
    elif mode == "reverse":
        slots = torch.arange(tokens - 1, -1, -1, dtype=index_dtype)
    elif mode == "shuffle":
        slots = torch.randperm(tokens, generator=rng).to(index_dtype)
    elif mode == "holes":
        slots = torch.arange(tokens, dtype=index_dtype)
        slots[::5] = -1
    elif mode == "overflow":
        slots = torch.arange(tokens, dtype=index_dtype)
        slots[-1] = tokens + page_size
    else:
        raise ValueError("unknown slots mode %r" % mode)
    return slots


def sample_with_reference(
    torch,
    torch_npu,
    *,
    tokens=16,
    nz=False,
    fp32=False,
    long_indices=False,
    zero_centered=True,
    index_zero_centered=True,
    lengths=None,
    slots="identity",
    ring_bases=None,
    seq_offset=0,
    capacity=16,
    page_size=16,
    regions=2,
    mixed_rope=False,
):
    lengths = _request_lengths(tokens, lengths)
    tokens = sum(lengths)
    requests = len(lengths)
    if seq_offset < 0 or capacity <= 0 or page_size <= 0 or regions <= 0:
        raise ValueError("seq_offset, capacity, page_size and regions are out of range")
    if ring_bases is None:
        ring_bases = tuple(index * capacity for index in range(requests))
    else:
        ring_bases = tuple(int(base) for base in ring_bases)
        if len(ring_bases) != requests:
            raise ValueError("ring_bases must provide one base per request")
    rng = torch.Generator().manual_seed(
        32 + tokens + 17 * requests + 31 * int(seq_offset) + 13 * int(capacity) + 7 * int(page_size)
    )
    x = torch.randint(-8, 9, (tokens, 4096), generator=rng, dtype=torch.int16).bfloat16() / 8
    weight = torch.randint(-8, 9, (5008, 4096), generator=rng, dtype=torch.int16).bfloat16() / 128
    score_weight = torch.randint(-8, 9, (4, 4096), generator=rng, dtype=torch.int16).bfloat16() / 128
    dtype = torch.float32 if fp32 else torch.bfloat16
    index_table_dtype = dtype if not mixed_rope else (torch.bfloat16 if fp32 else torch.float32)
    q_norm = (torch.randn(192, generator=rng) * 0.15 + (0 if zero_centered else 1)).to(dtype)
    k_norm = (torch.randn(192, generator=rng) * 0.15 + (0 if zero_centered else 1)).to(dtype)
    iq_norm = (torch.randn(256, generator=rng) * 0.15 + (0 if index_zero_centered else 1)).to(dtype)
    ik_norm = (torch.randn(256, generator=rng) * 0.15 + 1).to(dtype)
    ik_bias = (torch.randn(256, generator=rng) * 0.05).to(dtype)
    angles = torch.randn(1024, 32, generator=rng)
    index_angles = torch.randn(1024, 16, generator=rng)
    cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)
    index_cos, index_sin = index_angles.cos().to(index_table_dtype), index_angles.sin().to(index_table_dtype)
    index_dtype = torch.int64 if long_indices else torch.int32
    positions = torch.randint(0, 1024, (tokens,), generator=rng, dtype=index_dtype)
    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    query_start_loc = torch.tensor(starts, dtype=index_dtype)
    seq_lens = torch.tensor([length + seq_offset for length in lengths], dtype=index_dtype)
    ring_base = torch.zeros(tokens, dtype=torch.int64)
    cursor = 0
    for length, base in zip(lengths, ring_bases):
        if length:
            ring_base[cursor : cursor + length] = base
        cursor += length
    slot_values = _slot_tensor(torch, rng, tokens, slots, index_dtype, page_size)
    valid_slots = [int(slot) for slot in slot_values.tolist() if slot >= 0]
    max_slot = max(valid_slots) if valid_slots else 0
    cache_pages = max(1, max_slot // page_size + 1)
    mean_block = regions * 8
    mean_pages = max(1, max_slot // mean_block + 1)
    positive_bases = [base for base in ring_bases if base >= 0]
    ring_rows = (max(positive_bases) if positive_bases else 0) + capacity
    eps, index_eps = 1.0e-5, 1.0e-6
    options = dict(zero_centered=zero_centered, index_zero_centered=index_zero_centered, eps=eps, index_eps=index_eps)
    expected = golden(
        torch,
        x,
        weight,
        score_weight,
        q_norm,
        k_norm,
        iq_norm,
        ik_norm,
        ik_bias,
        cos,
        sin,
        index_cos,
        index_sin,
        positions,
        eps,
        index_eps,
        zero_centered=zero_centered,
        index_zero_centered=index_zero_centered,
    )
    ring = torch.zeros(ring_rows, 512, dtype=torch.bfloat16)
    mean = torch.zeros(mean_pages, regions, 256, dtype=torch.float8_e4m3fn)
    if tokens:
        ring, mean = apply_verify(
            torch, expected[4], expected[5], slot_values, query_start_loc, seq_lens, ring_base, ring, capacity, mean
        )
    weights = (weight, score_weight)
    if nz:
        weights = tuple(torch_npu.npu_format_cast(item.npu(), 29) for item in weights)
    else:
        weights = tuple(item.npu() for item in weights)
    args = (
        x.npu(),
        *weights,
        q_norm.npu(),
        k_norm.npu(),
        iq_norm.npu(),
        ik_norm.npu(),
        ik_bias.npu(),
        cos.npu(),
        sin.npu(),
        index_cos.npu(),
        index_sin.npu(),
        positions.npu(),
        slot_values.npu(),
        query_start_loc.npu(),
        seq_lens.npu(),
        ring_base.npu(),
        torch.zeros(mean_pages, regions, 256, dtype=torch.float8_e4m3fn).npu(),
        torch.zeros(ring_rows, 512, dtype=torch.bfloat16).npu(),
        capacity,
    )
    cache_shape, scale_shape = (cache_pages, page_size, 1, 192), (cache_pages, page_size, 1)
    options.update(
        k_cache=torch.zeros(cache_shape, dtype=torch.uint8).view(torch.float8_e4m3fn).npu(),
        v_cache=torch.zeros(cache_shape, dtype=torch.uint8).view(torch.float8_e4m3fn).npu(),
        k_scale=torch.zeros(scale_shape).npu(),
        v_scale=torch.zeros(scale_shape).npu(),
    )
    q, k, v, index_q, index_k, z, scores, gate = expected
    return args, options, (q, index_q, index_k, z, scores, gate), (k, v, ring, mean)


def sample(torch, torch_npu, **configuration):
    args, options, expected, _ = sample_with_reference(torch, torch_npu, **configuration)
    return args, options, expected


CASE_PARAMETERS = (
    dict(tokens=0),
    dict(tokens=1, fp32=True),
    dict(tokens=16, nz=True),
    dict(tokens=64, long_indices=True, zero_centered=False),
    dict(tokens=128, nz=True, index_zero_centered=False),
    dict(tokens=129, fp32=True, long_indices=True),
    # Tile and tail-row boundaries around the default bm=192 specialization.
    dict(tokens=192),
    dict(tokens=193, nz=True),
    dict(tokens=255, fp32=True, mixed_rope=True),
    # Documented request, slot, ring and page variations.
    dict(lengths=(8, 8, 16), long_indices=True),
    dict(lengths=(0, 16, 8), slots="holes"),
    dict(tokens=32, slots="shuffle", page_size=32),
    dict(tokens=32, slots="reverse", page_size=8, regions=4),
    dict(tokens=24, seq_offset=8, capacity=16),
    dict(lengths=(16, 16), ring_bases=(0, -1)),
    dict(tokens=32, ring_bases=(8,), capacity=16),
    dict(tokens=16, slots="overflow", page_size=16),
    dict(tokens=16, fp32=True, mixed_rope=True, long_indices=True),
    dict(tokens=1025, nz=True),
)
# index_q is E4M3FN; one ULP at a binade boundary is a relative step of 1/8.
TOLERANCES = ((0.02, 0.01), (0.0, 0.125), (0.02, 0.01), (0, 0), (0.02, 0.01), (0, 0))
