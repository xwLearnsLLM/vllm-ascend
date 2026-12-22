# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Independent CPU oracle and deterministic Compressor cases.

The oracle models one request as the row sequence its complete groups read:
the persisted rows of the positions before ``start_pos`` come from the state
cache, the new tokens from the projection. Even rows of a ``coff=2`` group pool
the previous group through the first half of the projection and odd rows the
current group through the second half. Rows the contract leaves undefined are
NaN in the reference; ``comparison_mask`` drops them from the comparison.

The first five cases are the model-derived set; the remaining ones exercise
fp16, a random ``ape``, gradients, a pre-filled prefix, absent metadata and the
linear cache.
"""

import torch

RMS_NORM_EPSILON = 1.0e-6
ABSENT_SCORE = -2.0e38
BLOCK_SIZE = 128

CASE_PARAMETERS = (
    dict(name="decode_6x5120", t=6, h=5120, d=512, cmp_ratio=2, coff=1, seqused=(6,), start_pos=(0,), cache_mode=2),
    dict(name="decode_8x5120", t=8, h=5120, d=512, cmp_ratio=2, coff=1, seqused=(8,), start_pos=(0,), cache_mode=2),
    dict(name="decode_32x5120", t=32, h=5120, d=512, cmp_ratio=2, coff=1, seqused=(32,), start_pos=(0,), cache_mode=2),
    dict(name="mixed_2req", t=10, h=5120, d=512, cmp_ratio=2, coff=1, seqused=(6, 4), start_pos=(3, 9), cache_mode=2),
    dict(
        name="bsh_6x4", b=6, s=4, h=5120, d=512, cmp_ratio=4, coff=2, seqused=(4,) * 6, start_pos=(0,) * 6, cache_mode=1
    ),
    dict(
        name="bsh_coff2_prefix",
        b=2,
        s=4,
        h=5120,
        d=512,
        cmp_ratio=4,
        coff=2,
        seqused=(4, 4),
        start_pos=(0, 6),
        cache_mode=1,
        cached=True,
    ),
    dict(
        name="decode_fp16",
        t=8,
        h=5120,
        d=512,
        cmp_ratio=2,
        coff=1,
        seqused=(8,),
        start_pos=(0,),
        cache_mode=2,
        dtype="float16",
    ),
    dict(
        name="decode_ape",
        t=8,
        h=5120,
        d=512,
        cmp_ratio=2,
        coff=1,
        seqused=(8,),
        start_pos=(3,),
        cache_mode=2,
        ape="random",
    ),
    dict(
        name="decode_grad",
        t=10,
        h=5120,
        d=512,
        cmp_ratio=2,
        coff=1,
        seqused=(6, 4),
        start_pos=(3, 9),
        cache_mode=2,
        grad=True,
    ),
    dict(
        name="decode_cached_prefix",
        t=6,
        h=5120,
        d=512,
        cmp_ratio=2,
        coff=1,
        seqused=(6,),
        start_pos=(5,),
        cache_mode=2,
        cached=True,
    ),
    dict(
        name="decode_no_meta",
        t=8,
        h=5120,
        d=512,
        cmp_ratio=2,
        coff=1,
        lengths=(5, 3),
        seqused=None,
        start_pos=None,
        cache_mode=2,
    ),
    dict(
        name="th_linear_prefix", t=11, h=5120, d=512, cmp_ratio=2, coff=1, seqused=(11,), start_pos=(1,), cache_mode=1
    ),
    dict(
        name="bsh_grad",
        b=2,
        s=8,
        h=5120,
        d=512,
        cmp_ratio=4,
        coff=2,
        seqused=(8, 6),
        start_pos=(0, 0),
        cache_mode=1,
        grad=True,
    ),
)

# cmp_kv carries the BF16/FP16 settling of the pooled row before RMSNorm.
# The auxiliaries are FP32 and only meaningful with grad_enabled.
TOLERANCES = ((0.015625, 0.008), (0.0, 0.0), (0.0, 0.0))
GRAD_TOLERANCES = ((0.015625, 0.008), (1.0e-5, 1.0e-5), (1.0e-4, 1.0e-4))


def parameters_for(kernel_id):
    # The arch22 kernel supports gradients only with a linear cache.
    if kernel_id.startswith("ascendc/"):
        return tuple(case for case in CASE_PARAMETERS if not (case["cache_mode"] == 2 and case.get("grad")))
    return CASE_PARAMETERS


def tolerances(configuration):
    return GRAD_TOLERANCES if configuration.get("grad") else TOLERANCES


def comparison_mask(output_index, reference):
    """Drop the rows the contract leaves undefined; they are NaN in the reference."""
    if reference.is_floating_point():
        return ~torch.isnan(reference)
    return None


def rms_norm(values, weight, epsilon=RMS_NORM_EPSILON):
    """Accumulate in FP32 after rounding the pooled row to the model dtype."""
    if weight.shape != (values.shape[-1],):
        raise ValueError("RMSNorm weight must match the compressed dimension")
    source = values.bfloat16().float() if weight.dtype == torch.bfloat16 else values.float()
    rms = source.square().mean(dim=-1, keepdim=True)
    return source * torch.rsqrt(rms + epsilon) * weight.float()


def golden_with_ratio(x, wkv, wgate, norm_weight, cmp_ratio, ape=None):
    """Reference for complete groups, using gate logits for the softmax."""
    xf = x.float().reshape(-1, x.shape[-1])
    rows = xf.shape[0] // cmp_ratio * cmp_ratio
    shape = (rows // cmp_ratio, cmp_ratio, wkv.shape[0])
    groups = (xf[:rows] @ wkv.float().T).reshape(shape)
    scores = (xf[:rows] @ wgate.float().T).reshape(shape)
    if ape is not None:
        scores = scores + ape.float()
    weights = torch.softmax(scores, dim=1)
    pooled = (groups * weights).sum(dim=1)
    return rms_norm(pooled, norm_weight), weights, groups


def golden(x, wkv, wgate, norm_weight, *, cmp_ratio=2, ape=None, **ignored):
    """Full-row CPU reference for the non-overlapping compression contract."""
    compressed, weights, groups = golden_with_ratio(x, wkv, wgate, norm_weight, cmp_ratio, ape=ape)
    return compressed, weights, groups


def compress_rows(seg_kv, seg_gate, norm_weight, ape, cache_kv, cache_gate, g_start, cmp_ratio, coff):
    """Compress every complete group of one request.

    ``seg_kv``/``seg_gate`` are the [used, coff*D] projections of the new
    tokens (ape not yet added); ``cache_kv``/``cache_gate`` are the persisted
    rows of the ``prefix`` positions before ``start_pos`` (gate already carries
    ape). ``g_start`` is the first complete group index.
    """
    d = norm_weight.shape[0]
    rows = coff * cmp_ratio
    used = seg_kv.shape[0]
    prefix = cache_kv.shape[0]
    kv_virtual = torch.cat((cache_kv, seg_kv))
    gate_virtual = torch.cat((cache_gate, seg_gate.clone()))
    if ape is not None:
        positions = torch.arange(prefix, prefix + used)
        gate_virtual[prefix:] = gate_virtual[prefix:] + ape[positions % cmp_ratio]
    groups = (prefix + used) // cmp_ratio
    if coff == 2 and g_start > 0:
        # The extra previous-group rows in the prefix feed the overlap of the
        # first output group; they do not produce a group by themselves.
        groups -= 1
    scores = torch.full((groups, rows, d), ABSENT_SCORE)
    values = torch.zeros((groups, rows, d))
    for gi in range(groups):
        g = g_start + gi
        for r in range(rows):
            if coff == 1:
                v, chunk, absent = gi * cmp_ratio + r, 0, False
            else:
                j, chunk = r // 2, r % 2
                absent = chunk == 0 and g == 0
                # The overlap prefix starts at group g_start-1 when g_start>0,
                # so segment-relative group ``gi`` maps directly; otherwise the
                # virtual buffer starts at token zero and shifts by one group.
                base_group = gi if g_start > 0 else gi - 1
                v = (base_group + chunk) * cmp_ratio + j
            if absent:
                continue
            lo = chunk * d
            values[gi, r] = kv_virtual[v, lo : lo + d]
            scores[gi, r] = gate_virtual[v, lo : lo + d]
    weights = torch.softmax(scores, dim=1)
    pooled = (values * weights).sum(dim=1)
    return rms_norm(pooled, norm_weight), weights, values


def cache_prefix_rows(start, cmp_ratio, coff):
    """Number of persisted positions before ``start_pos`` that its groups read."""
    extra = cmp_ratio if coff == 2 and start // cmp_ratio > 0 else 0
    return start % cmp_ratio + extra


def sample(torch_module, torch_npu, **configuration):
    """Build the declared cases; ``cached`` pre-fills the prefix rows of the state cache."""
    torch = torch_module
    h, d = configuration["h"], configuration["d"]
    coff, ratio = configuration["coff"], configuration["cmp_ratio"]
    dtype = getattr(torch, configuration.get("dtype", "bfloat16"))
    cache_mode = configuration["cache_mode"]
    ring = cache_mode == 2
    grad = bool(configuration.get("grad", False))
    is_th = "t" in configuration
    lengths = configuration.get("lengths", configuration.get("seqused"))
    used = configuration.get("seqused")
    starts = configuration.get("start_pos")
    batch = len(lengths)
    used = lengths if used is None else used
    starts = (0,) * batch if starts is None else starts
    generator = torch.Generator().manual_seed(20261214)

    def rand(shape, scale=1.0):
        return (torch.randn(shape, generator=generator) * scale).to(dtype)

    shape = (configuration["t"], h) if is_th else (batch, configuration["s"], h)
    x = rand(shape)
    wkv, wgate = (rand((coff * d, h), 0.01) for _ in range(2))
    gamma = (torch.rand(d, generator=generator) * 0.5 + 0.75).to(dtype)
    if configuration.get("ape") == "random":
        ape = torch.rand((ratio, coff * d), generator=generator) - 0.5
    else:
        ape = torch.zeros((ratio, coff * d))
    state = torch.zeros((batch * 2, BLOCK_SIZE, 2 * coff * d))
    table = torch.arange(1, batch + 1, dtype=torch.int32)
    if not ring:
        table = torch.arange(batch * 2, dtype=torch.int32).reshape(batch, 2)
    cu = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32) if is_th else None
    seq_len = 0 if is_th else configuration["s"]

    def block_of(b, pos):
        return int(table[b]) if ring else int(table[b, pos // BLOCK_SIZE])

    # The rows each request's groups read before start_pos: zero unless the
    # case pre-fills them, which exercises the cache read path.
    prefix_kv, prefix_gate = [], []
    for b in range(batch):
        count = cache_prefix_rows(starts[b], ratio, coff)
        first = starts[b] - count
        rows_kv = torch.zeros((count, coff * d))
        rows_gate = torch.zeros((count, coff * d))
        if count and configuration.get("cached"):
            rows_kv = torch.randn((count, coff * d), generator=generator)
            rows_gate = torch.randn((count, coff * d), generator=generator)
            for i, pos in enumerate(range(first, starts[b])):
                blk = block_of(b, pos)
                state[blk, pos % BLOCK_SIZE, : coff * d] = rows_kv[i]
                state[blk, pos % BLOCK_SIZE, coff * d :] = rows_gate[i]
        prefix_kv.append(rows_kv)
        prefix_gate.append(rows_gate)

    token_aligned = is_th and ratio == 2 and coff == 1 and ring and not grad
    if is_th:
        tokens = configuration["t"]
        compressed = min(tokens, tokens // ratio + batch)
        cmp_shape = (tokens if token_aligned else compressed, d)
    else:
        compressed = (seq_len + ratio - 1) // ratio
        cmp_shape = (batch, compressed, d)
    aux_shape = (compressed, coff * ratio, d) if is_th else (batch, compressed, coff * ratio, d)
    undefined = 0.0 if token_aligned else float("nan")
    expected = (
        torch.full(cmp_shape, undefined),
        torch.full(aux_shape, float("nan")),
        torch.full(aux_shape, float("nan")),
    )
    row_offset = 0
    xf = x.float().reshape(-1, h)
    for b in range(batch):
        base = int(cu[b]) if is_th else b * seq_len
        seg = xf[base : base + used[b]]
        normed, weights, values = compress_rows(
            seg @ wkv.float().T,
            seg @ wgate.float().T,
            gamma,
            ape,
            prefix_kv[b],
            prefix_gate[b],
            starts[b] // ratio,
            ratio,
            coff,
        )
        for gi in range(normed.shape[0]):
            if is_th:
                if token_aligned:
                    row = base + (starts[b] // ratio + gi + 1) * ratio - 1 - starts[b]
                else:
                    row = row_offset + gi
            else:
                row = (b, gi)
            expected[0][row] = normed[gi]
            if grad:
                expected[1][row] = weights[gi]
                expected[2][row] = values[gi]
        if is_th and not token_aligned:
            row_offset += normed.shape[0]
    expected = (expected[0].to(dtype), expected[1], expected[2])

    # The framework hands the torch_npu module; without it the oracle can be
    # exercised on a CPU-only host.
    def to_device(tensor):
        return tensor.npu() if torch_npu is not None else tensor

    args = tuple(to_device(t) for t in (x, wkv, wgate, state, gamma))
    options = dict(
        ape=to_device(ape),
        state_block_table=to_device(table),
        cu_seqlens=to_device(cu) if is_th else None,
        seqused=to_device(torch.tensor(used, dtype=torch.int32)) if configuration.get("seqused") is not None else None,
        start_pos=to_device(torch.tensor(starts, dtype=torch.int32))
        if configuration.get("start_pos") is not None
        else None,
        cmp_ratio=ratio,
        coff=coff,
        cache_mode=cache_mode,
        grad_enabled=grad,
    )
    return args, options, expected
