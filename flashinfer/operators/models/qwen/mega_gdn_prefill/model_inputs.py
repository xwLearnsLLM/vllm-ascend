"""Deterministic finite inputs shared by the two CPU references and device runs."""

import torch

MODELS = {
    "35B": (2048, 16, 32, "interleaved", 0b001),
    "27B": (5120, 8, 24, "flat", 0b111),
    "397B": (4096, 2, 8, "flat", 0),
}


def model_inputs(model, lengths, *, seed=833, mask=None, layout=None, cache_slots=None, cache_length=6):
    h, k, v, default_layout, default_mask = MODELS[model]
    mask = default_mask if mask is None else mask
    if mask not in range(8):
        raise ValueError("mask must use only the three QKVZ, BA and O bits")
    rng = torch.Generator().manual_seed(seed)
    bf = torch.bfloat16

    def randn(*shape, dtype=bf):
        return torch.randn(shape, dtype=dtype, generator=rng)

    def projection(inputs, outputs, bit):
        if mask & (1 << bit):
            weight = torch.randint(-16, 17, (inputs, outputs), dtype=torch.int8, generator=rng)
            scale = torch.rand(outputs, dtype=bf, generator=rng) * 0.001 + 0.002
            return weight, scale
        return randn(outputs, inputs) * 0.02, None

    n, rows = len(lengths), sum(lengths)
    c, z = (2 * k + v) * 128, v * 128
    x = randn(rows, h)
    conv = randn(n + 1, 6, c)
    ssm = randn(n + 1, v, 128, 128, dtype=torch.float32) * 0.1
    slots = torch.arange(n, 0, -1, dtype=torch.int32)
    if cache_slots is not None:
        if cache_slots < n + 1 or cache_length < 6:
            raise ValueError("the profiling fixture requires N+1 slots and six history rows")
        full_conv = torch.zeros(cache_slots, cache_length, c, dtype=bf)
        full_ssm = torch.zeros(cache_slots, v, 128, 128, dtype=torch.float32)
        full_conv[-(n + 1) :, :6].copy_(conv)
        full_ssm[-(n + 1) :].copy_(ssm)
        conv, ssm = full_conv, full_ssm
        slots += cache_slots - n - 1
    initial = torch.arange(n) % 2 == 0
    offsets = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    args = (
        x,
        *projection(h, c + z, 0),
        *projection(h, 2 * v, 1),
        randn(4, c) * 0.1,
        randn(v, dtype=torch.float32) * 0.1,
        randn(v, dtype=torch.float32) * 0.1,
        torch.ones(128, dtype=bf),
        *projection(z, h, 2),
        conv,
        ssm,
        slots,
        initial,
        offsets,
    )
    attrs = dict(num_k_heads=k, num_v_heads=v, qkvz_layout=layout or default_layout, eps=1.0e-6)
    return args, attrs
