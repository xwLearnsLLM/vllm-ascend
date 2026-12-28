"""Deterministic demand-fill examples and independent CPU expectations."""

from .operator import INPUT_NAMES, MUTATES_ARGS

OUTPUT_NAMES = MUTATES_ARGS
TOLERANCES = ()

CASE_PARAMETERS = tuple(
    {"soc": soc, "heads": h, "routes": r}
    for soc in ("Ascend910C", "Ascend950")
    for h, r in ((1, 1), (32, 4), (8, 14), (64, 5), (32, (1, 14)))
)


def parameters_for(kernel_id):
    return tuple(c for c in CASE_PARAMETERS if kernel_id.endswith(c["soc"]))


def make_inputs(torch, *, soc="Ascend910C", heads=32, routes=1):
    dtype, scale = (torch.int8, torch.float16) if soc == "Ascend910C" else (torch.float8_e4m3fn, torch.float32)

    def ints(x):
        return torch.tensor(x, dtype=torch.int32)

    def full(*shape):
        return torch.full(shape, -9, dtype=torch.int32)

    # Short rows test causal padding. The mixed batch has 2304 keys per
    # request. Only the middle 2048 have positive scores, so the exact TopK
    # set is known even when the device sorts equal scores differently.
    mixed = isinstance(routes, tuple)
    counts_per_request = routes if mixed else (routes,)
    t, batch = sum(counts_per_request), len(counts_per_request)
    length = 2304 if mixed else 128
    pages = length // 128
    keys = torch.ones(1 + batch * pages, 128, 1, 128)
    if mixed:
        for b in range(batch):
            keys[1 + b * pages].zero_()
            keys[(b + 1) * pages].zero_()
    meta = ints([[i, length, length, q, length, length] for i, q in enumerate(counts_per_request)])
    args = [
        torch.ones(t, heads, dtype=torch.bfloat16),
        torch.ones(t, heads, dtype=scale),
        torch.ones(t, heads, 128).to(dtype),
        torch.ones(keys.size(0), 128, 1, dtype=scale),
        keys.to(dtype),
        torch.arange(1, keys.size(0), dtype=torch.int32).view(batch, pages),
        ints(counts_per_request).cumsum(0, dtype=torch.int32),
        ints([length] * batch),
        ints([batch]),
        torch.full((batch, length), -2, dtype=torch.int16),
        torch.arange(length, dtype=torch.int32).repeat(batch, 1),
        meta,
        torch.zeros(batch, length, dtype=torch.uint16),
        full(t, 1, 2048),
        full(t, 1, 2048),
        full(t),
        full(batch, 32768),
        full(batch, 32768),
        full(batch),
        max(4, max(counts_per_request)),
    ]
    ids = full(t, 1, 2048).fill_(-1)
    dst = ids.clone()
    start = 128 if mixed else 0
    size = min(length, 2048)
    union = torch.arange(start, start + size, dtype=torch.int32).repeat(batch, 1)
    targets = torch.arange(size, dtype=torch.int32).repeat(batch, 1)
    counts = full(t)
    row = 0
    for b, q in enumerate(counts_per_request):
        for j in range(q):
            n = min(size, length - q + j + 1)
            ids[row, 0, :n] = union[b, :n]
            dst[row, 0, :n] = targets[b, :n]
            counts[row] = n
            row += 1
    return args, dict(zip(MUTATES_ARGS[1:], (ids, dst, counts, union, targets, ints([size] * batch))))


def sample(torch, torch_npu, **configuration):
    args, expected = make_inputs(torch, **configuration)
    args = [torch_npu.npu_format_cast(x.npu(), 2) if isinstance(x, torch.Tensor) else x for x in args]
    return args, {}, expected


def verify_mutation(torch, args, expected):
    for name, want in expected.items():
        actual = args[INPUT_NAMES.index(name)].cpu()
        if name in ("miss_src_ids", "miss_dst_slots"):
            actual = actual[:, : want.size(1)]
        torch.testing.assert_close(actual, want, rtol=0, atol=0, msg=name)
    # The mixed long rows publish pooled keys and protect the causal suffix.
    if args[12].size(1) > 2048:
        keys = args[12].view(torch.int16).cpu().view(torch.uint16).int()
        for row, routes in enumerate(args[11][:, 3].cpu().tolist()):
            tail = routes - (2 if routes >= 3 else 1)
            assert keys[row, 128] > keys[row, 0]
            if tail:
                assert (keys[row, -tail:] == 65535).all()
    return (0.0,) * len(expected)
