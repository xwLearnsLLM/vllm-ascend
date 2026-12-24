"""Independent CPU golden and representative FlashInfer sample inputs."""

CASE_PARAMETERS = (
    {},
    {
        "spans": (2, 4),
        "ragged": True,
        "with_sinks": True,
        "with_topk": True,
        "lse": True,
        "full": True,
        "fp8_view": True,
    },
    {"spans": (6, 6), "lse": True, "short_kv": True},
    {"spans": (6,), "wide": True},
)
TOLERANCES = ((0.005, 0.025), (0.001, 0.0005))


def sample(
    torch,
    _torch_npu,
    *,
    spans=(6, 6),
    ragged=False,
    with_sinks=False,
    with_topk=False,
    lse=False,
    full=False,
    fp8_view=False,
    short_kv=False,
    wide=False,
):
    rng = torch.Generator().manual_seed(62157)
    batch, tokens = len(spans), sum(spans)
    width = 18 if wide else 3
    pages = width + 1
    q = (torch.randn(tokens, 64, 576, generator=rng) * 0.25).bfloat16()
    fp8 = torch.randn(pages, 128, 1, 512, generator=rng).to(torch.float8_e4m3fn)
    rope = (torch.randn(pages, 128, 1, 64, generator=rng) * 0.25).bfloat16()
    scale = torch.rand(pages, 128, 1, 4, generator=rng) * 0.75 + 0.25
    kv = torch.cat((fp8.view(torch.uint8), rope.view(torch.uint8), scale.view(torch.uint8)), dim=-1)
    table = torch.stack([torch.randperm(pages, generator=rng, dtype=torch.int32)[:width] for _ in spans])
    lengths = torch.full((batch,), 128 * width - 17, dtype=torch.int32) - torch.arange(batch, dtype=torch.int32)
    if short_kv:
        lengths[0] = 2
    ids = torch.full((tokens, 2048), -1, dtype=torch.int32)
    offsets = torch.tensor((0, *spans), dtype=torch.int32).cumsum(0, dtype=torch.int32)
    for b, length in enumerate(lengths.tolist()):
        start, stop = offsets[b : b + 2].tolist()
        for token in range(start, stop):
            visible = max(0, length if full else length + token - stop + 1)
            count = min(256 if wide else 64, visible)
            ids[token, :count] = torch.randperm(visible, generator=rng, dtype=torch.int32)[:count]
    topk = torch.full((tokens,), 30, dtype=torch.int32) if with_topk else None
    sinks = torch.linspace(-0.5, 0.5, 64, dtype=torch.float32) if with_sinks else None
    expected = golden(torch, (q, kv, ids, table, lengths), offsets, topk, sinks, full=full, lse=lse)
    inputs = (q.npu(), kv.npu(), ids.npu(), table.npu(), lengths.npu())
    if fp8_view:
        inputs = inputs[:1] + (inputs[1].view(torch.float8_e4m3fn), inputs[2].unsqueeze(1)) + inputs[3:]
    kwargs = {"sparse_mode": 0 if full else 3, "return_softmax_lse": lse}
    for name, value in (("cu_seqlens_q", offsets if ragged else None), ("topk_lengths", topk), ("sinks", sinks)):
        if value is not None:
            kwargs[name] = value.npu()
    return inputs, kwargs, expected


def golden(torch, inputs, offsets, topk, sinks, *, full, lse, scale=None, fp64=False, dense_fp32=False, rows=None):
    """Model GLM's per-slot masks; unlike CSA, -1 never terminates a QSFA row."""
    from bisect import bisect_right

    from .._online_reference import attention_row, gather

    q, kv, ids, table, lengths = inputs
    ids = ids.reshape(len(q), 2048)
    starts = offsets.tolist()
    picks = list(range(len(q))) if rows is None else list(rows)
    dtype = torch.float64 if fp64 else torch.float32
    y = torch.zeros((len(picks), 64, 512), dtype=dtype if fp64 or dense_fp32 else torch.bfloat16)
    stats = torch.full((1, len(picks), 64) if lse else (0,), -torch.inf, dtype=dtype)
    qk_scale = 576**-0.5 if scale is None else float(scale)
    for dst, token in enumerate(picks):
        b = bisect_right(starts, token) - 1
        visible = int(lengths[b]) if full else int(lengths[b]) + token - starts[b + 1] + 1
        if visible <= 0:
            continue
        count = min(2048, max(0, int(topk.reshape(-1)[token]))) if topk is not None else 2048
        selected = ids[token, :count]
        live = (selected >= 0).nonzero()
        selected = selected[: int(live[-1, 0]) + 1] if len(live) else selected[:0]
        bank = gather(kv, table[b], selected, visible, fp64)
        y[dst], row_stats = attention_row(
            q[token], (bank,), qk_scale, fp64=fp64, dense_fp32=dense_fp32, sinks=sinks, empty_lse=-torch.inf
        )
        if lse:
            stats[0, dst] = row_stats
    return y, stats
