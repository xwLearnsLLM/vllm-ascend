"""Numerical cases for Kimi V3.1 quantized sparse attention."""

CASE_PARAMETERS = tuple(
    dict(tokens=t, heads=h, batch=b)
    for t, h, b in (
        (1, 6, 1),
        (32, 12, 8),
        (36, 96, 9),
        (48, 96, 6),
        (256, 96, 64),
        (385, 6, 5),
        (512, 12, 8),
        (513, 96, 9),
    )
)
# FP32 log can differ by a few ulps between CPU and vector hardware.
TOLERANCES = ((0, 0), (1e-6, 1e-6))


def sample(torch, torch_npu, *, tokens, heads, batch):
    """Use exact BF16 values and verify that each sequence selects its own pages."""
    pages = 17
    q = torch.zeros((tokens, heads, 576), dtype=torch.bfloat16)
    q[:, :, 512] = (torch.arange(heads) % 5) * 24
    kv = torch.zeros((batch, pages * 128, 656), dtype=torch.uint8)
    # Each sequence has a different constant value. The first 128 entries are zero.
    values = (torch.arange(batch).float() + 1).to(torch.float8_e4m3fn).view(torch.uint8)
    kv[:, 128:, :512] = values[:, None, None]
    kv[:, :, 512:514] = torch.ones((batch, pages * 128, 1), dtype=torch.bfloat16).view(torch.uint8)
    kv[:, :, 640:] = torch.ones((batch, pages * 128, 4)).view(torch.uint8)
    table = torch.arange(batch * pages, dtype=torch.int32).view(batch, pages).flip(0)
    offsets = torch.arange(1, batch + 1, dtype=torch.int32) * (tokens // batch)
    lengths = torch.full((batch,), pages * 128, dtype=torch.int32)
    ids = torch.arange(2048, dtype=torch.int32)[None, :] + (torch.arange(tokens, dtype=torch.int32)[:, None] % 9) * 8
    seq = torch.arange(tokens) // (tokens // batch)
    # Right-aligned causal masking can clip the tail of a shifted row.
    visible = lengths[seq] - offsets[seq] + torch.arange(tokens) + 1
    valid = ids < visible[:, None]
    count = valid.sum(dim=1).float()
    fraction = (valid & (ids >= 128)).sum(dim=1).float() / count
    y = (values.view(torch.float8_e4m3fn).float()[batch - 1 - seq] * fraction).bfloat16()
    expected = (
        y[:, None, None].expand(tokens, heads, 512),
        (torch.arange(heads) % 5).float() + count.log().view(1, tokens, 1),
    )
    cache = kv.view(torch.float8_e4m3fn).view(-1, 128, 1, 656).npu()
    options = dict(block_table=table.npu(), actual_seq_lengths_query=offsets.npu(), actual_seq_lengths_kv=lengths.npu())
    return (q.npu(), cache, cache, ids[:, None, :].npu(), 576**-0.5), options, expected
