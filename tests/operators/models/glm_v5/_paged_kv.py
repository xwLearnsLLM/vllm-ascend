"""Helpers for exercising page-strided sparse attention inputs."""


def pitched_pool(pool, padding):
    """Create a nonzero-offset KV view with poisoned bytes between physical pages."""
    import torch

    if not padding:
        return pool
    pages = pool.shape[0]
    width = pool[0].numel()
    if padding == width:
        storage = torch.full((pages, 2, *pool.shape[1:]), 255, dtype=torch.uint8)
        storage[:, 1].copy_(pool.view(torch.uint8).cpu())
        return storage.to(pool.device)[:, 1].view(pool.dtype)
    # Poison unused bytes to expose dense reads. Transfer the allocation,
    # not the sliced view, so the device has the same physical pitch.
    storage = torch.full((pages, width + padding), 255, dtype=torch.uint8)
    storage[:, 1 : 1 + width].copy_(pool.view(torch.uint8).cpu().view(pages, width))
    view = storage.to(pool.device)[:, 1 : 1 + width].view(pool.shape).view(pool.dtype)
    assert view.stride(0) == width + padding and view.storage_offset() == 1
    return view


def check_long_partition(torch, op, *, csa):
    """Cross an 8192-row launch boundary inside one request of a ragged batch."""
    from flashinfer.operators.models.glm_v5._online_reference import pack_pages

    # Alternating physical pages carry values 1 and 2. Empty requests at
    # duplicate offsets must be skipped even at the start/end of the batch.
    lengths = torch.tensor([0, 8193, 0, 3, *([1, 2] * 31), 0], dtype=torch.int32)
    offsets = torch.cat((torch.zeros(1, dtype=torch.int32), lengths.cumsum(0, dtype=torch.int32)))
    tokens = int(offsets[-1])
    physical = torch.arange(len(lengths), dtype=torch.int32) % 2
    table = physical[:, None].repeat(1, 65).npu()
    pages = pack_pages(
        torch.ones(2, 128, 512, dtype=torch.float8_e4m3fn),
        torch.zeros(2, 128, 64, dtype=torch.bfloat16),
        torch.arange(1, 3, dtype=torch.float32)[:, None, None].expand(2, 128, 4),
    ).npu()
    query = torch.zeros((tokens, 64, 576), dtype=torch.bfloat16, device="npu")
    rows = torch.arange(tokens) - torch.repeat_interleave(offsets[:-1], lengths)
    ids = torch.full((tokens, 2048), -1, dtype=torch.int32)
    ids[:, 0] = rows  # Only the last visible token, including on the second launch.
    kv_lengths = lengths.npu()
    args = (pages, table, table, ids.npu(), kv_lengths, kv_lengths) if csa else (ids.npu(), table, kv_lengths)
    y, lse = op(query, pages, *args, cu_seqlens_q=offsets.npu(), return_softmax_lse=True)
    expected = torch.repeat_interleave(physical + 1, lengths).bfloat16()
    assert torch.equal(y[:, 0, 0].cpu(), expected)
    # Zero logits: Z is one sparse candidate plus the visible ORI window for CSA.
    count = rows.clamp_max(127) + 2 if csa else torch.ones_like(rows)
    torch.testing.assert_close(lse[0, :, 0].cpu(), count.float().log(), atol=1e-4, rtol=0)
