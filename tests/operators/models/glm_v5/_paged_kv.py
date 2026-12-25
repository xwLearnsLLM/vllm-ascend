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


def check_long_partition(torch, op, monkeypatch, *, csa):
    """A ragged batch crossing the old 8192-row boundary still issues one mixed launch."""
    from flashinfer.catlass_dsl._launcher import PreparedLaunch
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
    ids[:, 0] = rows  # Only the last visible token, including beyond row 8191.
    kv_lengths = lengths.npu()
    args = (pages, table, table, ids.npu(), kv_lengths, kv_lengths) if csa else (ids.npu(), table, kv_lengths)
    launches = []
    submit = PreparedLaunch.__call__

    def record(self, *args, block_num):
        launches.append(block_num)
        return submit(self, *args, block_num=block_num)

    monkeypatch.setattr(PreparedLaunch, "__call__", record)
    y, lse = op(query, pages, *args, cu_seqlens_q=offsets.npu(), return_softmax_lse=True)
    assert len(launches) == 1
    expected = torch.repeat_interleave(physical + 1, lengths).bfloat16()
    assert torch.equal(y[:, 0, 0].cpu(), expected)
    # Zero logits: Z is one sparse candidate plus the visible ORI window for CSA.
    count = rows.clamp_max(127) + 2 if csa else torch.ones_like(rows)
    torch.testing.assert_close(lse[0, :, 0].cpu(), count.float().log(), atol=1e-4, rtol=0)


def check_eager_dispatch(device_runtime, op, warm, live, monkeypatch):
    """No native format adapter, no cached input pointers and no reused output buffers."""
    import pytest

    from flashinfer.operators import runtime
    from flashinfer.runtime import DispatchError, clear_dispatch_cache
    from flashinfer.runtime import signature as signatures

    torch, torch_npu = device_runtime
    monkeypatch.setenv("FLASHINFER_NPU_DISABLE_FASTPATH", "0")
    monkeypatch.setenv("FLASHINFER_NPU_DISABLE_DISPATCH_CACHE", "0")
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    monkeypatch.setattr(signatures, "_batch_format_query", None)
    clear_dispatch_cache()
    requests = []
    signature = runtime.signature

    def record(name, *args, **kwargs):
        requests.append(name)
        return signature(name, *args, **kwargs)

    monkeypatch.setattr(runtime, "signature", record)
    options = dict(backend="catlass_dsl", softmax_scale=0.0625, return_softmax_lse=True)
    with torch.inference_mode():
        first = op(*warm, **options)
        actual = op(*live, **options)
        assert requests == ["glm_v5." + op.__name__]
        assert not torch.equal(first[0], actual[0])
        for previous, current in zip(first, actual):
            assert previous.data_ptr() != current.data_ptr()
            assert torch_npu.get_npu_format(current) == 2
        with monkeypatch.context() as standard:
            standard.setenv("FLASHINFER_NPU_DISABLE_FASTPATH", "1")
            expected = op(*live, **options)
        assert len(requests) == 2
        assert all(torch.equal(x, y) for x, y in zip(actual, expected))

        # Same dimensions, different strides: do not reuse a successful validation.
        bad_query = live[0].transpose(0, 1).contiguous().transpose(0, 1)
        with pytest.raises(ValueError, match="contiguous"):
            op(bad_query, *live[1:], **options)
        with pytest.raises(ValueError, match="softmax_scale"):
            op(*live, **dict(options, softmax_scale=float("nan")))
        monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "1")
        with pytest.raises(DispatchError, match="FLASHINFER_NPU_JIT_DISABLE"):
            op(*live, **options)
