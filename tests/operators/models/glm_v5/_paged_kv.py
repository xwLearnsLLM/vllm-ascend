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
