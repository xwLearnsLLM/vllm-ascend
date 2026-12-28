"""Select the QSFA launch path for the installed CATLASS ABI."""

from flashinfer import config
from .runner import _core_counts, _python_dispatch, _runner, _supports_flat_abi


def run(q, kv, indices, table, lengths, offsets, scale, causal):
    """Prefer native host dispatch when the tensor and CATLASS ABI permit it."""
    # The device prefix lookup is specialized to an 11-bit search.
    if tuple(indices.shape) != (q.shape[0], 1, 2048):
        raise ValueError("expected sparse_indices[T,1,2048]")
    import torch

    if kv.dtype != torch.float8_e4m3fn:
        raise ValueError("expected float8_e4m3fn KV")
    if q.dtype == torch.float16:
        return _paged_attention(q, kv, indices, table, lengths, offsets, scale, causal)
    if config.jit_disabled():
        raise RuntimeError("Kimi QSFA requires CATLASS DSL JIT")
    tensors = q, kv, indices, table, lengths, offsets
    if _supports_flat_abi() and all(type(value) is torch.Tensor for value in tensors):
        return _runner().run(*tensors, scale, causal, *_core_counts(q.device))
    return _python_dispatch(*tensors, indices, scale, causal)


def _paged_attention(q, kv, indices, table, lengths, ends, scale, causal):
    """Decode only selected rows on device for types outside the fused BF16/FP8 ABI."""
    import torch

    t, h, _ = q.shape
    rows = torch.arange(t, dtype=torch.int32, device=q.device)
    batch = (rows[:, None] >= ends[None, :]).sum(dim=1).long()
    visible = lengths.index_select(0, batch)
    if causal:
        visible = (visible + rows + 1 - ends.index_select(0, batch)).clamp_min(0)
    cache = kv.view(torch.uint8).reshape(-1, 656)
    # Decode E4M3FN by byte value. This avoids relying on device FP8 cast support.
    lookup = torch.arange(256, dtype=torch.int32, device="cpu").byte().view(torch.float8_e4m3fn).float().to(q.device)
    output = q.new_empty((t, h, 512))
    lse = q.new_empty((t, h), dtype=torch.float32)
    # Bound the temporary KV gather independently of the number of physical pages.
    for start in range(0, t, 8):
        part = slice(start, start + 8)
        ids = indices[part, 0]
        valid = (ids >= 0) & (ids < visible[part, None])
        safe = ids.masked_fill(~valid, 0)
        pages = table.index_select(0, batch[part]).gather(1, (safe // 128).long())
        address = (pages * 128 + safe % 128).masked_fill(~valid, 0)
        packed = cache.index_select(0, address.flatten().long()).view(*ids.shape, 656)
        raw = packed[..., :512].contiguous()
        codes = lookup.index_select(0, raw.flatten().int()).view(raw.shape)
        scales = packed[..., 640:].contiguous().view(torch.float32)
        values = (codes.unflatten(-1, (4, 128)) * scales.unsqueeze(-1)).flatten(-2)
        # Padding may gather an unused slot containing NaNs. Zero it before PV.
        values = values.masked_fill(~valid[..., None], 0)
        rope = packed[..., 512:640].contiguous().view(q.dtype).float()
        keys = torch.cat((values, rope), dim=-1)
        scores = torch.bmm(q[part].float(), keys.transpose(1, 2)) * scale
        scores = scores.masked_fill(~valid[:, None, :], -torch.inf)
        empty = ~valid.any(dim=1, keepdim=True)
        peak = scores.amax(dim=-1).masked_fill(empty, 0.0)
        weights = (scores - peak[..., None]).exp()
        total = weights.sum(dim=-1).masked_fill(empty, 1.0)
        output[part] = torch.bmm(weights, values) / total[..., None]
        lse[part] = (peak + total.log()).masked_fill(empty, torch.inf)
    return output, lse.unsqueeze(0)
