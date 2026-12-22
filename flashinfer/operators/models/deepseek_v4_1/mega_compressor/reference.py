"""PyTorch reference for MegaCompressor, using logical ND weights on CPU."""

import torch


def query_inputs(tokens, seed):
    generator = torch.Generator().manual_seed(seed + tokens)

    def unit_rows(rows, columns):
        values = torch.randn((rows, columns), generator=generator)
        return (values / values.abs().amax(dim=-1, keepdim=True)).bfloat16()

    x = torch.randn((tokens, 5120), generator=generator).bfloat16()
    qr = unit_rows(tokens, 1280)
    # Construct the caller's INT8 matrix before converting its physical layout.
    weights = torch.randint(-127, 128, (1280, 4096), dtype=torch.int8, generator=generator)
    scales = (torch.rand(4096, generator=generator) + 0.5) / (127 * 1280**0.5)
    w_w = (torch.randn((32, 5120), generator=generator) / 5120**0.5).bfloat16()
    angles = torch.rand((tokens, 64), generator=generator)
    return x, qr, weights, scales, w_w, angles.sin(), angles.cos()


def device_inputs(inputs, torch_npu):
    tensors = [item.npu() if item is not None else None for item in inputs]
    tensors[2] = torch_npu.npu_format_cast(tensors[2], 29)
    return tuple(tensors)


def _rope(tensor, sin, cos):
    tail = tensor[..., -64:].float()
    rotated = torch.empty_like(tail)
    rotated[..., ::2] = -tail[..., 1::2]
    rotated[..., 1::2] = tail[..., ::2]
    return torch.cat((tensor[..., :-64].float(), tail * cos + rotated * sin), dim=-1)


def _rms(tensor, weight, eps):
    values = tensor.bfloat16().float()
    return (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps) * weight.float()).bfloat16()


def golden(
    x,
    qr,
    wq_b,
    wq_b_scale,
    w_w,
    rope_sin,
    rope_cos,
    wkv,
    wgate,
    state_cache,
    norm_weight,
    w_k,
    norm_weight_k,
    cache_index,
    index_kv_cache,
    index_kv_descale_cache,
    long_kv_cache,
    state_block_table,
    cu_seqlens,
    seqused=None,
    start_pos=None,
    ape=None,
    *,
    softmax_scale=128**-0.5,
    norm_eps=1e-6,
):
    """Return the three outputs and four updated caches, preserving the input snapshots."""
    tokens = x.size(0)
    amax = qr.float().abs().amax(-1, keepdim=True)
    multiplier = 127 / torch.where(amax > 0, amax, 1.0)
    activation = (qr.float() * multiplier).round().clamp(-127, 127).int()
    projection = (activation @ wq_b.int()).float() * (multiplier.reciprocal() * wq_b_scale)
    query = projection.bfloat16().view(tokens, 32, 128)
    query = _rope(query, rope_sin[:, None], rope_cos[:, None]).bfloat16().float()
    q_scale = (query.abs().amax(-1) / 127).clamp_min(2**-24).half()
    q = (query / q_scale.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
    weights = (x.float() @ w_w.float().T).bfloat16().float() * (softmax_scale / 32**0.5)

    values = x.float() @ wkv.float().T
    gates = x.float() @ wgate.float().T
    state = state_cache.clone()
    latent = torch.zeros((tokens, 512), dtype=torch.bfloat16)
    # Read each pair in logical order so an old prefix survives ring wraparound.
    for batch, block in enumerate(state_block_table.tolist()):
        base = int(cu_seqlens[batch])
        used = int(seqused[batch]) if seqused is not None else int(cu_seqlens[batch + 1]) - base
        start = int(start_pos[batch]) if start_pos is not None else 0
        for offset in range(used):
            pos = start + offset
            row = base + offset
            slot = pos % state.size(1)
            state[block, slot, :512] = values[row]
            state[block, slot, 512:] = gates[row] if ape is None else gates[row] + ape[pos % 2]
            if pos % 2:
                pair = state[block, [(pos - 1) % state.size(1), slot]]
                pooled = (pair[:, :512] * pair[:, 512:].softmax(dim=0)).sum(dim=0)
                latent[row] = _rms(pooled, norm_weight, 1e-6)

    projected_key = _rms(latent.float() @ w_k.float().T, norm_weight_k, norm_eps)
    key = _rope(projected_key, rope_sin, rope_cos)
    # The device measures BF16 peaks but divides the unrounded FP32 RoPE tail.
    scale = (key.bfloat16().float().abs().amax(-1, keepdim=True) / 127).clamp_min(1e-12)
    quantized = (key / scale).clamp(-127, 127).trunc().to(torch.int8)
    long_kv = _rope(latent, rope_sin, rope_cos).bfloat16()
    targets = (index_kv_cache.clone(), index_kv_descale_cache.clone(), long_kv_cache.clone())
    valid = cache_index[:, 0] >= 0
    blocks, slots = cache_index[valid].long().unbind(dim=1)
    for cache, data in zip(targets, (quantized, scale.half(), long_kv)):
        cache[blocks, slots] = data[valid].reshape(-1, *cache.shape[2:])
    return (q, q_scale, weights), (state, *targets)
