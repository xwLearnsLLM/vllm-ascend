# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Independent CPU autograd oracle and deterministic Ascend950 acceptance inputs for SFAG."""


def _autograd_single(torch, query, key, value, qr, kr, indices, dy, scale):
    q = query.float().requires_grad_()
    k = key.float().requires_grad_()
    v = value.float().requires_grad_()
    leaves = [q, k, v]
    if qr is not None:
        q_r = qr.float().requires_grad_()
        k_r = kr.float().requires_grad_()
        leaves.extend([q_r, k_r])
    else:
        q_r = k_r = None

    rows, kv_rows = q.shape[0], k.shape[0]
    topk = indices.shape[-1]
    safe = indices.clamp(min=0)
    valid = (indices >= 0) & (indices < kv_rows)
    row_idx = torch.arange(rows, device=indices.device)[:, None]
    causal = safe <= (kv_rows - rows + row_idx)
    mask = valid & causal

    sel_k = k[safe.reshape(-1), 0].view(rows, topk, -1)
    sel_v = v[safe.reshape(-1), 0].view(rows, topk, -1)
    scores = torch.einsum("shd,skd->shk", q, sel_k)
    if q_r is not None:
        sel_kr = k_r[safe.reshape(-1), 0].view(rows, topk, -1)
        scores = scores + torch.einsum("shd,skd->shk", q_r, sel_kr)
    scores = (scores * scale).masked_fill(~mask[:, None, :], float("-inf"))
    smax = scores.amax(dim=-1, keepdim=True)
    probs = torch.where(mask[:, None, :], torch.exp(scores - smax), torch.zeros_like(scores))
    ssum = probs.sum(dim=-1, keepdim=True)
    weights = torch.where(ssum > 0, probs / ssum.clamp(min=1e-30), torch.zeros_like(probs))
    out = torch.einsum("shk,skd->shd", weights, sel_v)
    out.backward(dy.float())
    grads = [leaf.grad.to(query.dtype) for leaf in leaves]
    return out.detach().to(query.dtype), smax.squeeze(-1).detach(), ssum.squeeze(-1).detach(), grads


def sample(
    torch,
    torch_npu,
    *,
    dtype="bfloat16",
    layout="BSND",
    heads=64,
    rows=3,
    kv_rows=1056,
    topk=1024,
    rope=True,
):
    rng = torch.Generator().manual_seed(20261217 + heads + topk + int(rope))
    tdtype = getattr(torch, dtype)
    scale = (576 if rope else 512) ** -0.5

    def rand(shape):
        return (torch.randn(shape, generator=rng) * 0.25).to(tdtype)

    def dev(tensor):
        return torch_npu.npu_format_cast(tensor.npu(), 2)

    q = rand((1, rows, heads, 512))
    k = rand((1, kv_rows, 1, 512))
    v = k.clone()
    dy = rand(q.shape)
    qr = rand((1, rows, heads, 64)) if rope else None
    kr = rand((1, kv_rows, 1, 64)) if rope else None
    base_idx = torch.randperm(topk, generator=rng, dtype=torch.int32).repeat(rows, 1)
    base_idx[:, -1] = base_idx[:, 0]
    indices = base_idx.view(1, rows, 1, topk)

    out, smax, ssum, grads = _autograd_single(
        torch,
        q[0],
        k[0],
        v[0],
        qr[0] if rope else None,
        kr[0] if rope else None,
        base_idx,
        dy[0],
        scale,
    )
    attn_out = out.unsqueeze(0)
    smax = smax.unsqueeze(0).unsqueeze(1)
    ssum = ssum.unsqueeze(0).unsqueeze(1)
    dq = grads[0].unsqueeze(0)
    dk = grads[1].unsqueeze(0)
    dv = grads[2].unsqueeze(0)
    dqr = grads[3].unsqueeze(0) if rope else torch.empty(0, dtype=tdtype)
    dkr = grads[4].unsqueeze(0) if rope else torch.empty(0, dtype=tdtype)
    dsinks = torch.empty(0, dtype=torch.float32)

    options = dict(layout="BSND")
    if rope:
        options.update(query_rope=dev(qr), key_rope=dev(kr))
    args = (dev(q), dev(k), dev(v), dev(indices), dev(dy), dev(attn_out), dev(smax), dev(ssum), scale, 1)
    return args, options, (dq, dk, dv, dqr, dkr, dsinks)


CASE_PARAMETERS = (
    dict(dtype="bfloat16", layout="BSND", heads=64, rows=3, kv_rows=2080, topk=2048, rope=True),
    dict(dtype="float16", layout="BSND", heads=64, rows=2, kv_rows=1056, topk=1024, rope=False),
)
TOLERANCES = ((0.005, 0.015),) * 6
