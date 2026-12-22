# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Independent CPU autograd oracle and deterministic Ascend950 acceptance inputs for SMLAG."""


def _visible_cmp_rows(q_pos, rows, cmp_rows, cmp_ratio, cmp_residual_kv):
    # Right-align queries in the uncompressed timeline and count complete KV groups.
    end = cmp_rows * cmp_ratio + cmp_residual_kv - rows + q_pos + 1
    return (end // cmp_ratio).clamp(0, cmp_rows)


def _autograd_single(torch, query, ori_kv, cmp_kv, rope_tensors, indices, dy, scale, cmp_ratio, cmp_residual_kv=0):
    q = query.float().requires_grad_()
    ori = ori_kv.float().requires_grad_()
    cmp = cmp_kv.float().requires_grad_()
    leaves = [q, ori, cmp]
    if rope_tensors:
        qr = rope_tensors[0].float().requires_grad_()
        okr = rope_tensors[1].float().requires_grad_()
        ckr = rope_tensors[2].float().requires_grad_()
        leaves.extend([qr, okr, ckr])
    else:
        qr = okr = ckr = None

    rows = q.shape[0]
    ori_rows = ori.shape[0]
    cmp_rows = cmp.shape[0]
    topk = indices.shape[-1]

    ori_pos = torch.arange(ori_rows, device=q.device)[None, :]
    q_pos = torch.arange(rows, device=q.device)[:, None]
    ori_diag = ori_rows - rows + q_pos
    ori_mask = (ori_pos <= ori_diag) & (ori_pos >= ori_diag - 127)
    ori_scores = torch.einsum("shd,kd->shk", q, ori[:, 0])
    if qr is not None:
        ori_scores = ori_scores + torch.einsum("shd,kd->shk", qr, okr[:, 0])
    ori_scores = (ori_scores * scale).masked_fill(~ori_mask[:, None, :], float("-inf"))

    # The 128-token sliding window applies only to the original KV bank.
    visible = _visible_cmp_rows(q_pos, rows, cmp_rows, cmp_ratio, cmp_residual_kv)
    slots = torch.arange(topk, device=q.device)[None, :]
    valid_prefix = (indices < 0).cumsum(dim=1) == 0
    cmp_mask = (slots < visible) & valid_prefix & (indices < visible)
    safe = indices.masked_fill(~cmp_mask, 0)
    sel_cmp = cmp[safe.reshape(-1), 0].view(rows, topk, -1)
    cmp_scores = torch.einsum("shd,skd->shk", q, sel_cmp)
    if qr is not None:
        sel_ckr = ckr[safe.reshape(-1), 0].view(rows, topk, -1)
        cmp_scores = cmp_scores + torch.einsum("shd,skd->shk", qr, sel_ckr)
    cmp_scores = (cmp_scores * scale).masked_fill(~cmp_mask[:, None, :], float("-inf"))

    joint = torch.cat([ori_scores, cmp_scores], dim=-1)
    lse = torch.logsumexp(joint, dim=-1)
    probs = torch.softmax(joint, dim=-1)
    p_ori, p_cmp = probs.split([ori_rows, topk], dim=-1)
    out = torch.einsum("shk,kd->shd", p_ori, ori[:, 0]) + torch.einsum("shk,skd->shd", p_cmp, sel_cmp)
    out.backward(dy.float())
    cmp_l1 = p_cmp.mean(dim=1, keepdim=True).detach().float()
    grads = [leaf.grad.to(query.dtype) for leaf in leaves]
    return out.detach().to(query.dtype), lse.detach().float(), cmp_l1, grads


def sample(
    torch,
    torch_npu,
    *,
    dtype="bfloat16",
    layout="BSND",
    heads=64,
    rows=3,
    ori_rows=140,
    cmp_rows=132,
    topk=128,
    cmp_ratio=4,
    cmp_residual_kv=0,
    rope=False,
):
    if not 0 <= cmp_residual_kv < cmp_ratio:
        raise ValueError("cmp_residual_kv must be in [0, cmp_ratio)")
    rng = torch.Generator().manual_seed(20261218 + heads + topk + cmp_ratio + int(rope))
    tdtype = getattr(torch, dtype)
    scale = (576 if rope else 512) ** -0.5

    def rand(shape):
        return (torch.randn(shape, generator=rng) * 0.2).to(tdtype)

    def dev(tensor):
        return torch_npu.npu_format_cast(tensor.npu(), 2)

    q = rand((1, rows, heads, 512))
    ori = rand((1, ori_rows, 1, 512))
    cmp = rand((1, cmp_rows, 1, 512))
    dy = rand(q.shape)
    qr = rand((1, rows, heads, 64)) if rope else None
    okr = rand((1, ori_rows, 1, 64)) if rope else None
    ckr = rand((1, cmp_rows, 1, 64)) if rope else None
    # Generate descending valid indices per row, with a duplicate at the end and -1 padding.
    visible = _visible_cmp_rows(torch.arange(rows)[:, None], rows, cmp_rows, cmp_ratio, cmp_residual_kv)
    count = visible.clamp(max=topk)
    slots = torch.arange(topk)[None, :]
    base_idx = (count - 1 - slots).clamp_min(-1)
    base_idx = torch.where((count >= 2) & (slots == count - 1), count - 1, base_idx).int()
    indices = base_idx.view(1, rows, 1, topk)

    out, lse, cmp_l1, grads = _autograd_single(
        torch,
        q[0],
        ori[0],
        cmp[0],
        (qr[0], okr[0], ckr[0]) if rope else (),
        base_idx,
        dy[0],
        scale,
        cmp_ratio,
        cmp_residual_kv,
    )
    attn_out = out.unsqueeze(0)
    lse = lse.unsqueeze(0).unsqueeze(1)
    cmp_l1 = cmp_l1.unsqueeze(0)
    dq = grads[0].unsqueeze(0)
    dori = grads[1].unsqueeze(0)
    dcmp = grads[2].unsqueeze(0)
    dsinks = torch.empty(0, dtype=torch.float32)
    ori_l1 = torch.empty(0, dtype=torch.float32)
    dqr = grads[3].unsqueeze(0) if rope else torch.empty(0, dtype=tdtype)
    dori_r = grads[4].unsqueeze(0) if rope else torch.empty(0, dtype=tdtype)
    dcmp_r = grads[5].unsqueeze(0) if rope else torch.empty(0, dtype=tdtype)

    options = dict(layout_q="BSND", layout_kv="BSND")
    if cmp_ratio == 4:
        options["cmp_residual_kv"] = dev(torch.tensor([cmp_residual_kv], dtype=torch.int32))
    if rope:
        options.update(query_rope=dev(qr), ori_key_rope=dev(okr), cmp_key_rope=dev(ckr))
    args = (dev(q), dev(dy), dev(attn_out), dev(lse), dev(ori), dev(cmp), dev(indices), scale, cmp_ratio)
    return args, options, (dq, dori, dcmp, dsinks, ori_l1, cmp_l1, dqr, dori_r, dcmp_r)


CASE_PARAMETERS = (
    dict(
        dtype="bfloat16", layout="BSND", heads=64, rows=3, ori_rows=140, cmp_rows=132, topk=128, cmp_ratio=4, rope=False
    ),
    dict(
        dtype="bfloat16", layout="BSND", heads=64, rows=3, ori_rows=140, cmp_rows=132, topk=128, cmp_ratio=4, rope=True
    ),
    dict(
        dtype="float16", layout="BSND", heads=64, rows=2, ori_rows=140, cmp_rows=132, topk=128, cmp_ratio=4, rope=False
    ),
)
TOLERANCES = ((0.005, 0.015),) * 9
