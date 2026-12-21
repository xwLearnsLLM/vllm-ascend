"""CPU reference helpers and deterministic test cases for deepseek_v4_1.mixed_quant_sparse_flash_mla."""


def dequant_ori_528(records):
    """Dequantize 528B FP8 (group32) original KV records [..., 528] -> float32 [..., 512]."""
    import torch

    flat = records.reshape(-1, 528)
    data = flat[:, :512].view(torch.float8_e4m3fn).to(torch.float32)
    scales = flat[:, 512:528].view(torch.float8_e8m0fnu).to(torch.float32)
    out = data.reshape(-1, 16, 32) * scales.unsqueeze(-1)
    return out.reshape(*records.shape[:-1], 512)


def dequant_cmp_288(records):
    """Dequantize 288B FP4 (group16) compressed KV records [..., 288] -> float32 [..., 512]."""
    import torch

    flat = records.reshape(-1, 288).to(torch.int32)
    raw = flat[:, :256]
    lo = raw & 0x0F
    hi = (raw >> 4) & 0x0F

    def _fp4_e2m1(nibble):
        sign = torch.where((nibble & 8) != 0, -1.0, 1.0)
        mag = nibble & 7
        val = torch.where(
            mag < 2,
            mag.to(torch.float32) * 0.5,
            torch.where(
                mag < 4,
                (mag - 2).to(torch.float32) * 0.5 + 1.0,
                torch.where(mag < 6, (mag - 4).to(torch.float32) + 2.0, (mag - 6).to(torch.float32) * 2.0 + 4.0),
            ),
        )
        return sign * val

    vals = torch.stack((_fp4_e2m1(lo), _fp4_e2m1(hi)), dim=-1).reshape(-1, 32, 16)
    scales = flat[:, 256:288].to(torch.uint8).view(torch.float8_e4m3fn).to(torch.float32)
    out = vals * scales.unsqueeze(-1)
    return out.reshape(*records.shape[:-1], 512)


def golden(
    torch,
    q,
    ori_kv,
    cmp_kv=None,
    cmp_sparse_indices=None,
    ori_block_table=None,
    cmp_block_table=None,
    cu_seqlens_q=None,
    cu_seqlens_ori_kv=None,
    cu_seqlens_cmp_kv=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    cmp_topk_length=None,
    sinks=None,
    *,
    cmp_ratio=1,
    ori_mask_mode=4,
    ori_win_left=127,
    ori_win_right=0,
    softmax_scale=None,
    return_softmax_lse=False,
):
    """Independent CPU float32 golden for TND + PA_BBND SWA/CSA."""
    scale = 512**-0.5 if softmax_scale is None else float(softmax_scale)
    t_total, heads, _ = q.shape
    num_seqs = len(cu_seqlens_q) - 1 if cu_seqlens_q is not None else len(seqused_q)
    q_lens = (
        [int(cu_seqlens_q[i + 1] - cu_seqlens_q[i]) for i in range(num_seqs)]
        if cu_seqlens_q is not None
        else [int(x) for x in seqused_q.tolist()]
    )
    ori_lens = (
        [int(cu_seqlens_ori_kv[i + 1] - cu_seqlens_ori_kv[i]) for i in range(num_seqs)]
        if cu_seqlens_ori_kv is not None
        else [int(x) for x in seqused_ori_kv.tolist()]
    )
    ori_page_size = int(ori_kv.shape[1])
    ori_f = dequant_ori_528(ori_kv.cpu()).reshape(-1, 512)
    cmp_f = dequant_cmp_288(cmp_kv.cpu()).reshape(-1, 512) if cmp_kv is not None else None
    cmp_page_size = int(cmp_kv.shape[1]) if cmp_kv is not None else 1

    out = torch.zeros((t_total, heads, 512), dtype=torch.float32)
    lse = torch.zeros((t_total, heads), dtype=torch.float32)
    q_cpu = q.cpu().to(torch.float32)
    sinks_cpu = sinks.cpu().to(torch.float32) if sinks is not None else None

    q_off = 0
    for b in range(num_seqs):
        ql = q_lens[b]
        kl = ori_lens[b]
        for r in range(ql):
            row = q_off + r
            hi = kl - ql + r + 1
            if ori_mask_mode == 4:
                lo = max(0, hi - (ori_win_left + 1))
                hi_r = min(kl, hi + max(0, ori_win_right))
            elif ori_mask_mode == 3:
                lo, hi_r = 0, hi
            else:
                lo, hi_r = 0, kl
            ori_pos = torch.arange(lo, hi_r, dtype=torch.long)
            ori_phys = ori_block_table[b, ori_pos // ori_page_size].cpu().long() * ori_page_size + (
                ori_pos % ori_page_size
            )
            kv_list = [ori_f[ori_phys]]
            if cmp_f is not None and cmp_sparse_indices is not None:
                k_cnt = (
                    int(cmp_topk_length[row].item())
                    if cmp_topk_length is not None
                    else int(cmp_sparse_indices.shape[1])
                )
                c_idx = cmp_sparse_indices[row, :k_cnt].cpu().long()
                c_idx = c_idx[c_idx >= 0]
                if c_idx.numel() > 0:
                    c_phys = cmp_block_table[b, c_idx // cmp_page_size].cpu().long() * cmp_page_size + (
                        c_idx % cmp_page_size
                    )
                    kv_list.append(cmp_f[c_phys])
            kv_all = torch.cat(kv_list, dim=0)
            scores = (q_cpu[row] @ kv_all.T) * scale
            if sinks_cpu is not None:
                scores_sink = torch.cat([scores, sinks_cpu.unsqueeze(-1)], dim=-1)
                m = scores_sink.max(dim=-1, keepdim=True).values
                exp_all = torch.exp(scores_sink - m)
                denom = exp_all.sum(dim=-1, keepdim=True)
                probs = exp_all[:, :-1] / denom
                lse[row] = m.squeeze(-1) + torch.log(denom.squeeze(-1))
            else:
                m = scores.max(dim=-1, keepdim=True).values
                exp_all = torch.exp(scores - m)
                denom = exp_all.sum(dim=-1, keepdim=True)
                probs = exp_all / denom
                lse[row] = m.squeeze(-1) + torch.log(denom.squeeze(-1))
            out[row] = probs @ kv_all
        q_off += ql
    out_typed = out.to(q.dtype)
    if return_softmax_lse:
        return out_typed, lse
    return out_typed, torch.empty((0,), dtype=torch.float32)
