"""Independent CPU oracle and numerical fixtures for glm_v5.lightning_indexer."""

CASE_PARAMETERS = (
    dict(dtype="float16", packed=False, sparse_mode=1, return_value=False, n_head=32, head_dim=128, topk_length=2048),
    dict(dtype="bfloat16", packed=True, sparse_mode=1, return_value=False, n_head=32, head_dim=128, topk_length=2048),
    dict(dtype="bfloat16", packed=False, sparse_mode=1, return_value=True, n_head=32, head_dim=128, topk_length=2048),
    dict(dtype="float16", packed=True, sparse_mode=1, return_value=True, n_head=32, head_dim=128, topk_length=2048),
    dict(dtype="bfloat16", packed=False, sparse_mode=0, return_value=False, n_head=32, head_dim=128, topk_length=2048),
    dict(dtype="float16", packed=True, sparse_mode=0, return_value=True, n_head=32, head_dim=128, topk_length=2048),
    dict(dtype="bfloat16", packed=False, sparse_mode=1, return_value=True, n_head=64, head_dim=64, topk_length=512),
    dict(dtype="float16", packed=False, sparse_mode=0, return_value=True, n_head=16, head_dim=256, topk_length=128),
)
TOLERANCES = ((0, 0), (0, 0))


def golden(
    torch,
    query,
    key,
    weights,
    *,
    actual_seq_lengths_query=None,
    actual_seq_lengths_key=None,
    layout="BSND",
    topk_length=2048,
    sparse_mode=1,
    return_value=False,
):
    """Independent CPU reference for full-visible (0) or right-aligned causal (1) ReLU(QK) TopK."""
    if layout not in ("BSND", "TND"):
        raise ValueError("supported layouts are BSND and TND")
    if type(sparse_mode) is not int or sparse_mode not in (0, 1):
        raise ValueError("reference supports sparse_mode in (0, 1)")

    q_cpu = query.cpu().to(torch.float32)
    k_cpu = key.cpu().to(torch.float32)
    w_cpu = weights.cpu().to(torch.float32)
    packed = layout == "TND"

    def _run_segments(q_2d, k_2d, w_2d, q_ends, k_ends):
        out_idx = torch.full((q_2d.shape[0], 1, topk_length), -1, dtype=torch.int32)
        out_val = (
            torch.full((q_2d.shape[0], 1, topk_length), float("-inf"), dtype=torch.float32) if return_value else None
        )
        q_start = k_start = 0
        for q_end, k_end in zip(q_ends, k_ends):
            q_len = q_end - q_start
            k_len = k_end - k_start
            k_seg = k_2d[k_start:k_end, 0, :]
            for row in range(q_len):
                visible = k_len if sparse_mode == 0 else max(0, min(k_len, k_len - q_len + row + 1))
                if visible == 0:
                    continue
                q_row = q_2d[q_start + row]
                w_row = w_2d[q_start + row, :, None]
                scores = torch.cat([((q_row @ block.T).relu() * w_row).sum(0) for block in k_seg[:visible].split(8192)])
                take = min(topk_length, visible)
                top = scores.argsort(descending=True, stable=True)[:take]
                out_idx[q_start + row, 0, :take] = top.to(torch.int32)
                if out_val is not None:
                    out_val[q_start + row, 0, :take] = scores.index_select(0, top)
            q_start, k_start = q_end, k_end
        return out_idx, (out_val.to(query.dtype) if out_val is not None else None)

    empty_values = torch.empty((0,), dtype=query.dtype)
    if packed:
        if actual_seq_lengths_query is None:
            q_ends = (q_cpu.shape[0],)
            k_ends = (k_cpu.shape[0],)
        else:
            q_seq = (
                actual_seq_lengths_query.cpu().tolist()
                if hasattr(actual_seq_lengths_query, "tolist")
                else actual_seq_lengths_query
            )
            k_seq = (
                actual_seq_lengths_key.cpu().tolist()
                if hasattr(actual_seq_lengths_key, "tolist")
                else actual_seq_lengths_key
            )
            q_ends = tuple(int(v) for v in q_seq)
            k_ends = tuple(int(v) for v in k_seq)
        out_idx, out_val = _run_segments(q_cpu, k_cpu, w_cpu, q_ends, k_ends)
        return out_idx, (out_val if return_value else empty_values)

    idx_batches = []
    val_batches = []
    for b in range(q_cpu.shape[0]):
        out_idx, out_val = _run_segments(q_cpu[b], k_cpu[b], w_cpu[b], (q_cpu.shape[1],), (k_cpu.shape[1],))
        idx_batches.append(out_idx)
        if return_value:
            val_batches.append(out_val)
    return torch.stack(idx_batches, dim=0), (torch.stack(val_batches, dim=0) if return_value else empty_values)


def sample(
    torch,
    torch_npu,
    *,
    dtype,
    packed,
    sparse_mode=1,
    return_value=False,
    n_head=32,
    head_dim=128,
    topk_length=2048,
):
    prefix = () if packed else (1,)
    s1 = 1024 if topk_length < 2048 else 8192
    s2 = 4096 if topk_length < 2048 else 32768
    shape = (*prefix, s1)
    torch_dtype = getattr(torch, dtype)
    q = torch.zeros((*shape, n_head, head_dim), dtype=torch_dtype)
    k = torch.zeros((*prefix, s2, 1, head_dim), dtype=torch_dtype)
    w = torch.ones((*shape, n_head), dtype=torch_dtype)
    keys = torch.arange(topk_length, dtype=torch.int32)
    visible = keys.expand(s1, -1).reshape(*shape, 1, topk_length)
    expected_values = (
        torch.zeros((*shape, 1, topk_length), dtype=torch_dtype)
        if return_value
        else torch.empty((0,), dtype=torch_dtype)
    )
    layout = "TND" if packed else "BSND"
    options = dict(layout=layout, topk_length=topk_length, sparse_mode=sparse_mode, return_value=return_value)
    return tuple(torch_npu.npu_format_cast(t.npu(), 2) for t in (q, k, w)), options, (visible, expected_values)
