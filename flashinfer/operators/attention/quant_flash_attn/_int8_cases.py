"""Paged INT8 numerical cases with an independent CPU reference."""

from itertools import accumulate
import math

CASE_PARAMETERS = (
    dict(q_lengths=(1,), kv_lengths=(513,), dim=256, layout="PA_NZ"),
    dict(q_lengths=(31, 32), kv_lengths=(257, 193), dim=128, layout="PA_BNBD"),
    dict(q_lengths=(32,), kv_lengths=(623,), dim=256, layout="PA_BBND"),
    dict(q_lengths=(2, 49), kv_lengths=(175, 1025), dim=256, layout="PA_NZ", page=1024),
)
TOLERANCES = ((0.0078125, 0.008), (0.001, 0.001))


def sample(torch, torch_npu, *, q_lengths, kv_lengths, dim, layout, page=128):
    from flashinfer import quant_flash_attn_metadata

    device = torch.device("npu", torch.npu.current_device())
    heads, kv_heads = 4, 2
    q_count = sum(q_lengths)
    scales = (0.125, 0.125, 0.125)
    softmax_scale = dim**-0.5
    page_counts = [(length + page - 1) // page for length in kv_lengths]
    n_pages = sum(page_counts)
    table = torch.zeros((len(kv_lengths), max(page_counts)), dtype=torch.int32)
    value = torch.arange(n_pages * kv_heads * page * dim).reshape(n_pages, kv_heads, page, dim) % 15 - 7
    value = value.to(torch.int8)

    output = torch.empty((q_count, heads, dim), dtype=torch.float64)
    lse = torch.empty((heads, q_count), dtype=torch.float64)
    page_end, offset = n_pages, 0
    # Every key has the same score. INT8 P represents exp(score - max) exactly
    # at scale 127, so the causal CPU reference reduces to an ordinary mean.
    score = dim * scales[0] * scales[1] * softmax_scale
    for batch, (q_len, kv_len, count) in enumerate(zip(q_lengths, kv_lengths, page_counts)):
        indices = torch.arange(page_end - 1, page_end - count - 1, -1, dtype=torch.int32)
        page_end -= count
        table[batch, :count] = indices
        ordered = value[indices.to(torch.long)].transpose(1, 2).reshape(-1, kv_heads, dim)
        for idx in range(q_len):
            visible = kv_len - q_len + idx + 1
            output[offset + idx] = (ordered[:visible].double().mean(0) * scales[2]).repeat_interleave(2, dim=0)
            lse[:, offset + idx] = math.log(visible) + score
        offset += q_len

    key = torch.ones_like(value)
    if layout == "PA_NZ":
        key, value = (tensor.unflatten(-1, (dim // 32, 32)).transpose(2, 3).contiguous() for tensor in (key, value))
    elif layout == "PA_BBND":
        key, value = (tensor.transpose(1, 2).contiguous() for tensor in (key, value))
    cu_q = torch.tensor((0, *accumulate(q_lengths)), dtype=torch.int32, device=device)
    used_kv = torch.tensor(kv_lengths, dtype=torch.int32, device=device)
    common = dict(
        quant_mode=12, max_seqlen_q=max(q_lengths), max_seqlen_kv=max(kv_lengths), layout_kv=layout, mask_mode=3
    )
    schedule = quant_flash_attn_metadata(heads, kv_heads, dim, cu_q, used_kv, **common)
    args = (
        torch.ones((q_count, heads, dim), dtype=torch.int8, device=device),
        torch_npu.npu_format_cast(key.to(device), 2),
        torch_npu.npu_format_cast(value.to(device), 2),
        torch.full((heads, q_count), scales[0], device=device, dtype=torch.float32),
        torch.full((n_pages, kv_heads, page), scales[1], device=device, dtype=torch.float32),
        torch.full((kv_heads,), scales[2], device=device, dtype=torch.float32),
    )
    options = dict(
        common,
        block_table=table.to(device),
        cu_seqlens_q=cu_q,
        seqused_kv=used_kv,
        p_scale=torch.full((1,), 127.0, device=device, dtype=torch.float32),
        metadata=schedule,
        softmax_scale=softmax_scale,
        return_softmax_lse=True,
    )
    return args, options, (output.to(torch.bfloat16), lse.float())
