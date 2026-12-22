"""Independent CPU oracle and deterministic test samples for quant_lightning_indexer.

The oracle follows the Ascend950 MXFP8 hardware compute semantics:
  1. Dequantize E4M3FN Q/K with E8M0 block scales (group size 32; raw 255 -> NaN).
  2. Compute Q @ K^T in FP32, then apply fused Fixpipe ReLU + FP32->BF16 rounding.
  3. Reduce across the 32 heads via 2-way even/odd BF16 FMA (h=0,2,...,30 and
     h=1,3,...,31) followed by a final BF16 add, matching the vector core's
     ``catlass_reduce_two_64h`` instruction sequence bit-for-bit.
  4. Apply causal / DCP interleaved visibility and select Top-2048 indices
     (and BF16 scores in DCP mode).
"""

from .operator import MAX_DCP_KV_LEN

HEADS = 32
DIM = 128
PAGE = 128
TOPK = 2048

_BF16_SIGNIFICAND_BITS = 8
_BF16_MIN_NORMAL = 2.0**-126
_BF16_MIN_SUBNORMAL = 2.0**-133


def _e8m0_to_float(torch, scale_u8):
    raw_f = scale_u8.to(torch.float32)
    scale = torch.pow(2.0, raw_f - 127.0)
    return torch.where(scale_u8 == 255, torch.full_like(scale, float("nan")), scale)


def _dequant_mxfp8(torch, fp8_tensor, scale_e8m0):
    x = fp8_tensor.to(torch.float32).reshape(-1, 4, 32)
    s = _e8m0_to_float(torch, scale_e8m0.view(torch.uint8)).reshape(-1, 4, 1)
    return (x * s).reshape(-1, DIM)


def _round_fp64_to_bf16_rne(torch, value):
    mantissa, exponent = torch.frexp(value)
    rounded_normal = torch.ldexp(
        torch.round(mantissa * (1 << _BF16_SIGNIFICAND_BITS)),
        exponent - _BF16_SIGNIFICAND_BITS,
    )
    rounded_subnormal = torch.round(value / _BF16_MIN_SUBNORMAL) * _BF16_MIN_SUBNORMAL
    rounded = torch.where(value.abs() < _BF16_MIN_NORMAL, rounded_subnormal, rounded_normal)
    rounded = torch.where(torch.isfinite(value), rounded, value)
    return rounded.to(torch.float32).to(torch.bfloat16)


def _reduce_bf16_even_odd(torch, w_bf16, qk_relu_bf16):
    """Model 2-way even/odd BF16 FMA reduction across 32 heads."""
    a0 = torch.zeros(qk_relu_bf16.shape[1], dtype=torch.bfloat16)
    a1 = torch.zeros(qk_relu_bf16.shape[1], dtype=torch.bfloat16)
    for h in range(0, HEADS, 2):
        a0 = _round_fp64_to_bf16_rne(torch, a0.double() + w_bf16[h].double() * qk_relu_bf16[h].double())
        a1 = _round_fp64_to_bf16_rne(torch, a1.double() + w_bf16[h + 1].double() * qk_relu_bf16[h + 1].double())
    return _round_fp64_to_bf16_rne(torch, a0.double() + a1.double())


def _dcp_visible_count(global_end, local_len, cp_world, cp_rank, interleave):
    if global_end <= 0 or local_len <= 0:
        return 0
    period = cp_world * interleave
    full_periods = global_end // period
    rem = global_end - full_periods * period
    rank_start = cp_rank * interleave
    tail = max(0, min(rem - rank_start, interleave))
    return min(local_len, full_periods * interleave + tail)


def golden(
    torch,
    query,
    key,
    weights,
    query_scale,
    key_scale,
    cu_seqlens_q,
    seqused_k,
    block_table,
    *,
    causal_seqlens_kv_global=None,
    cp_world=1,
    cp_rank=0,
    cp_kv_cache_interleave_size=128,
    topk=TOPK,
    max_kv_len=None,
):
    """Reference CPU oracle matching Ascend950 MXFP8 Fixpipe BF16+ReLU + 2-way BF16 FMA."""
    tokens = query.shape[0]
    batches, table_pages = block_table.shape
    is_dcp = causal_seqlens_kv_global is not None

    q_f32 = _dequant_mxfp8(torch, query.cpu(), query_scale.cpu()).reshape(tokens, HEADS, DIM)
    k_flat = key.cpu().reshape(key.shape[0] * PAGE, DIM)
    ks_flat = key_scale.cpu().reshape(key.shape[0] * PAGE, 4)
    k_f32 = _dequant_mxfp8(torch, k_flat, ks_flat).reshape(key.shape[0], PAGE, DIM)
    w_bf16 = weights.cpu().to(torch.bfloat16)

    cu_q = cu_seqlens_q.cpu().tolist()
    seq_k = seqused_k.cpu().tolist()
    table = block_table.cpu().tolist()
    glob = causal_seqlens_kv_global.cpu().tolist() if is_dcp else None

    cap = table_pages * PAGE
    if max_kv_len is not None:
        cap = min(cap, ((max_kv_len + PAGE - 1) // PAGE) * PAGE)
    if is_dcp:
        cap = min(cap, MAX_DCP_KV_LEN)

    out_idx = torch.full((tokens, 1, topk), -1, dtype=torch.int32)
    out_scores = (
        torch.full((tokens, 1, topk), float("-inf"), dtype=torch.bfloat16)
        if is_dcp
        else torch.empty((0,), dtype=torch.bfloat16)
    )

    for b in range(batches):
        q_start, q_end = cu_q[b], cu_q[b + 1]
        n_q = q_end - q_start
        if n_q <= 0:
            continue
        k_len = min(seq_k[b], cap)
        n_pages = (k_len + PAGE - 1) // PAGE
        if n_pages == 0:
            continue
        page_ids = table[b][:n_pages]
        k_seq = k_f32[page_ids].reshape(n_pages * PAGE, DIM)[:k_len]

        for local_q in range(n_q):
            row = q_start + local_q
            if is_dcp:
                g_end = glob[b] - (n_q - 1 - local_q)
                vis = _dcp_visible_count(g_end, k_len, cp_world, cp_rank, cp_kv_cache_interleave_size)
            else:
                vis = max(0, k_len - (n_q - 1 - local_q))

            if vis <= 0:
                continue
            dots = torch.matmul(q_f32[row], k_seq[:vis].transpose(0, 1))
            qk_relu_bf16 = torch.relu(dots).to(torch.bfloat16)
            score_bf16 = _reduce_bf16_even_odd(torch, w_bf16[row], qk_relu_bf16)

            if vis <= topk:
                out_idx[row, 0, :vis] = torch.arange(vis, dtype=torch.int32)
                if is_dcp:
                    out_scores[row, 0, :vis] = score_bf16
            else:
                vals, idx = torch.topk(score_bf16.to(torch.float32), topk, largest=True, sorted=True)
                out_idx[row, 0] = idx.to(torch.int32)
                if is_dcp:
                    out_scores[row, 0] = vals.to(torch.bfloat16)

    return out_idx, out_scores


CASE_PARAMETERS = (
    ("grouped_decode_fp32", dict(batches=2, q_per_batch=6, kv_len=4096, weights_fp32=True, dcp=False)),
    ("decode_4q_bf16", dict(batches=2, q_per_batch=4, kv_len=4096, weights_fp32=False, dcp=False)),
    ("dcp_decode", dict(batches=2, q_per_batch=4, kv_len=4096, weights_fp32=False, dcp=True)),
)


def sample(torch, device, *, batches=2, q_per_batch=4, kv_len=4096, weights_fp32=True, dcp=False, seed=0):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tokens = batches * q_per_batch
    pages_per_batch = (kv_len + PAGE - 1) // PAGE
    total_pages = batches * pages_per_batch

    q_fp32 = torch.randn((tokens, HEADS, DIM), generator=gen, dtype=torch.float32) * 0.5
    q = q_fp32.to(torch.float8_e4m3fn)

    k_fp32 = torch.randn((total_pages, PAGE, 1, DIM), generator=gen, dtype=torch.float32) * 0.5
    k = k_fp32.to(torch.float8_e4m3fn)

    w_dtype = torch.float32 if weights_fp32 else torch.bfloat16
    weights = torch.randn((tokens, HEADS), generator=gen, dtype=torch.float32).to(w_dtype)

    qs_shape = (tokens, HEADS, 2, 2)
    ks_shape = (total_pages, PAGE, 1, 2, 2)
    q_scale = torch.randint(125, 130, qs_shape, generator=gen, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    k_scale = torch.randint(125, 130, ks_shape, generator=gen, dtype=torch.uint8).view(torch.float8_e8m0fnu)

    cu_q = torch.arange(0, tokens + 1, q_per_batch, dtype=torch.int32)
    seq_k = torch.full((batches,), kv_len, dtype=torch.int32)
    table = torch.arange(total_pages, dtype=torch.int32).reshape(batches, pages_per_batch)

    kwargs = {}
    if dcp:
        kwargs["causal_seqlens_kv_global"] = torch.full((batches,), kv_len * 2, dtype=torch.int32)
        kwargs["cp_world"] = 2
        kwargs["cp_rank"] = 0
        kwargs["cp_kv_cache_interleave_size"] = 128

    args = tuple(t.to(device) for t in (q, k, weights, q_scale, k_scale, cu_q, seq_k, table))
    kwargs = {k_: (v.to(device) if isinstance(v, torch.Tensor) else v) for k_, v in kwargs.items()}
    return args, kwargs
