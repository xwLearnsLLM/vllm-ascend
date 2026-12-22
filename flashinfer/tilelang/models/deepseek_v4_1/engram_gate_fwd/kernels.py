"""Ascend950 (DAV_3510) TileLang SIMD-VF kernel for DeepSeek Engram gate forward.

Adapted from deepseek-ai/TileKernels (tile_kernels/engram/engram_gate_fwd_asc.py),
Copyright (c) DeepSeek. Optimized for Ascend950 (R11, 0-ULP bitwise equivalent).
"""

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

_MAX_UB_PER_VECTOR_CORE_SIMD = 248 * 1024


def _get_max_ub_per_vector_core(use_simt: bool = False) -> int:
    return 216 * 1024 if use_simt else _MAX_UB_PER_VECTOR_CORE_SIMD


@T.macro
def load_f32(src: T.Ref):
    """Load 64 contiguous elements as FP32."""
    if src.dtype == T.bfloat16:
        return S.vcvt(S.vld(src, dist='UNPK_B16'), T.float32, part=0)
    return S.vld(src)


@tilelang.jit
def get_engram_gate_fwd_kernel_asc(
    hidden_size: int,
    eps: float,
    scalar: float,
    clamp_value: float,
    hc_mult: int,
    save_for_backward: bool,
    has_image_token_mask: bool,
    has_value_norm: bool,
    x_dtype: T.dtype,
    wv_dtype: T.dtype,
    inplace: bool,
    num_vec_cores: int,
    inference_l2_cache_ctrl: str = 'NOTALLOC_KEEP',
):
    vec_size = 64
    num_accs = 2
    rows_per_block = 32

    assert x_dtype in (T.bfloat16, T.float32)
    assert wv_dtype in (T.bfloat16, T.float32)
    assert hc_mult == 4
    assert hidden_size % (vec_size * num_accs) == 0
    assert num_vec_cores > 0
    assert inference_l2_cache_ctrl in ('NOTALLOC_KEEP', 'NORMAL_FV', 'NORMAL_LV', 'NORMAL_PERS')
    assert not (inplace and save_for_backward), 'inplace destroys hidden_states, which backward reads'

    ub_bytes = _get_max_ub_per_vector_core(use_simt=False)
    # Reserve UB for batched stats + mask + rstd_v + 4x 32B-aligned per-row scratch buffers.
    stats_reserve = rows_per_block * (4 + 4 + 4 + 5) * 4 + 320
    wv_bytes = hidden_size * wv_dtype.bytes if has_value_norm else 0
    v_bytes = hidden_size * 2
    weight_all_bytes = hc_mult * hidden_size * 4 + wv_bytes

    # Tier 0: Inference lockstep fast path when save_for_backward=False, has_value_norm=False,
    # and num_vec_cores is even:
    # - For ultra-small T <= num_vec_cores // 4 (e.g. B=1..2 Decode T=6..12): 1-head-per-core
    #   4-way split (doubles active cores, halves weight prologue & compute, overlaps v with Pass 1).
    # - For larger T: 2-head-pair T.Persistent with 40 KB 2-head weight_ub & single-VF register gates.
    stage_bytes = 2 * hidden_size * (x_dtype.bytes + 2) + v_bytes
    avail_inf_2h = ub_bytes - (2 * hidden_size * 4 + 256) - 2048
    num_stages_inf_2h = min(3, avail_inf_2h // stage_bytes) if avail_inf_2h > 0 else 0
    use_inf_2h = (
        (not save_for_backward)
        and (not has_value_norm)
        and (num_vec_cores % 2 == 0)
        and (num_vec_cores >= 2)
        and (num_stages_inf_2h >= 2)
    )
    small_1h_bytes = hidden_size * (4 + x_dtype.bytes + 2) + v_bytes + 64
    use_inf_1h_small = (
        use_inf_2h
        and (not has_image_token_mask)
        and (num_vec_cores >= 4)
        and (2 * hidden_size * 4 + num_stages_inf_2h * stage_bytes + small_1h_bytes <= ub_bytes - 2048)
    )

    # Tier 1: Unified 4-head path (2 heads/step, 4-head cached weights, 2-3 pipeline stages).
    # Covers BF16 up to D=6912/6528/6144 and FP32 up to D=5632/5376/5120 (off/bf16/fp32 wv).
    fixed_bytes = weight_all_bytes + stats_reserve
    avail = ub_bytes - fixed_bytes - 2048
    num_stages = min(3, avail // stage_bytes) if avail > 0 else 0
    use_unified = (not use_inf_2h) and (num_stages >= 2)

    # Upstream-equivalent fallback UB sizing (2-head or 1-head cached weights).
    stats_bytes_fb = 32 * (4 + has_value_norm) if save_for_backward else 32
    fallback_heads = 1
    fallback_stages = 0
    if (not use_inf_2h) and (not use_unified):
        for hpt in (2, 1):
            wb = hpt * hidden_size * 4 + wv_bytes
            sb = hpt * hidden_size * (x_dtype.bytes + 2) + v_bytes + stats_bytes_fb
            ns = min(3, (ub_bytes - wb) // sb) if ub_bytes > wb else 0
            fallback_heads = hpt
            fallback_stages = ns
            if ns >= 2:
                break

    # Tier 1.5: Large-D 2-head 32-row coalesced-stats training path (e.g. BF16 D=7168/8192,
    # FP32 D=6144 with save_for_backward=True): swaps 2-head weights per 32-token block so all
    # 4 stats tensors flush in 1 contiguous MTE3 burst (mte3: 0.38 -> 0.14), halves rstd_v
    # reductions by reusing rkv_batch[row, hc_mult], and supports arbitrary positive core counts.
    avail_2h_coal = ub_bytes - (2 * hidden_size * 4 + wv_bytes + stats_reserve) - 2048
    num_stages_2h_coal = min(3, avail_2h_coal // stage_bytes) if avail_2h_coal > 0 else 0
    use_fallback_2h_coal = (
        (not use_inf_2h)
        and (not use_unified)
        and (fallback_heads == 2)
        and save_for_backward
        and (num_stages_2h_coal >= 2)
    )

    # Tier 2 / Tier 3: Unified 1-head-per-step 4-head path when fallback would already be 1-head:
    # - Cached 4-head weights: reachable for FP32 in the narrow interval above 2-head fallback.
    # - Streamed 1-head weights: enabled only when save_for_backward or has_value_norm so
    #   4x fewer rstd_v reductions and/or 16-row coalesced stats outweigh per-step weight loads.
    rows_1h = 16
    stats_1h_reserve = rows_1h * (4 + 4 + 4 + 5) * 4 + 320
    stage_bytes_1h_cached = hidden_size * (x_dtype.bytes + 2) + v_bytes
    avail_1h_cached = ub_bytes - (weight_all_bytes + stats_1h_reserve) - 2048
    num_stages_1h_cached = min(3, avail_1h_cached // stage_bytes_1h_cached) if avail_1h_cached > 0 else 0
    use_unified_1h_cached = (
        (not use_inf_2h)
        and (not use_unified)
        and (not use_fallback_2h_coal)
        and (fallback_heads == 1)
        and (num_stages_1h_cached >= 2)
    )

    stage_bytes_1h_stream = hidden_size * (x_dtype.bytes + 2 + 4) + v_bytes
    avail_1h_stream = ub_bytes - (wv_bytes + stats_1h_reserve) - 2048
    num_stages_1h_stream = min(3, avail_1h_stream // stage_bytes_1h_stream) if avail_1h_stream > 0 else 0
    use_unified_1h_stream = (
        (not use_inf_2h)
        and (not use_unified)
        and (not use_fallback_2h_coal)
        and (fallback_heads == 1)
        and (not use_unified_1h_cached)
        and (save_for_backward or has_value_norm)
        and (num_stages_1h_stream >= 2)
    )
    use_unified_1h = use_unified_1h_cached or use_unified_1h_stream
    num_stages_1h = num_stages_1h_cached if use_unified_1h_cached else num_stages_1h_stream
    use_fallback = (not use_inf_2h) and (not use_unified) and (not use_fallback_2h_coal) and (not use_unified_1h)

    if use_fallback:
        assert fallback_stages > 0, f'hidden_size={hidden_size} exceeds UB capacity ({ub_bytes} B)'

    num_tokens = T.dynamic('num_tokens')
    num_chunks = hidden_size // vec_size
    num_pairs_d = num_chunks // num_accs

    @T.macro
    def _compute_rstd_v(v_ub, one, zero):
        """Bitwise-identical 2-accumulator contiguous 64-element RMSNorm rstd for v."""
        sqrsum_v_acc = S.alloc_local((num_accs,), T.float32)
        for acc_id in T.unroll(num_accs, explicit=True):
            sqrsum_v_acc[acc_id] = zero
        for cg in T.serial(num_pairs_d):
            for acc_id in T.unroll(num_accs, explicit=True):
                off = (cg * num_accs + acc_id) * vec_size
                v_f32 = load_f32(v_ub[off])
                S.vmula(sqrsum_v_acc[acc_id], v_f32, v_f32)
        sqrsum_v = S.vdupv(S.vcadd(S.vadd(sqrsum_v_acc[0], sqrsum_v_acc[1])))
        rms_v = S.vsqrt(S.vadds(S.vmuls(sqrsum_v, 1.0 / hidden_size), eps))
        return S.vdiv(one, rms_v)

    @T.macro
    def _compute_head_gate_2d(
        x_ub,
        k_ub,
        weight_ub,
        x_head_idx,
        w_head_idx,
        one,
        zero,
        eps_vec,
        inv_hidden_vec,
    ):
        """Bitwise-identical 2-accumulator gate calculation for 2D (heads, D) UB buffers."""
        sqrsum_x_acc = S.alloc_local((num_accs,), T.float32)
        sqrsum_k_acc = S.alloc_local((num_accs,), T.float32)
        dot_acc = S.alloc_local((num_accs,), T.float32)
        mean_x = S.alloc_var(T.float32)
        mean_k = S.alloc_var(T.float32)
        for acc_id in T.unroll(num_accs, explicit=True):
            sqrsum_x_acc[acc_id] = zero
            sqrsum_k_acc[acc_id] = zero
            dot_acc[acc_id] = zero
        for cg in T.serial(num_pairs_d):
            for acc_id in T.unroll(num_accs, explicit=True):
                off = (cg * num_accs + acc_id) * vec_size
                x_f32 = load_f32(x_ub[x_head_idx, off])
                k_f32 = load_f32(k_ub[x_head_idx, off])
                w_f32 = S.vld(weight_ub[w_head_idx, off])
                S.vmula(sqrsum_x_acc[acc_id], x_f32, x_f32)
                S.vmula(sqrsum_k_acc[acc_id], k_f32, k_f32)
                S.vmula(dot_acc[acc_id], S.vmul(x_f32, w_f32), k_f32)
        mean_x = S.vcadd(S.vadd(sqrsum_x_acc[0], sqrsum_x_acc[1]))
        mean_k = S.vcadd(S.vadd(sqrsum_k_acc[0], sqrsum_k_acc[1]))
        raw_dot = S.vcadd(S.vadd(dot_acc[0], dot_acc[1]))
        S.vmadd(mean_x, inv_hidden_vec, eps_vec)
        S.vmadd(mean_k, inv_hidden_vec, eps_vec)
        rstd_x_f32 = S.vdiv(one, S.vsqrt(mean_x))
        rstd_k_f32 = S.vdiv(one, S.vsqrt(mean_k))
        normalized_dot = S.vmuls(S.vmul(S.vmul(raw_dot, rstd_x_f32), rstd_k_f32), scalar)
        signed_root_abs = S.vsqrt(S.vmaxs(S.vabs(normalized_dot), clamp_value))
        signed_root = S.vsel(
            signed_root_abs,
            S.vneg(signed_root_abs),
            S.vcmps(normalized_dot, 0.0, op='ge'),
        )
        gate = S.vdiv(one, S.vadd(S.vexpdif(zero, signed_root), one))
        return raw_dot, gate, rstd_x_f32, rstd_k_f32

    @T.macro
    def _compute_head_gate_1d(
        x_ub,
        k_ub,
        weight_ub,
        w_head_idx,
        cached_weight,
        one,
        zero,
        eps_vec,
        inv_hidden_vec,
    ):
        """Bitwise-identical 2-accumulator gate calculation for 1D (D,) x_ub/k_ub buffers."""
        sqrsum_x_acc = S.alloc_local((num_accs,), T.float32)
        sqrsum_k_acc = S.alloc_local((num_accs,), T.float32)
        dot_acc = S.alloc_local((num_accs,), T.float32)
        mean_x = S.alloc_var(T.float32)
        mean_k = S.alloc_var(T.float32)
        for acc_id in T.unroll(num_accs, explicit=True):
            sqrsum_x_acc[acc_id] = zero
            sqrsum_k_acc[acc_id] = zero
            dot_acc[acc_id] = zero
        for cg in T.serial(num_pairs_d):
            for acc_id in T.unroll(num_accs, explicit=True):
                off = (cg * num_accs + acc_id) * vec_size
                x_f32 = load_f32(x_ub[off])
                k_f32 = load_f32(k_ub[off])
                if cached_weight:
                    w_f32 = S.vld(weight_ub[w_head_idx, off])
                else:
                    w_f32 = S.vld(weight_ub[off])
                S.vmula(sqrsum_x_acc[acc_id], x_f32, x_f32)
                S.vmula(sqrsum_k_acc[acc_id], k_f32, k_f32)
                S.vmula(dot_acc[acc_id], S.vmul(x_f32, w_f32), k_f32)
        mean_x = S.vcadd(S.vadd(sqrsum_x_acc[0], sqrsum_x_acc[1]))
        mean_k = S.vcadd(S.vadd(sqrsum_k_acc[0], sqrsum_k_acc[1]))
        raw_dot = S.vcadd(S.vadd(dot_acc[0], dot_acc[1]))
        S.vmadd(mean_x, inv_hidden_vec, eps_vec)
        S.vmadd(mean_k, inv_hidden_vec, eps_vec)
        rstd_x_f32 = S.vdiv(one, S.vsqrt(mean_x))
        rstd_k_f32 = S.vdiv(one, S.vsqrt(mean_k))
        normalized_dot = S.vmuls(S.vmul(S.vmul(raw_dot, rstd_x_f32), rstd_k_f32), scalar)
        signed_root_abs = S.vsqrt(S.vmaxs(S.vabs(normalized_dot), clamp_value))
        signed_root = S.vsel(
            signed_root_abs,
            S.vneg(signed_root_abs),
            S.vcmps(normalized_dot, 0.0, op='ge'),
        )
        gate = S.vdiv(one, S.vadd(S.vexpdif(zero, signed_root), one))
        return raw_dot, gate, rstd_x_f32, rstd_k_f32

    @T.macro
    def _apply_gated_value_2d(x_ub, v_ub, wv_ub, gates_f32, heads_count):
        """Bitwise-identical Pass 2: fma((gate * rstd_v) * wv, v, x) for 2D x_ub."""
        out_f32 = S.alloc_local((heads_count,), T.float32)
        for chunk_id in T.serial(num_chunks):
            off = chunk_id * vec_size
            v_f32 = load_f32(v_ub[off])
            if has_value_norm:
                wv_f32 = load_f32(wv_ub[off])
            for head_id in T.unroll(heads_count, explicit=True):
                out_f32[head_id] = load_f32(x_ub[head_id, off])
            for head_id in T.unroll(heads_count, explicit=True):
                if has_value_norm:
                    S.vmula(out_f32[head_id], S.vmul(gates_f32[head_id], wv_f32), v_f32)
                else:
                    S.vmula(out_f32[head_id], v_f32, gates_f32[head_id])
            for head_id in T.unroll(heads_count, explicit=True):
                if x_dtype == T.bfloat16:
                    S.vsts(x_ub[head_id, off], S.vcvt(out_f32[head_id], T.bfloat16), dist='PK_B32')
                else:
                    S.vsts(x_ub[head_id, off], out_f32[head_id])

    @T.macro
    def _apply_gated_value_1d(x_ub, v_ub, wv_ub, gate_f32):
        """Bitwise-identical Pass 2: fma((gate * rstd_v) * wv, v, x) for 1D x_ub."""
        out_f32 = S.alloc_var(T.float32)
        for chunk_id in T.serial(num_chunks):
            off = chunk_id * vec_size
            v_f32 = load_f32(v_ub[off])
            out_f32 = load_f32(x_ub[off])
            if has_value_norm:
                wv_f32 = load_f32(wv_ub[off])
                S.vmula(out_f32, S.vmul(gate_f32, wv_f32), v_f32)
            else:
                S.vmula(out_f32, v_f32, gate_f32)
            if x_dtype == T.bfloat16:
                S.vsts(x_ub[off], S.vcvt(out_f32, T.bfloat16), dist='PK_B32')
            else:
                S.vsts(x_ub[off], out_f32)

    @T.macro
    def _flush_stats_block(
        dot_batch,
        gate_batch,
        rx_batch,
        rkv_batch,
        mask_ub,
        dot_row_ub,
        gate_row_ub,
        rx_row_ub,
        rkv_row_ub,
        dot_out,
        gate_score,
        rstd_x,
        rstd_kv,
        blk_tok,
        cur_rows,
    ):
        """Bulk-copy stats when block has no masked rows; guard masked rows via aligned scratch."""
        if has_image_token_mask:
            any_masked = T.alloc_var(T.int32, init=0)
            for r in T.serial(cur_rows):
                if mask_ub[r]:
                    any_masked = 1
            if any_masked == 0:
                T.copy(dot_batch[:cur_rows, :], dot_out[blk_tok : blk_tok + cur_rows, :])
                T.copy(gate_batch[:cur_rows, :], gate_score[blk_tok : blk_tok + cur_rows, :])
                T.copy(rx_batch[:cur_rows, :], rstd_x[blk_tok : blk_tok + cur_rows, :])
                T.copy(rkv_batch[:cur_rows, :], rstd_kv[blk_tok : blk_tok + cur_rows, :])
            else:
                for r in T.serial(cur_rows):
                    if not mask_ub[r]:
                        for h in T.unroll(hc_mult, explicit=True):
                            dot_row_ub[h] = dot_batch[r, h]
                            gate_row_ub[h] = gate_batch[r, h]
                            rx_row_ub[h] = rx_batch[r, h]
                            rkv_row_ub[h] = rkv_batch[r, h]
                        if has_value_norm:
                            rkv_row_ub[hc_mult] = rkv_batch[r, hc_mult]
                        T.copy(dot_row_ub[:hc_mult], dot_out[blk_tok + r, :])
                        T.copy(gate_row_ub[:hc_mult], gate_score[blk_tok + r, :])
                        T.copy(rx_row_ub[:hc_mult], rstd_x[blk_tok + r, :])
                        T.copy(rkv_row_ub[: hc_mult + has_value_norm], rstd_kv[blk_tok + r, :])
        else:
            T.copy(dot_batch[:cur_rows, :], dot_out[blk_tok : blk_tok + cur_rows, :])
            T.copy(gate_batch[:cur_rows, :], gate_score[blk_tok : blk_tok + cur_rows, :])
            T.copy(rx_batch[:cur_rows, :], rstd_x[blk_tok : blk_tok + cur_rows, :])
            T.copy(rkv_batch[:cur_rows, :], rstd_kv[blk_tok : blk_tok + cur_rows, :])

    @T.macro
    def _fallback_token_body(
        token_id,
        task_head_group,
        hidden_states,
        kv,
        image_token_mask,
        output_target,
        dot_out,
        gate_score,
        rstd_x,
        rstd_kv,
        weight_ub,
        wv_ub,
        x_ub,
        k_ub,
        v_ub,
        gate_ub,
        dot_ub,
        rstd_x_ub,
        rstd_k_ub,
        rstd_v_ub,
    ):
        task_head_base = task_head_group * fallback_heads
        if has_image_token_mask and image_token_mask[token_id]:
            if not inplace:
                T.copy(
                    hidden_states[token_id, task_head_base : task_head_base + fallback_heads, :],
                    x_ub,
                    l2_cache_ctrl='NOTALLOC_KEEP',
                )
                T.copy(x_ub, output_target[token_id, task_head_base : task_head_base + fallback_heads, :])
        else:
            T.copy(
                hidden_states[token_id, task_head_base : task_head_base + fallback_heads, :],
                x_ub,
                l2_cache_ctrl='NOTALLOC_KEEP',
            )
            T.copy(
                kv[token_id, task_head_base : task_head_base + fallback_heads, :],
                k_ub,
                l2_cache_ctrl='NOTALLOC_KEEP',
            )
            T.copy(kv[token_id, hc_mult, :], v_ub)

            with T.SimdVF():
                one = S.vdup(1.0, T.float32)
                zero = S.vdup(0.0, T.float32)
                eps_vec = S.vdup(eps, T.float32)
                inv_hidden_vec = S.vdup(1.0 / hidden_size, T.float32)

                rstd_v_f32 = S.alloc_var(T.float32)
                if has_value_norm:
                    rstd_v_f32 = _compute_rstd_v(v_ub, one, zero)
                    if save_for_backward:
                        S.vsts(rstd_v_ub[0], rstd_v_f32, dist='ONEPT_B32')

                gates_f32 = S.alloc_local((fallback_heads,), T.float32)
                for head_id in T.unroll(fallback_heads, explicit=True):
                    raw_dot, gate, rstd_x_f32, rstd_k_f32 = _compute_head_gate_2d(
                        x_ub,
                        k_ub,
                        weight_ub,
                        head_id,
                        head_id,
                        one,
                        zero,
                        eps_vec,
                        inv_hidden_vec,
                    )
                    if save_for_backward:
                        S.vsts(gate_ub[head_id], gate, dist='ONEPT_B32')
                        S.vsts(dot_ub[head_id], raw_dot, dist='ONEPT_B32')
                        S.vsts(rstd_x_ub[head_id], rstd_x_f32, dist='ONEPT_B32')
                        S.vsts(rstd_k_ub[head_id], rstd_k_f32, dist='ONEPT_B32')
                    gates_f32[head_id] = S.vdupv(gate)
                    if has_value_norm:
                        gates_f32[head_id] = S.vmul(gates_f32[head_id], rstd_v_f32)

                _apply_gated_value_2d(x_ub, v_ub, wv_ub, gates_f32, fallback_heads)

            T.copy(x_ub, output_target[token_id, task_head_base : task_head_base + fallback_heads, :])
            if save_for_backward:
                T.copy(dot_ub[:fallback_heads], dot_out[token_id, task_head_base : task_head_base + fallback_heads])
                T.copy(gate_ub[:fallback_heads], gate_score[token_id, task_head_base : task_head_base + fallback_heads])
                T.copy(rstd_x_ub[:fallback_heads], rstd_x[token_id, task_head_base : task_head_base + fallback_heads])
                T.copy(rstd_k_ub[:fallback_heads], rstd_kv[token_id, task_head_base : task_head_base + fallback_heads])
                if has_value_norm and task_head_group == 0:
                    T.copy(rstd_v_ub[:1], rstd_kv[token_id, hc_mult : hc_mult + 1])

    @T.macro
    def _inf_2h_persistent(
        core_id,
        hidden_states,
        kv,
        weight_xk_fused,
        image_token_mask,
        output_target,
    ):
        """Tier-0 2-head-pair lockstep T.Persistent path (40 KB weight_ub, register gates)."""
        weight_ub = T.alloc_shared((2, hidden_size), T.float32)
        x_ub = T.alloc_shared((2, hidden_size), x_dtype)
        k_ub = T.alloc_shared((2, hidden_size), T.bfloat16)
        v_ub = T.alloc_shared((hidden_size,), T.bfloat16)
        T.annotate_buffer_versions(
            {
                x_ub: num_stages_inf_2h,
                k_ub: num_stages_inf_2h,
                v_ub: num_stages_inf_2h,
            }
        )

        head_group = core_id % 2
        h_base = head_group * 2
        if core_id < num_tokens * 2:
            T.copy(weight_xk_fused[h_base : h_base + 2, :], weight_ub)

            for token_id, task_head_group in T.Persistent(
                [num_tokens, 2],
                num_vec_cores,
                core_id,
                group_size=2,
                num_stages=num_stages_inf_2h,
            ):
                task_h_base = task_head_group * 2
                if has_image_token_mask and image_token_mask[token_id]:
                    if not inplace:
                        T.copy(
                            hidden_states[token_id, task_h_base : task_h_base + 2, :],
                            x_ub,
                            l2_cache_ctrl='NOTALLOC_KEEP',
                        )
                        T.copy(x_ub, output_target[token_id, task_h_base : task_h_base + 2, :])
                else:
                    T.copy(
                        hidden_states[token_id, task_h_base : task_h_base + 2, :],
                        x_ub,
                        l2_cache_ctrl=inference_l2_cache_ctrl,
                    )
                    T.copy(
                        kv[token_id, task_h_base : task_h_base + 2, :],
                        k_ub,
                        l2_cache_ctrl=inference_l2_cache_ctrl,
                    )
                    T.copy(kv[token_id, hc_mult, :], v_ub)

                    with T.SimdVF():
                        one = S.vdup(1.0, T.float32)
                        zero = S.vdup(0.0, T.float32)
                        eps_vec = S.vdup(eps, T.float32)
                        inv_hidden_vec = S.vdup(1.0 / hidden_size, T.float32)

                        gates_f32 = S.alloc_local((2,), T.float32)
                        for head_id in T.unroll(2, explicit=True):
                            _, gate, _, _ = _compute_head_gate_2d(
                                x_ub,
                                k_ub,
                                weight_ub,
                                head_id,
                                head_id,
                                one,
                                zero,
                                eps_vec,
                                inv_hidden_vec,
                            )
                            gates_f32[head_id] = S.vdupv(gate)

                        _apply_gated_value_2d(x_ub, v_ub, weight_ub, gates_f32, 2)

                    T.copy(x_ub, output_target[token_id, task_h_base : task_h_base + 2, :])

    @T.prim_func
    def engram_gate_fwd_kernel_asc(
        hidden_states: T.Tensor[(num_tokens, hc_mult, hidden_size), x_dtype],
        kv: T.Tensor[(num_tokens, hc_mult + 1, hidden_size), T.bfloat16],
        weight_xk_fused: T.Tensor[(hc_mult, hidden_size), T.float32],
        weight_value: T.Tensor[(hidden_size,), wv_dtype],
        image_token_mask: T.Tensor[(num_tokens,), T.bool],
        output: T.Tensor[(num_tokens, hc_mult, hidden_size), x_dtype],
        dot_out: T.Tensor[(num_tokens, hc_mult), T.float32],
        gate_score: T.Tensor[(num_tokens, hc_mult), T.float32],
        rstd_x: T.Tensor[(num_tokens, hc_mult), T.float32],
        rstd_kv: T.Tensor[(num_tokens, hc_mult + has_value_norm), T.float32],
    ):
        output_target = hidden_states if inplace else output

        if use_inf_2h:
            with T.Kernel(num_vec_cores) as core_id:
                if use_inf_1h_small:
                    if num_tokens <= num_vec_cores // 4:
                        # Ultra-small Decode (e.g. B=1..2, T=6..12): 1-head-per-core 4-way split
                        # doubles active cores (12 -> 24 on B=1), halves weight/act/compute per core,
                        # and overlaps v_ub MTE2 behind Pass 1 VF (~1.20-1.35x over R0/R10b).
                        weight_1h_ub = T.alloc_shared((1, hidden_size), T.float32)
                        x_1h_ub = T.alloc_shared((1, hidden_size), x_dtype)
                        k_1h_ub = T.alloc_shared((1, hidden_size), T.bfloat16)
                        v_1h_ub = T.alloc_shared((hidden_size,), T.bfloat16)
                        gate_1h_ub = T.alloc_shared((8,), T.float32)

                        tok = core_id // 4
                        h_idx = core_id % 4
                        if tok < num_tokens:
                            T.copy(weight_xk_fused[h_idx : h_idx + 1, :], weight_1h_ub)
                            T.copy(hidden_states[tok, h_idx : h_idx + 1, :], x_1h_ub, l2_cache_ctrl='NOTALLOC_KEEP')
                            T.copy(kv[tok, h_idx : h_idx + 1, :], k_1h_ub, l2_cache_ctrl='NOTALLOC_KEEP')

                            with T.SimdVF():
                                one = S.vdup(1.0, T.float32)
                                zero = S.vdup(0.0, T.float32)
                                eps_vec = S.vdup(eps, T.float32)
                                inv_hidden_vec = S.vdup(1.0 / hidden_size, T.float32)
                                _, gate, _, _ = _compute_head_gate_2d(
                                    x_1h_ub,
                                    k_1h_ub,
                                    weight_1h_ub,
                                    0,
                                    0,
                                    one,
                                    zero,
                                    eps_vec,
                                    inv_hidden_vec,
                                )
                                S.vsts(gate_1h_ub[0], gate, dist='ONEPT_B32')

                            T.copy(kv[tok, hc_mult, :], v_1h_ub)

                            with T.SimdVF():
                                gates_1h = S.alloc_local((1,), T.float32)
                                gates_1h[0] = S.vld(gate_1h_ub[0], dist='BRC_B32')
                                _apply_gated_value_2d(x_1h_ub, v_1h_ub, weight_1h_ub, gates_1h, 1)

                            T.copy(x_1h_ub, output_target[tok, h_idx : h_idx + 1, :])
                    else:
                        _inf_2h_persistent(
                            core_id,
                            hidden_states,
                            kv,
                            weight_xk_fused,
                            image_token_mask,
                            output_target,
                        )
                else:
                    _inf_2h_persistent(
                        core_id,
                        hidden_states,
                        kv,
                        weight_xk_fused,
                        image_token_mask,
                        output_target,
                    )

        if use_unified:
            with T.Kernel(num_vec_cores) as core_id:
                weight_ub = T.alloc_shared((hc_mult, hidden_size), T.float32)
                if has_value_norm:
                    wv_ub = T.alloc_shared((hidden_size,), wv_dtype)
                else:
                    wv_ub = weight_ub

                x_ub = T.alloc_shared((2, hidden_size), x_dtype)
                k_ub = T.alloc_shared((2, hidden_size), T.bfloat16)
                v_ub = T.alloc_shared((hidden_size,), T.bfloat16)
                rstd_v_ub = T.alloc_shared((8,), T.float32)

                if has_image_token_mask:
                    mask_ub = T.alloc_shared((rows_per_block,), T.bool)
                else:
                    mask_ub = rstd_v_ub

                if save_for_backward:
                    dot_batch = T.alloc_shared((rows_per_block, hc_mult), T.float32)
                    gate_batch = T.alloc_shared((rows_per_block, hc_mult), T.float32)
                    rx_batch = T.alloc_shared((rows_per_block, hc_mult), T.float32)
                    rkv_batch = T.alloc_shared((rows_per_block, hc_mult + has_value_norm), T.float32)
                    if has_image_token_mask:
                        dot_row_ub = T.alloc_shared((8,), T.float32)
                        gate_row_ub = T.alloc_shared((8,), T.float32)
                        rx_row_ub = T.alloc_shared((8,), T.float32)
                        rkv_row_ub = T.alloc_shared((8,), T.float32)
                    else:
                        dot_row_ub = rstd_v_ub
                        gate_row_ub = rstd_v_ub
                        rx_row_ub = rstd_v_ub
                        rkv_row_ub = rstd_v_ub

                T.annotate_buffer_versions(
                    {
                        x_ub: num_stages,
                        k_ub: num_stages,
                        v_ub: num_stages,
                    }
                )

                if (
                    (not save_for_backward)
                    and (num_vec_cores % 2 == 0)
                    and (num_vec_cores >= 2)
                    and (num_tokens < 2 * num_vec_cores)
                ):
                    head_group = core_id % 2
                    h_base = head_group * 2
                    group_core = core_id // 2
                    cores_per_grp = num_vec_cores // 2
                    base_st = num_tokens // cores_per_grp
                    rem_st = num_tokens % cores_per_grp
                    my_st = base_st + T.if_then_else(group_core < rem_st, 1, 0)
                    st_start = group_core * base_st + T.min(group_core, rem_st)

                    if my_st > 0:
                        T.copy(weight_xk_fused[h_base : h_base + 2, :], weight_ub[:2, :])
                        if has_value_norm:
                            T.copy(weight_value, wv_ub)

                        for si in T.Pipelined(my_st, num_stages=num_stages):
                            tok = st_start + si
                            if has_image_token_mask and image_token_mask[tok]:
                                if not inplace:
                                    T.copy(
                                        hidden_states[tok, h_base : h_base + 2, :],
                                        x_ub,
                                        l2_cache_ctrl='NOTALLOC_KEEP',
                                    )
                                    T.copy(x_ub, output_target[tok, h_base : h_base + 2, :])
                            else:
                                T.copy(hidden_states[tok, h_base : h_base + 2, :], x_ub, l2_cache_ctrl='NOTALLOC_KEEP')
                                T.copy(kv[tok, h_base : h_base + 2, :], k_ub, l2_cache_ctrl='NOTALLOC_KEEP')
                                T.copy(kv[tok, hc_mult, :], v_ub)

                                with T.SimdVF():
                                    one = S.vdup(1.0, T.float32)
                                    zero = S.vdup(0.0, T.float32)
                                    eps_vec = S.vdup(eps, T.float32)
                                    inv_hidden_vec = S.vdup(1.0 / hidden_size, T.float32)

                                    rstd_v_f32 = S.alloc_var(T.float32)
                                    if has_value_norm:
                                        rstd_v_f32 = _compute_rstd_v(v_ub, one, zero)

                                    gates_f32 = S.alloc_local((2,), T.float32)
                                    for head_id in T.unroll(2, explicit=True):
                                        _, gate, _, _ = _compute_head_gate_2d(
                                            x_ub,
                                            k_ub,
                                            weight_ub,
                                            head_id,
                                            head_id,
                                            one,
                                            zero,
                                            eps_vec,
                                            inv_hidden_vec,
                                        )
                                        gates_f32[head_id] = S.vdupv(gate)
                                        if has_value_norm:
                                            gates_f32[head_id] = S.vmul(gates_f32[head_id], rstd_v_f32)

                                    _apply_gated_value_2d(x_ub, v_ub, wv_ub, gates_f32, 2)

                                T.copy(x_ub, output_target[tok, h_base : h_base + 2, :])
                else:
                    base_tok = num_tokens // num_vec_cores
                    rem_tok = num_tokens % num_vec_cores
                    my_tokens = base_tok + T.if_then_else(core_id < rem_tok, 1, 0)
                    tok_start = core_id * base_tok + T.min(core_id, rem_tok)

                    if my_tokens > 0:
                        T.copy(weight_xk_fused, weight_ub)
                        if has_value_norm:
                            T.copy(weight_value, wv_ub)

                        if save_for_backward or has_image_token_mask:
                            num_blocks = (my_tokens + rows_per_block - 1) // rows_per_block
                            for blk_idx in T.serial(num_blocks):
                                blk_tok = tok_start + blk_idx * rows_per_block
                                cur_rows = T.min(rows_per_block, my_tokens - blk_idx * rows_per_block)

                                if has_image_token_mask:
                                    T.copy(image_token_mask[blk_tok : blk_tok + cur_rows], mask_ub[:cur_rows])

                                for step in T.Pipelined(cur_rows * 2, num_stages=num_stages):
                                    row = step // 2
                                    pair = step % 2
                                    tok = blk_tok + row
                                    h_base = pair * 2

                                    if has_image_token_mask and mask_ub[row]:
                                        if not inplace:
                                            T.copy(
                                                hidden_states[tok, h_base : h_base + 2, :],
                                                x_ub,
                                                l2_cache_ctrl='NOTALLOC_KEEP',
                                            )
                                            T.copy(x_ub, output_target[tok, h_base : h_base + 2, :])
                                    else:
                                        T.copy(
                                            hidden_states[tok, h_base : h_base + 2, :],
                                            x_ub,
                                            l2_cache_ctrl='NOTALLOC_KEEP',
                                        )
                                        T.copy(kv[tok, h_base : h_base + 2, :], k_ub, l2_cache_ctrl='NOTALLOC_KEEP')
                                        T.copy(kv[tok, hc_mult, :], v_ub)

                                        with T.SimdVF():
                                            one = S.vdup(1.0, T.float32)
                                            zero = S.vdup(0.0, T.float32)
                                            eps_vec = S.vdup(eps, T.float32)
                                            inv_hidden_vec = S.vdup(1.0 / hidden_size, T.float32)

                                            rstd_v_f32 = S.alloc_var(T.float32)
                                            if has_value_norm:
                                                if pair == 0:
                                                    rstd_v_f32 = _compute_rstd_v(v_ub, one, zero)
                                                    S.vsts(rstd_v_ub[0], rstd_v_f32, dist='ONEPT_B32')
                                                    if save_for_backward:
                                                        S.vsts(rkv_batch[row, hc_mult], rstd_v_f32, dist='ONEPT_B32')
                                                else:
                                                    rstd_v_f32 = S.vld(rstd_v_ub[0], dist='BRC_B32')

                                            gates_f32 = S.alloc_local((2,), T.float32)
                                            for head_id in T.unroll(2, explicit=True):
                                                raw_dot, gate, rstd_x_f32, rstd_k_f32 = _compute_head_gate_2d(
                                                    x_ub,
                                                    k_ub,
                                                    weight_ub,
                                                    head_id,
                                                    h_base + head_id,
                                                    one,
                                                    zero,
                                                    eps_vec,
                                                    inv_hidden_vec,
                                                )
                                                if save_for_backward:
                                                    S.vsts(dot_batch[row, h_base + head_id], raw_dot, dist='ONEPT_B32')
                                                    S.vsts(gate_batch[row, h_base + head_id], gate, dist='ONEPT_B32')
                                                    S.vsts(
                                                        rx_batch[row, h_base + head_id],
                                                        rstd_x_f32,
                                                        dist='ONEPT_B32',
                                                    )
                                                    S.vsts(
                                                        rkv_batch[row, h_base + head_id],
                                                        rstd_k_f32,
                                                        dist='ONEPT_B32',
                                                    )
                                                gates_f32[head_id] = S.vdupv(gate)
                                                if has_value_norm:
                                                    gates_f32[head_id] = S.vmul(gates_f32[head_id], rstd_v_f32)

                                            _apply_gated_value_2d(x_ub, v_ub, wv_ub, gates_f32, 2)

                                        T.copy(x_ub, output_target[tok, h_base : h_base + 2, :])

                                if save_for_backward:
                                    _flush_stats_block(
                                        dot_batch,
                                        gate_batch,
                                        rx_batch,
                                        rkv_batch,
                                        mask_ub,
                                        dot_row_ub,
                                        gate_row_ub,
                                        rx_row_ub,
                                        rkv_row_ub,
                                        dot_out,
                                        gate_score,
                                        rstd_x,
                                        rstd_kv,
                                        blk_tok,
                                        cur_rows,
                                    )
                        else:
                            for step in T.Pipelined(my_tokens * 2, num_stages=num_stages):
                                row = step // 2
                                pair = step % 2
                                tok = tok_start + row
                                h_base = pair * 2

                                T.copy(hidden_states[tok, h_base : h_base + 2, :], x_ub, l2_cache_ctrl='NOTALLOC_KEEP')
                                T.copy(kv[tok, h_base : h_base + 2, :], k_ub, l2_cache_ctrl='NOTALLOC_KEEP')
                                T.copy(kv[tok, hc_mult, :], v_ub)

                                with T.SimdVF():
                                    one = S.vdup(1.0, T.float32)
                                    zero = S.vdup(0.0, T.float32)
                                    eps_vec = S.vdup(eps, T.float32)
                                    inv_hidden_vec = S.vdup(1.0 / hidden_size, T.float32)

                                    rstd_v_f32 = S.alloc_var(T.float32)
                                    if has_value_norm:
                                        if pair == 0:
                                            rstd_v_f32 = _compute_rstd_v(v_ub, one, zero)
                                            S.vsts(rstd_v_ub[0], rstd_v_f32, dist='ONEPT_B32')
                                        else:
                                            rstd_v_f32 = S.vld(rstd_v_ub[0], dist='BRC_B32')

                                    gates_f32 = S.alloc_local((2,), T.float32)
                                    for head_id in T.unroll(2, explicit=True):
                                        _, gate, _, _ = _compute_head_gate_2d(
                                            x_ub,
                                            k_ub,
                                            weight_ub,
                                            head_id,
                                            h_base + head_id,
                                            one,
                                            zero,
                                            eps_vec,
                                            inv_hidden_vec,
                                        )
                                        gates_f32[head_id] = S.vdupv(gate)
                                        if has_value_norm:
                                            gates_f32[head_id] = S.vmul(gates_f32[head_id], rstd_v_f32)

                                    _apply_gated_value_2d(x_ub, v_ub, wv_ub, gates_f32, 2)

                                T.copy(x_ub, output_target[tok, h_base : h_base + 2, :])

        if use_fallback_2h_coal:
            with T.Kernel(num_vec_cores) as core_id:
                weight_ub = T.alloc_shared((2, hidden_size), T.float32)
                if has_value_norm:
                    wv_ub = T.alloc_shared((hidden_size,), wv_dtype)
                else:
                    wv_ub = weight_ub
                x_ub = T.alloc_shared((2, hidden_size), x_dtype)
                k_ub = T.alloc_shared((2, hidden_size), T.bfloat16)
                v_ub = T.alloc_shared((hidden_size,), T.bfloat16)
                dot_batch = T.alloc_shared((rows_per_block, hc_mult), T.float32)
                gate_batch = T.alloc_shared((rows_per_block, hc_mult), T.float32)
                rx_batch = T.alloc_shared((rows_per_block, hc_mult), T.float32)
                rkv_batch = T.alloc_shared((rows_per_block, hc_mult + has_value_norm), T.float32)

                if has_image_token_mask:
                    mask_ub = T.alloc_shared((rows_per_block,), T.bool)
                    dot_row_ub = T.alloc_shared((8,), T.float32)
                    gate_row_ub = T.alloc_shared((8,), T.float32)
                    rx_row_ub = T.alloc_shared((8,), T.float32)
                    rkv_row_ub = T.alloc_shared((8,), T.float32)
                else:
                    mask_ub = dot_batch
                    dot_row_ub = dot_batch
                    gate_row_ub = dot_batch
                    rx_row_ub = dot_batch
                    rkv_row_ub = dot_batch

                T.annotate_buffer_versions(
                    {
                        x_ub: num_stages_2h_coal,
                        k_ub: num_stages_2h_coal,
                        v_ub: num_stages_2h_coal,
                    }
                )

                base_tok = num_tokens // num_vec_cores
                rem_tok = num_tokens % num_vec_cores
                my_tokens = base_tok + T.if_then_else(core_id < rem_tok, 1, 0)
                tok_start = core_id * base_tok + T.min(core_id, rem_tok)

                if my_tokens > 0:
                    if has_value_norm:
                        T.copy(weight_value, wv_ub)
                    num_blocks = (my_tokens + rows_per_block - 1) // rows_per_block
                    for blk_idx in T.serial(num_blocks):
                        blk_tok = tok_start + blk_idx * rows_per_block
                        cur_rows = T.min(rows_per_block, my_tokens - blk_idx * rows_per_block)

                        if has_image_token_mask:
                            T.copy(image_token_mask[blk_tok : blk_tok + cur_rows], mask_ub[:cur_rows])

                        for hg in T.serial(2):
                            h_base = hg * 2
                            T.copy(weight_xk_fused[h_base : h_base + 2, :], weight_ub)

                            for row in T.Pipelined(cur_rows, num_stages=num_stages_2h_coal):
                                tok = blk_tok + row
                                if has_image_token_mask and mask_ub[row]:
                                    if not inplace:
                                        T.copy(
                                            hidden_states[tok, h_base : h_base + 2, :],
                                            x_ub,
                                            l2_cache_ctrl='NOTALLOC_KEEP',
                                        )
                                        T.copy(x_ub, output_target[tok, h_base : h_base + 2, :])
                                else:
                                    T.copy(
                                        hidden_states[tok, h_base : h_base + 2, :],
                                        x_ub,
                                        l2_cache_ctrl='NOTALLOC_KEEP',
                                    )
                                    T.copy(kv[tok, h_base : h_base + 2, :], k_ub, l2_cache_ctrl='NOTALLOC_KEEP')
                                    T.copy(kv[tok, hc_mult, :], v_ub)

                                    with T.SimdVF():
                                        one = S.vdup(1.0, T.float32)
                                        zero = S.vdup(0.0, T.float32)
                                        eps_vec = S.vdup(eps, T.float32)
                                        inv_hidden_vec = S.vdup(1.0 / hidden_size, T.float32)

                                        rstd_v_f32 = S.alloc_var(T.float32)
                                        if has_value_norm:
                                            if hg == 0:
                                                rstd_v_f32 = _compute_rstd_v(v_ub, one, zero)
                                                S.vsts(rkv_batch[row, hc_mult], rstd_v_f32, dist='ONEPT_B32')
                                            else:
                                                rstd_v_f32 = S.vld(rkv_batch[row, hc_mult], dist='BRC_B32')

                                        gates_f32 = S.alloc_local((2,), T.float32)
                                        for head_id in T.unroll(2, explicit=True):
                                            raw_dot, gate, rstd_x_f32, rstd_k_f32 = _compute_head_gate_2d(
                                                x_ub,
                                                k_ub,
                                                weight_ub,
                                                head_id,
                                                head_id,
                                                one,
                                                zero,
                                                eps_vec,
                                                inv_hidden_vec,
                                            )
                                            S.vsts(dot_batch[row, h_base + head_id], raw_dot, dist='ONEPT_B32')
                                            S.vsts(gate_batch[row, h_base + head_id], gate, dist='ONEPT_B32')
                                            S.vsts(rx_batch[row, h_base + head_id], rstd_x_f32, dist='ONEPT_B32')
                                            S.vsts(rkv_batch[row, h_base + head_id], rstd_k_f32, dist='ONEPT_B32')
                                            gates_f32[head_id] = S.vdupv(gate)
                                            if has_value_norm:
                                                gates_f32[head_id] = S.vmul(gates_f32[head_id], rstd_v_f32)

                                        _apply_gated_value_2d(x_ub, v_ub, wv_ub, gates_f32, 2)

                                    T.copy(x_ub, output_target[tok, h_base : h_base + 2, :])

                        _flush_stats_block(
                            dot_batch,
                            gate_batch,
                            rx_batch,
                            rkv_batch,
                            mask_ub,
                            dot_row_ub,
                            gate_row_ub,
                            rx_row_ub,
                            rkv_row_ub,
                            dot_out,
                            gate_score,
                            rstd_x,
                            rstd_kv,
                            blk_tok,
                            cur_rows,
                        )

        if use_unified_1h:
            with T.Kernel(num_vec_cores) as core_id:
                if use_unified_1h_cached:
                    weight_ub = T.alloc_shared((hc_mult, hidden_size), T.float32)
                else:
                    weight_ub = T.alloc_shared((hidden_size,), T.float32)
                if has_value_norm:
                    wv_ub = T.alloc_shared((hidden_size,), wv_dtype)
                else:
                    wv_ub = weight_ub

                x_ub = T.alloc_shared((hidden_size,), x_dtype)
                k_ub = T.alloc_shared((hidden_size,), T.bfloat16)
                v_ub = T.alloc_shared((hidden_size,), T.bfloat16)
                rstd_v_ub = T.alloc_shared((8,), T.float32)

                if has_image_token_mask:
                    mask_ub = T.alloc_shared((rows_1h,), T.bool)
                else:
                    mask_ub = rstd_v_ub

                if save_for_backward:
                    dot_batch = T.alloc_shared((rows_1h, hc_mult), T.float32)
                    gate_batch = T.alloc_shared((rows_1h, hc_mult), T.float32)
                    rx_batch = T.alloc_shared((rows_1h, hc_mult), T.float32)
                    rkv_batch = T.alloc_shared((rows_1h, hc_mult + has_value_norm), T.float32)
                    if has_image_token_mask:
                        dot_row_ub = T.alloc_shared((8,), T.float32)
                        gate_row_ub = T.alloc_shared((8,), T.float32)
                        rx_row_ub = T.alloc_shared((8,), T.float32)
                        rkv_row_ub = T.alloc_shared((8,), T.float32)
                    else:
                        dot_row_ub = rstd_v_ub
                        gate_row_ub = rstd_v_ub
                        rx_row_ub = rstd_v_ub
                        rkv_row_ub = rstd_v_ub

                bv_1h = {x_ub: num_stages_1h, k_ub: num_stages_1h, v_ub: num_stages_1h}
                if not use_unified_1h_cached:
                    bv_1h[weight_ub] = num_stages_1h
                T.annotate_buffer_versions(bv_1h)

                base_tok = num_tokens // num_vec_cores
                rem_tok = num_tokens % num_vec_cores
                my_tokens = base_tok + T.if_then_else(core_id < rem_tok, 1, 0)
                tok_start = core_id * base_tok + T.min(core_id, rem_tok)

                if my_tokens > 0:
                    if use_unified_1h_cached:
                        T.copy(weight_xk_fused, weight_ub)
                    if has_value_norm:
                        T.copy(weight_value, wv_ub)

                    if save_for_backward or has_image_token_mask:
                        num_blocks = (my_tokens + rows_1h - 1) // rows_1h
                        for blk_idx in T.serial(num_blocks):
                            blk_tok = tok_start + blk_idx * rows_1h
                            cur_rows = T.min(rows_1h, my_tokens - blk_idx * rows_1h)

                            if has_image_token_mask:
                                T.copy(image_token_mask[blk_tok : blk_tok + cur_rows], mask_ub[:cur_rows])

                            for step in T.Pipelined(cur_rows * hc_mult, num_stages=num_stages_1h):
                                row = step // hc_mult
                                h_idx = step % hc_mult
                                tok = blk_tok + row

                                if has_image_token_mask and mask_ub[row]:
                                    if not inplace:
                                        T.copy(hidden_states[tok, h_idx, :], x_ub, l2_cache_ctrl='NOTALLOC_KEEP')
                                        T.copy(x_ub, output_target[tok, h_idx, :])
                                else:
                                    T.copy(hidden_states[tok, h_idx, :], x_ub, l2_cache_ctrl='NOTALLOC_KEEP')
                                    T.copy(kv[tok, h_idx, :], k_ub, l2_cache_ctrl='NOTALLOC_KEEP')
                                    T.copy(kv[tok, hc_mult, :], v_ub)
                                    if not use_unified_1h_cached:
                                        T.copy(weight_xk_fused[h_idx, :], weight_ub)

                                    with T.SimdVF():
                                        one = S.vdup(1.0, T.float32)
                                        zero = S.vdup(0.0, T.float32)
                                        eps_vec = S.vdup(eps, T.float32)
                                        inv_hidden_vec = S.vdup(1.0 / hidden_size, T.float32)

                                        rstd_v_f32 = S.alloc_var(T.float32)
                                        if has_value_norm:
                                            if h_idx == 0:
                                                rstd_v_f32 = _compute_rstd_v(v_ub, one, zero)
                                                S.vsts(rstd_v_ub[0], rstd_v_f32, dist='ONEPT_B32')
                                                if save_for_backward:
                                                    S.vsts(rkv_batch[row, hc_mult], rstd_v_f32, dist='ONEPT_B32')
                                            else:
                                                rstd_v_f32 = S.vld(rstd_v_ub[0], dist='BRC_B32')

                                        raw_dot, gate, rstd_x_f32, rstd_k_f32 = _compute_head_gate_1d(
                                            x_ub,
                                            k_ub,
                                            weight_ub,
                                            h_idx,
                                            use_unified_1h_cached,
                                            one,
                                            zero,
                                            eps_vec,
                                            inv_hidden_vec,
                                        )
                                        if save_for_backward:
                                            S.vsts(dot_batch[row, h_idx], raw_dot, dist='ONEPT_B32')
                                            S.vsts(gate_batch[row, h_idx], gate, dist='ONEPT_B32')
                                            S.vsts(rx_batch[row, h_idx], rstd_x_f32, dist='ONEPT_B32')
                                            S.vsts(rkv_batch[row, h_idx], rstd_k_f32, dist='ONEPT_B32')
                                        gate_f32 = S.vdupv(gate)
                                        if has_value_norm:
                                            gate_f32 = S.vmul(gate_f32, rstd_v_f32)

                                        _apply_gated_value_1d(x_ub, v_ub, wv_ub, gate_f32)

                                    T.copy(x_ub, output_target[tok, h_idx, :])

                            if save_for_backward:
                                _flush_stats_block(
                                    dot_batch,
                                    gate_batch,
                                    rx_batch,
                                    rkv_batch,
                                    mask_ub,
                                    dot_row_ub,
                                    gate_row_ub,
                                    rx_row_ub,
                                    rkv_row_ub,
                                    dot_out,
                                    gate_score,
                                    rstd_x,
                                    rstd_kv,
                                    blk_tok,
                                    cur_rows,
                                )
                    else:
                        for step in T.Pipelined(my_tokens * hc_mult, num_stages=num_stages_1h):
                            row = step // hc_mult
                            h_idx = step % hc_mult
                            tok = tok_start + row

                            T.copy(hidden_states[tok, h_idx, :], x_ub, l2_cache_ctrl='NOTALLOC_KEEP')
                            T.copy(kv[tok, h_idx, :], k_ub, l2_cache_ctrl='NOTALLOC_KEEP')
                            T.copy(kv[tok, hc_mult, :], v_ub)
                            if not use_unified_1h_cached:
                                T.copy(weight_xk_fused[h_idx, :], weight_ub)

                            with T.SimdVF():
                                one = S.vdup(1.0, T.float32)
                                zero = S.vdup(0.0, T.float32)
                                eps_vec = S.vdup(eps, T.float32)
                                inv_hidden_vec = S.vdup(1.0 / hidden_size, T.float32)

                                rstd_v_f32 = S.alloc_var(T.float32)
                                if has_value_norm:
                                    if h_idx == 0:
                                        rstd_v_f32 = _compute_rstd_v(v_ub, one, zero)
                                        S.vsts(rstd_v_ub[0], rstd_v_f32, dist='ONEPT_B32')
                                    else:
                                        rstd_v_f32 = S.vld(rstd_v_ub[0], dist='BRC_B32')

                                _, gate, _, _ = _compute_head_gate_1d(
                                    x_ub,
                                    k_ub,
                                    weight_ub,
                                    h_idx,
                                    use_unified_1h_cached,
                                    one,
                                    zero,
                                    eps_vec,
                                    inv_hidden_vec,
                                )
                                gate_f32 = S.vdupv(gate)
                                if has_value_norm:
                                    gate_f32 = S.vmul(gate_f32, rstd_v_f32)

                                _apply_gated_value_1d(x_ub, v_ub, wv_ub, gate_f32)

                            T.copy(x_ub, output_target[tok, h_idx, :])

        if use_fallback:
            num_head_groups = hc_mult // fallback_heads
            with T.Kernel(num_vec_cores) as core_id:
                weight_ub = T.alloc_shared((fallback_heads, hidden_size), T.float32)
                if has_value_norm:
                    wv_ub = T.alloc_shared((hidden_size,), wv_dtype)
                else:
                    wv_ub = weight_ub
                x_ub = T.alloc_shared((fallback_heads, hidden_size), x_dtype)
                k_ub = T.alloc_shared((fallback_heads, hidden_size), T.bfloat16)
                v_ub = T.alloc_shared((hidden_size,), T.bfloat16)
                buffer_versions = {
                    x_ub: fallback_stages,
                    k_ub: fallback_stages,
                    v_ub: fallback_stages,
                }
                if save_for_backward:
                    gate_ub = T.alloc_shared((8,), T.float32)
                    dot_ub = T.alloc_shared((8,), T.float32)
                    rstd_x_ub = T.alloc_shared((8,), T.float32)
                    rstd_k_ub = T.alloc_shared((8,), T.float32)
                    buffer_versions.update(
                        {
                            gate_ub: fallback_stages,
                            dot_ub: fallback_stages,
                            rstd_x_ub: fallback_stages,
                            rstd_k_ub: fallback_stages,
                        }
                    )
                    if has_value_norm:
                        rstd_v_ub = T.alloc_shared((8,), T.float32)
                        buffer_versions[rstd_v_ub] = fallback_stages
                    else:
                        rstd_v_ub = gate_ub
                else:
                    gate_ub = weight_ub
                    dot_ub = weight_ub
                    rstd_x_ub = weight_ub
                    rstd_k_ub = weight_ub
                    rstd_v_ub = weight_ub
                if fallback_stages >= 2:
                    T.annotate_buffer_versions(buffer_versions)

                if num_vec_cores % num_head_groups == 0:
                    if core_id < num_tokens * num_head_groups:
                        head_group = core_id % num_head_groups
                        head_base = head_group * fallback_heads
                        T.copy(weight_xk_fused[head_base : head_base + fallback_heads, :], weight_ub)
                        if has_value_norm:
                            T.copy(weight_value, wv_ub)

                        for token_id, task_head_group in T.Persistent(
                            [num_tokens, num_head_groups],
                            num_vec_cores,
                            core_id,
                            group_size=num_head_groups,
                            num_stages=fallback_stages,
                        ):
                            _fallback_token_body(
                                token_id,
                                task_head_group,
                                hidden_states,
                                kv,
                                image_token_mask,
                                output_target,
                                dot_out,
                                gate_score,
                                rstd_x,
                                rstd_kv,
                                weight_ub,
                                wv_ub,
                                x_ub,
                                k_ub,
                                v_ub,
                                gate_ub,
                                dot_ub,
                                rstd_x_ub,
                                rstd_k_ub,
                                rstd_v_ub,
                            )
                else:
                    base_tok = num_tokens // num_vec_cores
                    rem_tok = num_tokens % num_vec_cores
                    my_tokens = base_tok + T.if_then_else(core_id < rem_tok, 1, 0)
                    tok_start = core_id * base_tok + T.min(core_id, rem_tok)

                    if my_tokens > 0:
                        if has_value_norm:
                            T.copy(weight_value, wv_ub)
                        for hg in T.serial(num_head_groups):
                            task_head_base = hg * fallback_heads
                            T.copy(weight_xk_fused[task_head_base : task_head_base + fallback_heads, :], weight_ub)

                            for si in T.Pipelined(my_tokens, num_stages=fallback_stages):
                                _fallback_token_body(
                                    tok_start + si,
                                    hg,
                                    hidden_states,
                                    kv,
                                    image_token_mask,
                                    output_target,
                                    dot_out,
                                    gate_score,
                                    rstd_x,
                                    rstd_kv,
                                    weight_ub,
                                    wv_ub,
                                    x_ub,
                                    k_ub,
                                    v_ub,
                                    gate_ub,
                                    dot_ub,
                                    rstd_x_ub,
                                    rstd_k_ub,
                                    rstd_v_ub,
                                )

    return engram_gate_fwd_kernel_asc
