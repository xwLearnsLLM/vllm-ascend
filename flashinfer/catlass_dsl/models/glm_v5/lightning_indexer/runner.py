"""Dispatch LightningIndexer segments across PR/DT-tuned flagship and generalized CATLASS-DSL paths."""

from contextlib import nullcontext

from flashinfer import config
from flashinfer.operators.models.glm_v5.lightning_indexer.validated import device_topology

_LOADED = None


def _as_contiguous(tensor):
    return tensor if tensor.is_contiguous() else tensor.contiguous()


def _load_backends():
    global _LOADED  # pylint: disable=global-statement
    if _LOADED is None:
        try:
            from .direct_short import run_direct_short, run_visible_range_fill
            from .general_li import run_general_li
            from .mode0 import run_sparse_mode0, run_ub_compact_causal
        except ModuleNotFoundError as exc:
            if exc.name != "catlass":
                raise
            raise RuntimeError("Install the catlass-dsl extra to run LightningIndexer") from exc
        _LOADED = (run_direct_short, run_visible_range_fill, run_general_li, run_sparse_mode0, run_ub_compact_causal)
    return _LOADED


def _run_flagship_segment(q_seg, k_seg, w_seg, dst_seg, *, is_causal, cube_cores, backends):
    """Run flagship (N1=32, D=128, topk=2048) segment of any positive (q_len, k_len)."""
    run_direct_short, run_visible_range_fill, run_general_li, run_sparse_mode0, run_ub_compact_causal = backends
    q_len, k_len = q_seg.shape[1], k_seg.shape[1]
    dev_idx = q_seg.device.index

    if k_len <= 2048:
        vis_offset = (k_len - q_len) if is_causal else 0
        run_visible_range_fill(dst_seg.reshape(-1), q_len, k_len, vis_offset, is_causal=is_causal, dev_idx=dev_idx)
        return

    if is_causal and q_len > k_len:
        empty = q_len - k_len
        dst_seg[:, :empty].fill_(-1)
        q_seg = q_seg[:, empty:]
        w_seg = w_seg[:, empty:]
        dst_seg = dst_seg[:, empty:]
        q_len = k_len

    # For S2 <= 16384, direct_short (single-pass in-UB) outperforms 2-stage Split-K across all S1.
    if k_len <= 16384:
        run_direct_short(q_seg, k_seg, w_seg, dst_seg, is_causal=is_causal)
        return

    # For S2 > 16384, route small-S1 regimes where 2D Split-Q x Split-K outperforms Split-Q:
    # S1 <= 32 for 16K < S2 <= 64K, and S1 <= 2*cube_cores + 8 (64 on 28-core PR) for S2 > 64K.
    split_k_q_limit = (cube_cores * 2 + 8) if k_len > 65536 else max(32, cube_cores)
    if q_len <= split_k_q_limit:
        run_general_li(q_seg, k_seg, w_seg, dst_seg, topk=2048, is_causal=is_causal)
        return

    # Slab S1 in <= 65536-row (8-aligned) blocks so arbitrary S1 > 65536 stays memory-bounded.
    max_slab = 65536
    for r0 in range(0, q_len, max_slab):
        r1 = min(r0 + max_slab, q_len)
        slab_len = r1 - r0
        q_slab = q_seg[:, r0:r1]
        w_slab = w_seg[:, r0:r1]
        out_slab = dst_seg[:, r0:r1]
        if is_causal:
            k_end = k_len - q_len + r1
            if k_end <= 0:
                out_slab.fill_(-1)
                continue
            k_slab = k_seg[:, :k_end]
            if k_end <= 16384:
                run_direct_short(q_slab, k_slab, w_slab, out_slab, is_causal=True)
                continue
            rem = slab_len % 8
            main_r = slab_len - rem
            if main_r >= 8 and (rem == 0 or main_r >= 32):
                k_main = k_end - rem
                if k_main <= 16384:
                    run_direct_short(
                        q_slab[:, :main_r],
                        k_slab[:, :k_main],
                        w_slab[:, :main_r],
                        out_slab[:, :main_r],
                        is_causal=True,
                    )
                else:
                    run_ub_compact_causal(
                        q_slab[:, :main_r],
                        k_slab[:, :k_main],
                        w_slab[:, :main_r],
                        out_slab[:, :main_r],
                    )
                if rem > 0:
                    run_general_li(
                        q_slab[:, main_r:],
                        k_slab,
                        w_slab[:, main_r:],
                        out_slab[:, main_r:],
                        topk=2048,
                        is_causal=True,
                    )
            else:
                run_general_li(q_slab, k_slab, w_slab, out_slab, topk=2048, is_causal=True)
        else:
            if slab_len >= 8 and (slab_len % 8 == 0 or slab_len >= 32):
                run_sparse_mode0(q_slab, k_seg, w_slab, out_slab)
            else:
                run_general_li(q_slab, k_seg, w_slab, out_slab, topk=2048, is_causal=False)


def _run_single_segment(q_seg, k_seg, w_seg, dst_seg, *, topk_length, is_causal, cube_cores, backends):
    """Run a single contiguous [1, S1, N1, D] segment into contiguous [1, S1, 1, topk_length] dst_seg."""
    q_len, n_head, head_dim = q_seg.shape[1], q_seg.shape[2], q_seg.shape[3]
    k_len = k_seg.shape[1]
    if q_len <= 0:
        return
    if k_len <= 0:
        dst_seg.fill_(-1)
        return
    if n_head == 32 and head_dim == 128 and topk_length == 2048:
        _run_flagship_segment(
            q_seg, k_seg, w_seg, dst_seg, is_causal=is_causal, cube_cores=cube_cores, backends=backends
        )
        return
    run_general_li = backends[2]
    run_general_li(q_seg, k_seg, w_seg, dst_seg, topk=topk_length, is_causal=is_causal)


def run(
    query,
    key,
    weights,
    sparse_indices,
    sparse_values,
    actual_seq_lengths_query=None,
    actual_seq_lengths_key=None,
    topk_length=2048,
    return_value=False,
    sparse_mode=1,
):
    import torch

    if config.jit_disabled():
        raise RuntimeError("LightningIndexer requires CATLASS DSL JIT")
    backends = _load_backends()

    dev = query.device
    ctx = nullcontext() if dev.index == torch.npu.current_device() else torch.npu.device(dev)
    with ctx:
        cube_cores, _, _ = device_topology(dev)
        # Direct output avoids a second full index tensor on the asynchronous path.
        # Keep the temporary when a caller supplies a non-contiguous output or aliased storage.
        storage = sparse_indices.untyped_storage().data_ptr()
        direct = (
            None
            if (
                not sparse_indices.is_contiguous()
                or query.untyped_storage().data_ptr() == storage
                or key.untyped_storage().data_ptr() == storage
                or weights.untyped_storage().data_ptr() == storage
            )
            else sparse_indices
        )
        is_causal = sparse_mode == 1

        if query.ndim == 4:
            for batch_idx in range(query.shape[0]):
                q_b = _as_contiguous(query[batch_idx : batch_idx + 1])
                k_b = _as_contiguous(key[batch_idx : batch_idx + 1])
                w_b = _as_contiguous(weights[batch_idx : batch_idx + 1])
                dst_b = (
                    torch.empty((1, q_b.shape[1], 1, topk_length), dtype=torch.int32, device=dev)
                    if direct is None
                    else direct[batch_idx : batch_idx + 1]
                )
                _run_single_segment(
                    q_b,
                    k_b,
                    w_b,
                    dst_b,
                    topk_length=topk_length,
                    is_causal=is_causal,
                    cube_cores=cube_cores,
                    backends=backends,
                )
                if direct is None:
                    sparse_indices[batch_idx : batch_idx + 1].copy_(dst_b)
        else:
            q_ends = (query.shape[0],) if actual_seq_lengths_query is None else actual_seq_lengths_query
            k_ends = (key.shape[0],) if actual_seq_lengths_key is None else actual_seq_lengths_key
            q_start = k_start = 0
            for q_end, k_end in zip(q_ends, k_ends):
                q_len = q_end - q_start
                if q_len > 0:
                    q_seg = _as_contiguous(query[q_start:q_end]).unsqueeze(0)
                    k_seg = _as_contiguous(key[k_start:k_end]).unsqueeze(0)
                    w_seg = _as_contiguous(weights[q_start:q_end]).unsqueeze(0)
                    dst_seg = (
                        torch.empty((1, q_len, 1, topk_length), dtype=torch.int32, device=dev)
                        if direct is None
                        else direct[q_start:q_end].unsqueeze(0)
                    )
                    _run_single_segment(
                        q_seg,
                        k_seg,
                        w_seg,
                        dst_seg,
                        topk_length=topk_length,
                        is_causal=is_causal,
                        cube_cores=cube_cores,
                        backends=backends,
                    )
                    if direct is None:
                        sparse_indices[q_start:q_end].copy_(dst_seg.squeeze(0))
                q_start, k_start = q_end, k_end

        if return_value:
            from .values import compute_sparse_values

            val_storage = sparse_values.untyped_storage().data_ptr()
            val_target = (
                torch.empty(sparse_values.shape, dtype=sparse_values.dtype, device=sparse_values.device)
                if (
                    not sparse_values.is_contiguous()
                    or query.untyped_storage().data_ptr() == val_storage
                    or key.untyped_storage().data_ptr() == val_storage
                    or weights.untyped_storage().data_ptr() == val_storage
                    or sparse_indices.untyped_storage().data_ptr() == val_storage
                )
                else sparse_values
            )
            compute_sparse_values(
                query,
                key,
                weights,
                sparse_indices,
                val_target,
                actual_seq_lengths_query=actual_seq_lengths_query,
                actual_seq_lengths_key=actual_seq_lengths_key,
            )
            if val_target.data_ptr() != sparse_values.data_ptr():
                sparse_values.copy_(val_target)
