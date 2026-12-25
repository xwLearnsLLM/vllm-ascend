# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

# Implements the index mapping defined by DeepInfer candidate_blocks.restore_candidate_indices_inplace.

"""Fused in-place candidate-index restore (CATLASS TLA kernel, Ascend 950).

Implements the DeepInfer ``restore_candidate_indices_inplace`` semantics:

    slot = p // block; off = p % block
    restored = candidate_blocks[row, slot] * block + off
    invalid slot / negative block id -> -1

as one small TLA kernel (one block per row, one SIMT loop over ``topk``), so the
restore does not fan out into a chain of tensor-ops on the NPU.
"""

from functools import lru_cache

import catlass.tla as tla

from ._deepselect_reference_tla import _THREADS, _rows_extent, _view, _window
from ._metadata_launch import bind_metadata_kernel, metadata_device, metadata_stream


# Map each compact position through its row's candidate IDs and overwrite the TopK indices in place.
@tla.kernel
def _restore_indices(
    compact: tla.Tensor,
    candidates: tla.Tensor,
    rows: tla.Constexpr[int],
    k: tla.Constexpr[int],
    block: tla.Constexpr[int],
    blocks: tla.Constexpr[int],
) -> None:
    capacity = blocks * block
    # Align the candidate cache to 32 bytes without padding K in global memory.
    pitch = (k + 7) // 8 * 8
    arena = tla.allocate(4 * (pitch + (blocks + 7) // 8 * 8), tla.UInt8, tla.AddressSpace.ub, 256)
    ids = _view(arena, 0, k, tla.Int32)
    cache = _view(arena, 4 * pitch, blocks, tla.Int32)
    with tla.vector():
        for row in tla.range(tla.arch.block_idx(), tla.arch.block_num(), tla.arch.block_num()):
            # Compute flat GM offsets in 64 bits for large batches.
            dst = row.to(tla.Int64) * tla.Int64(k)
            cbase = row.to(tla.Int64) * tla.Int64(blocks)
            tla.copy(ids, _window(compact.ptr + dst, k))
            tla.copy(cache, _window(candidates.ptr + cbase, blocks))
            tla.pipe_barrier(tla.pipes.ALL)
            with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
                tid, _, _ = tla.arch.thread_idx()
                for i in tla.range(tid, k, _THREADS):
                    p = ids[i].to(tla.Int32)
                    # Reject padding before indexing the candidate cache. A negative block ID also maps to -1.
                    if (p >= 0) and (p < capacity):
                        bid = cache[p // block].to(tla.Int32)
                        if bid >= 0:
                            ids[i] = (bid * block + (p % block)).to(tla.Int32)
                        else:
                            ids[i] = tla.Int32(-1)
                    else:
                        ids[i] = tla.Int32(-1)
            tla.pipe_barrier(tla.pipes.ALL)
            # Wait for SIMT writes before the in-place DMA and for DMA completion before reusing ids.
            tla.copy(_window(compact.ptr + dst, k), ids)
            tla.pipe_barrier(tla.pipes.ALL)


@lru_cache(maxsize=32)
def _restore_artifact(rows, k, block, blocks):
    """Bind a restore kernel specialized for the row bucket, K and candidate geometry."""
    artifact = tla.compile(
        _restore_indices,
        tla.make_fake_tensor(tla.Int32, rows * k, 1),
        tla.make_fake_tensor(tla.Int32, rows * blocks, 1),
        rows,
        k,
        block,
        blocks,
        options="--npu-arch 3510",
    )
    return bind_metadata_kernel(artifact, 2)


def restore_inplace(compact_indices, candidate_blocks, block_size):
    """Restore logical token indices on the current stream."""
    rows, k = compact_indices.shape
    blocks = candidate_blocks.shape[1]
    device = compact_indices.device
    artifact = _restore_artifact(_rows_extent(rows), k, block_size, blocks)
    with metadata_device(device):
        artifact(
            compact_indices,
            candidate_blocks,
            block_num=rows,
            stream=metadata_stream(device),
        )
