"""Device-side metadata packing and per-core schedule kernels for QLI.

Merged from the pack-plan kernel and the fused grouping/schedule kernel.
"""

# pylint: disable=consider-using-min-builtin,consider-using-max-builtin

from threading import Lock

import catlass.tla as tla
import torch

from .kernels import bind_metadata_kernel, metadata_device, metadata_stream
from .layout import ALIGNED_RUN_ROWS, CANDIDATE_BLOCK_SIZE, CANDIDATE_CAPACITY, ROWS_PER_REQUEST
from ._score import _PAIR_TILE_COST, _TILE, _bind_row

CHUNK_ROWS = 4096
_PLANS = {}
_PACK_SCHEDULES = {}
_PACK_CACHE = 16
_PACK_SCHEDULES_LOCK = Lock()

_Q = ROWS_PER_REQUEST
_PAIRS = _Q // 2

_FIXED_TILE_WEIGHT = 0
# Eight 64-token pages per KV tile double the fixed per-token page-copy cost
# relative to four 128-token pages, so only page64 schedules charge for it.
_PAGE_TILE_WEIGHTS = {64: 32, 128: 0}


def fixed_tile_weight(page_kv):
    if page_kv is None:
        return int(_FIXED_TILE_WEIGHT)
    return int(_PAGE_TILE_WEIGHTS.get(int(page_kv), _FIXED_TILE_WEIGHT))


def _metadata_threads(rows_cap):
    return 512 if rows_cap >= 4096 else 256


@tla.jit
def _ragged_pair_ctx(vis, sidx, start, take, rows, pair):
    pc = tla.Int32(0)
    for rr in tla.range_constexpr(0, 2):
        slot = pair * 2 + rr
        src_row = sidx[tla.min(start + slot, rows - 1)]
        pv = tla.where(slot < take, vis[src_row], tla.Int32(0))
        pc = max(pc, pv)
    return pc


@tla.jit
def _ragged_block_pairs(vis, sidx, run_start, run_boff, num_runs, rows, block, block_iters):
    left, right = tla.Int32(0), num_runs
    for _ in tla.range_constexpr(0, block_iters):
        active_b = left < right
        mid = tla.where(active_b, (left + right) // 2, tla.Int32(0))
        le_b = run_boff[mid] <= block
        left = tla.where(active_b, tla.where(le_b, mid + 1, left), left)
        right = tla.where(active_b, tla.where(le_b, right, mid), right)
    rid = left - 1
    st = run_start[rid]
    next_rid = tla.min(rid + 1, num_runs - 1)
    en = tla.where(rid + 1 < num_runs, run_start[next_rid], rows)
    start = st + (block - run_boff[rid]) * _Q
    take_raw = en - start
    take = tla.where(take_raw > _Q, tla.Int32(_Q), take_raw)
    return (
        _ragged_pair_ctx(vis, sidx, start, take, rows, 0),
        _ragged_pair_ctx(vis, sidx, start, take, rows, 1),
        _ragged_pair_ctx(vis, sidx, start, take, rows, 2),
        _ragged_pair_ctx(vis, sidx, start, take, rows, 3),
        _ragged_pair_ctx(vis, sidx, start, take, rows, 4),
        _ragged_pair_ctx(vis, sidx, start, take, rows, 5),
    )


@tla.jit
def _run(ptr, capacity, count):
    return tla.make_tensor(
        ptr,
        tla.make_layout(
            tla.make_shape(capacity),
            tla.make_stride(1),
            origin_shape=tla.make_shape(count),
            layoutTag=tla.arch.VectorLayout,
        ),
    )


@tla.kernel
def _pack_plan(
    indices: tla.Tensor,
    visible: tla.Tensor,
    packed_vis: tla.Tensor,
    row_map: tla.Tensor,
    rows: tla.Int32,
):
    def scratch(count, dtype):
        return tla.make_tensor(
            tla.allocate(count, dtype, tla.AddressSpace.ub, 32),
            tla.make_layout(tla.make_shape(count), tla.make_stride(1)),
        )

    idx, vis = scratch(CHUNK_ROWS, tla.Int32), scratch(CHUNK_ROWS, tla.Int32)
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=64):
            tid, _, _ = tla.arch.thread_idx()
            for load_row in tla.range(tid, rows, 64):
                idx[load_row] = indices[load_row].to(tla.Int32)
                vis[load_row] = visible[load_row].to(tla.Int32)
            tla.arch.sync_threads()
            if tid == 0:
                packed, first, tail = tla.Int32(0), tla.Int32(0), tla.Int32(0)
                fill_first = tla.Int32(0)
                for scan in tla.range(0, rows):
                    if scan > 0:
                        if idx[scan] != idx[scan - 1]:
                            tail = (_Q - (scan - first) % _Q) % _Q
                            fill_first = packed + tail - _Q
                            for j_in in tla.range(packed, packed + tail):
                                packed_vis[j_in] = tla.Int32(-1)
                                row_map[j_in] = row_map[fill_first]
                            packed, first = packed + tail, scan
                    row_map[packed] = scan
                    packed_vis[packed] = vis[scan]
                    packed = packed + 1
                tail = (_Q - (rows - first) % _Q) % _Q
                fill_first = packed + tail - _Q
                for j_tail in tla.range(packed, packed + tail):
                    packed_vis[j_tail] = tla.Int32(-1)
                    row_map[j_tail] = row_map[fill_first]
                packed = packed + tail
                for slot in tla.range(packed, _Q * rows):
                    packed_vis[slot] = tla.Int32(-1)
                    row_map[slot] = row_map[0]
        tla.pipe_barrier(tla.pipes.ALL)


def fill_pack_plan(indices, visible, rows, packed_vis, row_map):
    """Group ``rows`` consecutive query rows by runs of equal request ids, on the device.

    ``indices`` and ``visible`` are contiguous int32 NPU tensors whose first ``rows``
    elements describe the rows.  The plan is written to the first ``12 * rows`` elements
    of ``packed_vis`` and ``row_map`` (both int32).
    """
    device = indices.device
    tensors = (indices, visible, packed_vis, row_map)
    if rows < 1 or rows > CHUNK_ROWS:
        raise ValueError(f"pack plan needs 1..{CHUNK_ROWS} rows, got {rows}")
    if (
        any(t.dtype != torch.int32 for t in tensors)
        or any(t.device != device or not t.is_contiguous() for t in tensors)
        or packed_vis.numel() < _Q * rows
        or row_map.numel() < _Q * rows
    ):
        raise ValueError("pack plan inputs must be contiguous int32 on one device")
    key = (device,)
    with metadata_device(device):
        launch = _PLANS.get(key)
        if launch is None:
            fake = (
                torch.zeros((CHUNK_ROWS,), dtype=torch.int32),
                torch.zeros((CHUNK_ROWS,), dtype=torch.int32),
                torch.zeros((_Q * CHUNK_ROWS,), dtype=torch.int32),
                torch.zeros((_Q * CHUNK_ROWS,), dtype=torch.int32),
            )
            artifact = tla.compile(_pack_plan, *map(_bind_row, fake), tla.Int32(CHUNK_ROWS), options="--npu-arch 3510")
            launch = bind_metadata_kernel(artifact, len(tensors) + 1)
            _PLANS[key] = launch
        launch(*tensors, rows, block_num=1, stream=metadata_stream(device))


def pack_rows_cap(rows):
    if rows <= 512:
        return 512
    if rows <= 1024:
        return 1024
    if rows <= 2048:
        return 2048
    return CHUNK_ROWS


@tla.kernel
def _pack_plan_schedule(
    indices: tla.Tensor,
    context_lens: tla.Tensor,
    packed_vis: tla.Tensor,
    row_map: tla.Tensor,
    visible_out: tla.Tensor,
    compact_out: tla.Tensor,
    block_counts_out: tla.Tensor,
    bounds: tla.Tensor,
    rows: tla.Int32,
    total_rows: tla.Int32,
    fixed_weight: tla.Int32,
    capacity: tla.Constexpr[int],
    cores: tla.Constexpr[int],
    rows_cap: tla.Constexpr[int],
    threads: tla.Constexpr[int],
    warps: tla.Constexpr[int],
):
    def scratch(count, dtype):
        return tla.make_tensor(
            tla.allocate(count, dtype, tla.AddressSpace.ub, 32),
            tla.make_layout(tla.make_shape(count), tla.make_stride(1)),
        )

    idx = scratch(rows_cap + 6, tla.Int32)
    vis = scratch(rows_cap + 6, tla.Int32)
    b_ctx = scratch(rows_cap, tla.Int32)
    b_cost = scratch(rows_cap, tla.Int32)
    run_start = scratch(rows_cap + 6, tla.Int32)
    run_boff = scratch(rows_cap + 6, tla.Int32)
    skeys = scratch(rows_cap + 6, tla.Int32)
    sidx = scratch(rows_cap + 6, tla.Int32)
    pcount = scratch(2, tla.Int32)
    wflags = scratch(3 * warps + 2, tla.Int32)
    mode = scratch(1, tla.Int32)
    sflag = scratch(2, tla.Int32)
    bcount = scratch(1, tla.Int32)
    soff = scratch(4 * warps + 4, tla.Int32)
    emit_cap = ((rows_cap + ALIGNED_RUN_ROWS - 1) // ALIGNED_RUN_ROWS) * _Q
    emit_cap = ((emit_cap + 7) // 8) * 8
    pool = scratch(2 * emit_cap, tla.Int32)
    emit_info = scratch(2, tla.Int32)
    split_iters = max(1, ((capacity + _TILE - 1) // _TILE).bit_length())
    block_iters = rows_cap.bit_length()
    bound_threads = ((cores + 32) // 32) * 32

    cover = CANDIDATE_CAPACITY * CANDIDATE_BLOCK_SIZE
    vec_done = tla.flag("vec_done", tla.pipes.VECTOR, tla.pipes.MTE3, id=0)
    vec_scalar = tla.flag("vec_scalar", tla.pipes.VECTOR, tla.pipes.SCALAR, id=2)

    with tla.vector():
        gm_ctx = tla.make_tensor(context_lens.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
        gm_idx = tla.make_tensor(indices.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
        ub_ctx = tla.make_tensor(vis.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
        ub_idx = tla.make_tensor(idx.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
        tla.copy(ub_ctx, gm_ctx)
        tla.copy(ub_idx, gm_idx)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=threads):
            tid, _, _ = tla.arch.thread_idx()
            lane = tid % 32
            bad_local = tla.Int32(0)
            unsorted_local = tla.Int32(0)
            n_load_iters = (rows + threads - 1) // threads
            for load_it in tla.range(0, n_load_iters):
                load_row = tid + load_it * threads
                if load_row < rows:
                    clamped = vis[load_row].to(tla.Int32)
                    if clamped < 0:
                        clamped = tla.Int32(0)
                    if clamped > capacity:
                        clamped = tla.Int32(capacity)
                    vis[load_row] = clamped
            tla.arch.sync_threads()
            for det_it in tla.range(0, n_load_iters):
                det_row = tid + det_it * threads
                if det_row < rows and det_row > 0:
                    idx_val = idx[det_row].to(tla.Int32)
                    pidx = idx[det_row - 1].to(tla.Int32)
                    if pidx == idx_val:
                        if vis[det_row] < vis[det_row - 1]:
                            unsorted_local = tla.Int32(1)
                    else:
                        if det_row % ALIGNED_RUN_ROWS != 0:
                            bad_local = tla.Int32(1)
            warp_bad = tla.arch.warp_reduce_sync(bad_local, "max")
            warp_unsorted = tla.arch.warp_reduce_sync(unsorted_local, "max")
            if lane == 0:
                wflags[tid // 32] = warp_bad
                wflags[warps + tid // 32] = warp_unsorted
            tla.arch.sync_threads()
            if tid == 0:
                bad = tla.Int32(0)
                unsorted = tla.Int32(0)
                for wm in tla.range_constexpr(0, warps):
                    if wflags[wm] != 0:
                        bad = tla.Int32(1)
                    if wflags[warps + wm] != 0:
                        unsorted = tla.Int32(1)
                mode[0] = tla.Int32(1) - bad
                sflag[0] = unsorted
            tla.arch.sync_threads()
            base_blocks = (rows + ALIGNED_RUN_ROWS - 1) // ALIGNED_RUN_ROWS
            num_runs = tla.Int32(0)
            if mode[0] != 0:
                if tid == 0:
                    bcount[0] = base_blocks
                    emit_info[0] = tla.Int32(1)
                    emit_info[1] = base_blocks * _Q
                for blk in tla.range(tid, base_blocks, threads):
                    base = blk * ALIGNED_RUN_ROWS
                    real = tla.min(rows - base, ALIGNED_RUN_ROWS)
                    if sflag[0] != 0:
                        for j in tla.range_constexpr(ALIGNED_RUN_ROWS):
                            if j < real:
                                skeys[base + j] = vis[base + j]
                                sidx[base + j] = base + j
                            else:
                                skeys[base + j] = capacity + 1
                                sidx[base + j] = base
                        # Six-element compare-exchange sort; pads stay at the tail and adjacent sorted
                        # rows share a query pair with similar visibility.
                        for pass_i in tla.range_constexpr(ALIGNED_RUN_ROWS - 1):
                            for j in tla.range_constexpr(ALIGNED_RUN_ROWS - 1 - pass_i):
                                aik = base + j
                                if skeys[aik] > skeys[aik + 1]:
                                    ka = skeys[aik]
                                    kb = skeys[aik + 1]
                                    ia = sidx[aik]
                                    ib = sidx[aik + 1]
                                    skeys[aik] = kb
                                    skeys[aik + 1] = ka
                                    sidx[aik] = ib
                                    sidx[aik + 1] = ia
                    else:
                        for j in tla.range_constexpr(ALIGNED_RUN_ROWS):
                            if j < real:
                                sidx[base + j] = base + j
                            else:
                                sidx[base + j] = base
                    sctx = tla.Int32(0)
                    spair_tiles = tla.Int32(0)
                    if sflag[0] == 0:
                        sctx = vis[base + real - 1]
                        for pair in tla.range_constexpr(0, _PAIRS):
                            slot_off = pair * 2
                            v0 = vis[base + tla.min(slot_off, real - 1)]
                            v1 = vis[base + tla.min(slot_off + 1, real - 1)]
                            has1 = slot_off + 1 < real
                            has0 = slot_off < real
                            pair_ctx = tla.where(has0, tla.where(has1, v1, v0), tla.Int32(0))
                            spair_tiles = spair_tiles + (pair_ctx + _TILE - 1) // _TILE
                    else:
                        for pair in tla.range_constexpr(0, _PAIRS):
                            pair_ctx = tla.Int32(0)
                            for rr in tla.range_constexpr(0, 2):
                                slot_off = pair * 2 + rr
                                if slot_off < real:
                                    src = sidx[base + slot_off]
                                    pkv = vis[src]
                                    if pkv > pair_ctx:
                                        pair_ctx = pkv
                            if pair_ctx > sctx:
                                sctx = pair_ctx
                            spair_tiles = spair_tiles + (pair_ctx + _TILE - 1) // _TILE
                    run_boff[blk] = (base << 13) | real
                    stiles = (sctx + _TILE - 1) // _TILE
                    b_ctx[blk] = sctx
                    b_cost[blk] = spair_tiles * _PAIR_TILE_COST + fixed_weight * stiles
                tla.arch.sync_threads()
                if sflag[0] == 0:
                    blk_a = tid // _Q
                    slot_a = tid - blk_a * _Q
                    for pos_a in tla.range(tid, base_blocks * _Q, threads):
                        packed_a = run_boff[blk_a]
                        base_b = packed_a >> 13
                        real_b = packed_a & 8191
                        is_real = slot_a < real_b
                        pool[pos_a] = tla.where(is_real, base_b + slot_a, base_b)
                        pool[emit_cap + pos_a] = tla.where(
                            is_real, vis[base_b + tla.min(slot_a, real_b - 1)], tla.Int32(-1)
                        )
                        slot_a = slot_a + threads % _Q
                        blk_a = blk_a + threads // _Q
                        if slot_a >= _Q:
                            slot_a = slot_a - _Q
                            blk_a = blk_a + 1
                else:
                    for pos_a in tla.range(tid, base_blocks * _Q, threads):
                        blk_a = pos_a // _Q
                        slot_a = pos_a - blk_a * _Q
                        base_a = blk_a * ALIGNED_RUN_ROWS
                        real_a = tla.min(rows - base_a, ALIGNED_RUN_ROWS)
                        if slot_a < real_a:
                            src_a = sidx[base_a + slot_a]
                            pool[pos_a] = src_a
                            pool[emit_cap + pos_a] = vis[src_a]
                        else:
                            pool[pos_a] = sidx[base_a]
                            pool[emit_cap + pos_a] = tla.Int32(-1)
            else:
                # Ragged/unaligned inputs: count equal-id runs, pack each run into its own
                # twelve-row blocks (padding at run end), then bucket-sort rows inside a run
                # when visibility is not already ordered. All steps use the SIMT
                # threads over contiguous row slices.
                for row_i in tla.range(tid, rows, threads):
                    sidx[row_i] = row_i
                # Odd per-thread stride keeps adjacent lanes on distinct UB banks.
                chunk = ((rows + threads - 1) // threads) | 1
                lo = tla.min(tid * chunk, rows)
                hi = tla.min(lo + chunk, rows)
                local_runs = tla.Int32(0)
                if lo < hi:
                    for scan_a in tla.range(lo, hi):
                        if scan_a == 0:
                            local_runs = local_runs + 1
                        else:
                            if idx[scan_a] != idx[scan_a - 1]:
                                local_runs = local_runs + 1
                incl = local_runs
                for sh_run in (1, 2, 4, 8, 16):
                    prev_run = tla.arch.shuffle_sync_up(incl, sh_run)
                    incl = tla.where(lane >= sh_run, incl + prev_run, incl)
                if lane == 31:
                    soff[tid // 32] = incl
                tla.arch.sync_threads()
                warp_base = tla.Int32(0)
                for wb0 in tla.range_constexpr(0, warps - 1):
                    if tid >= (wb0 + 1) * 32:
                        warp_base = warp_base + soff[wb0]
                thread_base = warp_base + incl - local_runs
                acc_runs = thread_base
                if lo < hi:
                    for scan_b in tla.range(lo, hi):
                        is_new = tla.Int32(0)
                        if scan_b == 0:
                            is_new = tla.Int32(1)
                        else:
                            if idx[scan_b] != idx[scan_b - 1]:
                                is_new = tla.Int32(1)
                        if is_new != 0:
                            acc_runs = acc_runs + 1
                            run_start[acc_runs - 1] = scan_b
                if tid == threads - 1:
                    wflags[2 * warps] = thread_base + local_runs
                tla.arch.sync_threads()
                num_runs = wflags[2 * warps].to(tla.Int32)
                # Per-run block counts, max run length and their prefix over runs.
                chunk_r = ((num_runs + threads - 1) // threads) | 1
                rlo = tla.min(tid * chunk_r, num_runs)
                rhi = tla.min(rlo + chunk_r, num_runs)
                local_blocks = tla.Int32(0)
                max_run_local = tla.Int32(0)
                if rlo < rhi:
                    for rid_a in tla.range(rlo, rhi):
                        st_a = run_start[rid_a]
                        en_a = rows
                        if rid_a + 1 < num_runs:
                            en_a = run_start[rid_a + 1]
                        local_blocks = local_blocks + (en_a - st_a + _Q - 1) // _Q
                        if en_a - st_a > max_run_local:
                            max_run_local = en_a - st_a
                warp_max_run = tla.arch.warp_reduce_sync(max_run_local, "max")
                if lane == 0:
                    wflags[tid // 32] = warp_max_run
                incl_b = local_blocks
                for sh_blk in (1, 2, 4, 8, 16):
                    prev_b = tla.arch.shuffle_sync_up(incl_b, sh_blk)
                    incl_b = tla.where(lane >= sh_blk, incl_b + prev_b, incl_b)
                if lane == 31:
                    soff[tid // 32] = incl_b
                tla.arch.sync_threads()
                warp_base_b = tla.Int32(0)
                for wb1 in tla.range_constexpr(0, warps - 1):
                    if tid >= (wb1 + 1) * 32:
                        warp_base_b = warp_base_b + soff[wb1]
                thread_base_b = warp_base_b + incl_b - local_blocks
                acc_blocks = thread_base_b
                if rlo < rhi:
                    for rid_b in tla.range(rlo, rhi):
                        st_b = run_start[rid_b]
                        en_b = rows
                        if rid_b + 1 < num_runs:
                            en_b = run_start[rid_b + 1]
                        run_boff[rid_b] = acc_blocks
                        skeys[rid_b] = (st_b << 13) | (en_b - st_b)
                        acc_blocks = acc_blocks + (en_b - st_b + _Q - 1) // _Q
                if tid == threads - 1:
                    bcount[0] = thread_base_b + local_blocks
                if tid == 0:
                    max_run = wflags[0]
                    for wmr in tla.range_constexpr(1, warps):
                        if wflags[wmr] > max_run:
                            max_run = wflags[wmr]
                    sflag[1] = max_run
                tla.arch.sync_threads()
                num_blocks = bcount[0].to(tla.Int32)
                use_pool = tla.Int32(0)
                if num_blocks * _Q <= emit_cap:
                    use_pool = tla.Int32(1)
                if tid == 0:
                    emit_info[0] = use_pool
                    if use_pool != 0:
                        emit_info[1] = num_blocks * _Q
                # Sort every run's rows by visibility so similar lengths share query pairs and
                # blocks. Short runs use one thread per run with a 4-bucket counting sort; long
                # runs use all threads with a warp-prefixed 4-bucket counting sort.
                if sflag[0] != 0:
                    for rid_s in tla.range(tid, num_runs, threads):
                        st_s = run_start[rid_s]
                        en_s = rows
                        if rid_s + 1 < num_runs:
                            en_s = run_start[rid_s + 1]
                        if en_s - st_s <= 64:
                            min_v = vis[st_s]
                            max_v = min_v
                            for src_m in tla.range(st_s, en_s):
                                vm = vis[src_m]
                                if vm < min_v:
                                    min_v = vm
                                if vm > max_v:
                                    max_v = vm
                            vspan = max_v - min_v + 1
                            t1 = min_v + vspan // 4
                            t2 = min_v + vspan // 2
                            t3 = min_v + (vspan * 3) // 4
                            out_pos = st_s
                            for b_s in tla.range_constexpr(4):
                                for src_s in tla.range(st_s, en_s):
                                    vs = vis[src_s]
                                    belongs = tla.Int32(0)
                                    if b_s == 0:
                                        if vs <= t1:
                                            belongs = tla.Int32(1)
                                    else:
                                        if b_s == 1:
                                            if vs > t1 and vs <= t2:
                                                belongs = tla.Int32(1)
                                        else:
                                            if b_s == 2:
                                                if vs > t2 and vs <= t3:
                                                    belongs = tla.Int32(1)
                                            else:
                                                if vs > t3:
                                                    belongs = tla.Int32(1)
                                    if belongs != 0:
                                        sidx[out_pos] = src_s
                                        out_pos = out_pos + 1
                    warp = tid // 32
                    if sflag[1] > 64:
                        for rid_l in tla.range(0, num_runs):
                            st_l = run_start[rid_l]
                            en_l = rows
                            if rid_l + 1 < num_runs:
                                en_l = run_start[rid_l + 1]
                            run_len_l = en_l - st_l
                            if run_len_l > 64:
                                chunk_l = (run_len_l + threads - 1) // threads
                                lo_l = st_l + tid * chunk_l
                                hi_l = tla.min(lo_l + chunk_l, en_l)
                                lmin = tla.Int32(2147483647)
                                lmax = tla.Int32(-2147483647)
                                if lo_l < hi_l:
                                    for scan_m in tla.range(lo_l, hi_l):
                                        vm_l = vis[scan_m]
                                        if vm_l < lmin:
                                            lmin = vm_l
                                        if vm_l > lmax:
                                            lmax = vm_l
                                wmin = tla.arch.warp_reduce_sync(lmin, "min")
                                wmax = tla.arch.warp_reduce_sync(lmax, "max")
                                if lane == 0:
                                    wflags[warp] = wmin
                                    wflags[warps + warp] = wmax
                                tla.arch.sync_threads()
                                min_l = wflags[0]
                                max_l = wflags[warps]
                                for wml in tla.range_constexpr(1, warps):
                                    if wflags[wml] < min_l:
                                        min_l = wflags[wml]
                                    if wflags[warps + wml] > max_l:
                                        max_l = wflags[warps + wml]
                                span_l = max_l - min_l + 1
                                lt1 = min_l + span_l // 4
                                lt2 = min_l + span_l // 2
                                lt3 = min_l + (span_l * 3) // 4
                                lc0 = tla.Int32(0)
                                lc1 = tla.Int32(0)
                                lc2 = tla.Int32(0)
                                lc3 = tla.Int32(0)
                                if lo_l < hi_l:
                                    for scan_c in tla.range(lo_l, hi_l):
                                        vc_l = vis[scan_c]
                                        if vc_l <= lt1:
                                            lc0 = lc0 + 1
                                        else:
                                            if vc_l <= lt2:
                                                lc1 = lc1 + 1
                                            else:
                                                if vc_l <= lt3:
                                                    lc2 = lc2 + 1
                                                else:
                                                    lc3 = lc3 + 1
                                lp0 = lc0
                                lp1 = lc1
                                lp2 = lc2
                                lp3 = lc3
                                for sh_l in (1, 2, 4, 8, 16):
                                    lq0 = tla.arch.shuffle_sync_up(lp0, sh_l)
                                    lq1 = tla.arch.shuffle_sync_up(lp1, sh_l)
                                    lq2 = tla.arch.shuffle_sync_up(lp2, sh_l)
                                    lq3 = tla.arch.shuffle_sync_up(lp3, sh_l)
                                    lp0 = tla.where(lane >= sh_l, lp0 + lq0, lp0)
                                    lp1 = tla.where(lane >= sh_l, lp1 + lq1, lp1)
                                    lp2 = tla.where(lane >= sh_l, lp2 + lq2, lp2)
                                    lp3 = tla.where(lane >= sh_l, lp3 + lq3, lp3)
                                if lane == 31:
                                    soff[warp] = lp0
                                    soff[warps + warp] = lp1
                                    soff[2 * warps + warp] = lp2
                                    soff[3 * warps + warp] = lp3
                                tla.arch.sync_threads()
                                # Convert per-warp totals into exclusive warp prefixes and
                                # publish the bucket totals; this avoids every thread
                                # re-reducing all warp counts.
                                if tid < 4:
                                    acc_w = tla.Int32(0)
                                    for wlt in tla.range(0, warps):
                                        off_w = tid * warps + wlt
                                        cnt_w = soff[off_w]
                                        soff[off_w] = acc_w
                                        acc_w = acc_w + cnt_w
                                    soff[4 * warps + tid] = acc_w
                                tla.arch.sync_threads()
                                lt0 = soff[4 * warps]
                                ltot1 = soff[4 * warps + 1]
                                ltot2 = soff[4 * warps + 2]
                                lb0 = soff[warp]
                                lb1 = soff[warps + warp]
                                lb2 = soff[2 * warps + warp]
                                lb3 = soff[3 * warps + warp]
                                lo0 = st_l + lb0 + lp0 - lc0
                                lo1 = st_l + lt0 + lb1 + lp1 - lc1
                                lo2 = st_l + lt0 + ltot1 + lb2 + lp2 - lc2
                                lo3 = st_l + lt0 + ltot1 + ltot2 + lb3 + lp3 - lc3
                                if lo_l < hi_l:
                                    for scan_s in tla.range(lo_l, hi_l):
                                        vs_l = vis[scan_s]
                                        if vs_l <= lt1:
                                            sidx[lo0] = scan_s
                                            lo0 = lo0 + 1
                                        else:
                                            if vs_l <= lt2:
                                                sidx[lo1] = scan_s
                                                lo1 = lo1 + 1
                                            else:
                                                if vs_l <= lt3:
                                                    sidx[lo2] = scan_s
                                                    lo2 = lo2 + 1
                                                else:
                                                    sidx[lo3] = scan_s
                                                    lo3 = lo3 + 1
                    tla.arch.sync_threads()
                # Emit each block's packed twelve-row layout straight into row_map/packed_vis and
                # record its context, active pairs and cost. For short runs (one block per run),
                # emit costs per run and write the packed rows as a coalesced flat sweep; longer
                # runs fall back to locating each block with a short binary search over run_boff.
                if sflag[1] <= _Q:
                    for blk_e in tla.range(tid, num_runs, threads):
                        packed_e = skeys[blk_e]
                        start_e = packed_e >> 13
                        take_e = packed_e & 8191
                        sctx_e = tla.Int32(0)
                        spair_tiles_e = tla.Int32(0)
                        if sflag[0] == 0:
                            sctx_e = vis[start_e + take_e - 1]
                            for pair_e in tla.range_constexpr(0, _PAIRS):
                                slot_e = pair_e * 2
                                v0_e = vis[start_e + tla.min(slot_e, take_e - 1)]
                                v1_e = vis[start_e + tla.min(slot_e + 1, take_e - 1)]
                                has1_e = slot_e + 1 < take_e
                                has0_e = slot_e < take_e
                                pair_ctx_e = tla.where(has0_e, tla.where(has1_e, v1_e, v0_e), tla.Int32(0))
                                spair_tiles_e = spair_tiles_e + (pair_ctx_e + _TILE - 1) // _TILE
                        else:
                            for pair_e in tla.range_constexpr(0, _PAIRS):
                                pair_ctx_e = tla.Int32(0)
                                for rr_e in tla.range_constexpr(0, 2):
                                    slot_e = pair_e * 2 + rr_e
                                    if slot_e < take_e:
                                        src_e = sidx[start_e + slot_e]
                                        pkv_e = vis[src_e]
                                        if pkv_e > pair_ctx_e:
                                            pair_ctx_e = pkv_e
                                if pair_ctx_e > sctx_e:
                                    sctx_e = pair_ctx_e
                                spair_tiles_e = spair_tiles_e + (pair_ctx_e + _TILE - 1) // _TILE
                        stiles_e = (sctx_e + _TILE - 1) // _TILE
                        b_ctx[blk_e] = sctx_e
                        b_cost[blk_e] = spair_tiles_e * _PAIR_TILE_COST + fixed_weight * stiles_e
                    if sflag[0] == 0:
                        blk_g = tid // _Q
                        slot_g = tid - blk_g * _Q
                        for pos_f in tla.range(tid, num_runs * _Q, threads):
                            packed_g = skeys[blk_g]
                            st_g = packed_g >> 13
                            take_g = packed_g & 8191
                            is_real = slot_g < take_g
                            rv_g = tla.where(is_real, st_g + slot_g, st_g)
                            pv_g = tla.where(is_real, vis[st_g + tla.min(slot_g, take_g - 1)], tla.Int32(-1))
                            if use_pool != 0:
                                pool[pos_f] = rv_g
                                pool[emit_cap + pos_f] = pv_g
                            else:
                                row_map[pos_f] = rv_g
                                packed_vis[pos_f] = pv_g
                            slot_g = slot_g + threads % _Q
                            blk_g = blk_g + threads // _Q
                            if slot_g >= _Q:
                                slot_g = slot_g - _Q
                                blk_g = blk_g + 1
                    else:
                        for pos_e in tla.range(tid, num_runs * _Q, threads):
                            blk_f = pos_e // _Q
                            slot_f = pos_e - blk_f * _Q
                            packed_f = skeys[blk_f]
                            st_f = packed_f >> 13
                            take_f = packed_f & 8191
                            rv_f = sidx[st_f]
                            pv_f = tla.Int32(-1)
                            if slot_f < take_f:
                                src_f = sidx[st_f + slot_f]
                                rv_f = src_f
                                pv_f = vis[src_f]
                            if use_pool != 0:
                                pool[pos_e] = rv_f
                                pool[emit_cap + pos_e] = pv_f
                            else:
                                row_map[pos_e] = rv_f
                                packed_vis[pos_e] = pv_f
                else:
                    for blk_e in tla.range(tid, num_blocks, threads):
                        start_e = tla.Int32(0)
                        take_e = tla.Int32(0)
                        if num_runs == 1:
                            start_e = blk_e * _Q
                            take_e = rows - start_e
                            if take_e > _Q:
                                take_e = tla.Int32(_Q)
                        else:
                            left_e, right_e = tla.Int32(0), num_runs
                            for _ in tla.range_constexpr(0, block_iters):
                                if left_e < right_e:
                                    mid_e = (left_e + right_e) // 2
                                    if run_boff[mid_e] <= blk_e:
                                        left_e = mid_e + 1
                                    else:
                                        right_e = mid_e
                            rid_e = left_e - 1
                            st_e = run_start[rid_e]
                            en_e = rows
                            if rid_e + 1 < num_runs:
                                en_e = run_start[rid_e + 1]
                            start_e = st_e + (blk_e - run_boff[rid_e]) * _Q
                            take_e = en_e - start_e
                            if take_e > _Q:
                                take_e = tla.Int32(_Q)
                        sbase_e = blk_e * _Q
                        first_e = sidx[start_e]
                        sctx_e = tla.Int32(0)
                        spair_tiles_e = tla.Int32(0)
                        for pair_e in tla.range_constexpr(0, _PAIRS):
                            pair_ctx_e = tla.Int32(0)
                            for rr_e in tla.range_constexpr(0, 2):
                                slot_e = pair_e * 2 + rr_e
                                si_e = sbase_e + slot_e
                                pkv_e = tla.Int32(-1)
                                rv_e = first_e
                                if slot_e < take_e:
                                    src_e = sidx[start_e + slot_e]
                                    pkv_e = vis[src_e]
                                    rv_e = src_e
                                    if pkv_e > pair_ctx_e:
                                        pair_ctx_e = pkv_e
                                if use_pool != 0:
                                    pool[si_e] = rv_e
                                    pool[emit_cap + si_e] = pkv_e
                                else:
                                    row_map[si_e] = rv_e
                                    packed_vis[si_e] = pkv_e
                            if pair_ctx_e > sctx_e:
                                sctx_e = pair_ctx_e
                            spair_tiles_e = spair_tiles_e + (pair_ctx_e + _TILE - 1) // _TILE
                        stiles_e = (sctx_e + _TILE - 1) // _TILE
                        b_ctx[blk_e] = sctx_e
                        b_cost[blk_e] = spair_tiles_e * _PAIR_TILE_COST + fixed_weight * stiles_e
            if tla.where(mode[0] != 0, base_blocks, bcount[0].to(tla.Int32)) > threads:
                tla.arch.sync_threads()
            blocks = tla.where(mode[0] != 0, base_blocks, bcount[0].to(tla.Int32))
            # Two-level parallel inclusive prefix over per-block costs and the last real block.
            chunk_b = ((blocks + threads - 1) // threads) | 1
            lo_b = tla.min(tid * chunk_b, blocks)
            hi_b = tla.min(lo_b + chunk_b, blocks)
            local_sum = tla.Int32(0)
            last_local = tla.Int32(0)
            if lo_b < hi_b:
                for bi in tla.range(lo_b, hi_b):
                    local_sum = local_sum + b_cost[bi]
                    if b_ctx[bi] > 0:
                        last_local = bi + 1
            warp_last = tla.arch.warp_reduce_sync(last_local, "max")
            if lane == 0:
                wflags[tid // 32] = warp_last
            incl_cost = local_sum
            for shift_b in (1, 2, 4, 8, 16):
                prev_cost = tla.arch.shuffle_sync_up(incl_cost, shift_b)
                incl_cost = tla.where(lane >= shift_b, incl_cost + prev_cost, incl_cost)
            if lane == 31:
                soff[tid // 32] = incl_cost
            tla.arch.sync_threads()
            warp_base_c = tla.Int32(0)
            for wb2 in tla.range_constexpr(0, warps - 1):
                if tid >= (wb2 + 1) * 32:
                    warp_base_c = warp_base_c + soff[wb2]
            thread_base_c = warp_base_c + incl_cost - local_sum
            if tid == 0:
                last = wflags[0]
                for wl in tla.range_constexpr(1, warps):
                    if wflags[wl] > last:
                        last = wflags[wl]
                pcount[0] = last
            running = thread_base_c
            if lo_b < hi_b:
                for bi2 in tla.range(lo_b, hi_b):
                    running = running + b_cost[bi2]
                    b_cost[bi2] = running
                    idx[bi2] = running
            tla.arch.sync_threads()
            real_blocks = blocks
            last_blocks = pcount[0].to(tla.Int32)
            if tid <= cores:
                total = idx[real_blocks - 1].to(tla.Int32)
                target = tid * (total // cores) + tla.min(tid, total % cores)
                q, kv = last_blocks * ROWS_PER_REQUEST, tla.Int32(0)
                if target < total:
                    left, right = tla.Int32(0), real_blocks
                    for _ in tla.range_constexpr(0, block_iters):
                        active_b = left < right
                        mid = tla.where(active_b, (left + right) // 2, tla.Int32(0))
                        le_b = idx[mid].to(tla.Int32) <= target
                        left = tla.where(active_b, tla.where(le_b, mid + 1, left), left)
                        right = tla.where(active_b, tla.where(le_b, right, mid), right)
                    prior = tla.Int32(0)
                    if left > 0:
                        prior = idx[left - 1].to(tla.Int32)
                    remainder = target - prior
                    pc0, pc1, pc2, pc3, pc4, pc5 = (
                        tla.Int32(0),
                        tla.Int32(0),
                        tla.Int32(0),
                        tla.Int32(0),
                        tla.Int32(0),
                        tla.Int32(0),
                    )
                    if emit_info[0] != 0:
                        base_pv = emit_cap + left * _Q
                        pc0 = max(pool[base_pv + 0].to(tla.Int32), pool[base_pv + 1].to(tla.Int32))
                        pc1 = max(pool[base_pv + 2].to(tla.Int32), pool[base_pv + 3].to(tla.Int32))
                        pc2 = max(pool[base_pv + 4].to(tla.Int32), pool[base_pv + 5].to(tla.Int32))
                        pc3 = max(pool[base_pv + 6].to(tla.Int32), pool[base_pv + 7].to(tla.Int32))
                        pc4 = max(pool[base_pv + 8].to(tla.Int32), pool[base_pv + 9].to(tla.Int32))
                        pc5 = max(pool[base_pv + 10].to(tla.Int32), pool[base_pv + 11].to(tla.Int32))
                    else:
                        pc0, pc1, pc2, pc3, pc4, pc5 = _ragged_block_pairs(
                            vis, sidx, run_start, run_boff, num_runs, rows, left, block_iters
                        )
                    pt0 = tla.Int32(0)
                    pt1 = tla.Int32(0)
                    pt2 = tla.Int32(0)
                    pt3 = tla.Int32(0)
                    pt4 = tla.Int32(0)
                    pt5 = tla.Int32(0)
                    if pc0 > 0:
                        pt0 = (pc0 + _TILE - 1) // _TILE
                    if pc1 > 0:
                        pt1 = (pc1 + _TILE - 1) // _TILE
                    if pc2 > 0:
                        pt2 = (pc2 + _TILE - 1) // _TILE
                    if pc3 > 0:
                        pt3 = (pc3 + _TILE - 1) // _TILE
                    if pc4 > 0:
                        pt4 = (pc4 + _TILE - 1) // _TILE
                    if pc5 > 0:
                        pt5 = (pc5 + _TILE - 1) // _TILE
                    block_tiles = max(max(max(pt0, pt1), max(pt2, pt3)), max(pt4, pt5))
                    split_lo, split_hi = tla.Int32(0), block_tiles
                    for _ in tla.range_constexpr(0, split_iters):
                        active_s = split_lo < split_hi
                        mid_tile = tla.where(active_s, (split_lo + split_hi) // 2, tla.Int32(0))
                        spt = (
                            tla.min(mid_tile, pt0)
                            + tla.min(mid_tile, pt1)
                            + tla.min(mid_tile, pt2)
                            + tla.min(mid_tile, pt3)
                            + tla.min(mid_tile, pt4)
                            + tla.min(mid_tile, pt5)
                        )
                        split_cost = fixed_weight * mid_tile + _PAIR_TILE_COST * spt
                        ok_s = split_cost <= remainder
                        split_lo = tla.where(active_s, tla.where(ok_s, mid_tile + 1, split_lo), split_lo)
                        split_hi = tla.where(active_s, tla.where(ok_s, split_hi, mid_tile), split_hi)
                    q = left * _Q
                    kv = (split_lo - 1) * _TILE
                bounds[tid, 0] = q
                bounds[tid, 1] = kv
            if tid >= bound_threads:
                worker = tid - bound_threads
                workers = threads - bound_threads
                for rb in tla.range(worker, rows, workers):
                    vb = vis[rb].to(tla.Int32)
                    b_cost[rb] = (vb + 7) // 8
                    if vb <= cover:
                        b_ctx[rb] = vb
                    else:
                        ctail_b = ((vb - 1) & (CANDIDATE_BLOCK_SIZE - 1)) + 1
                        b_ctx[rb] = cover - CANDIDATE_BLOCK_SIZE + ctail_b
        tla.set_flag(vec_scalar)
        tla.wait_flag(vec_scalar)
        tla.set_flag(vec_done)
        tla.wait_flag(vec_done)
        gm_vis_out = tla.make_tensor(visible_out.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
        gm_comp_out = tla.make_tensor(compact_out.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
        gm_bc_out = tla.make_tensor(block_counts_out.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
        ub_vis_out = tla.make_tensor(vis.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
        ub_comp_out = tla.make_tensor(b_ctx.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
        ub_bc_out = tla.make_tensor(b_cost.ptr, tla.make_layout(tla.make_shape(rows), tla.make_stride(1)))
        tla.copy(gm_vis_out, ub_vis_out)
        tla.copy(gm_comp_out, ub_comp_out)
        tla.copy(gm_bc_out, ub_bc_out)
        if emit_info[0] != 0:
            emit_slots = emit_info[1].to(tla.Int32)
            gm_row_map = tla.make_tensor(row_map.ptr, tla.make_layout(tla.make_shape(emit_slots), tla.make_stride(1)))
            gm_packed_vis = tla.make_tensor(
                packed_vis.ptr, tla.make_layout(tla.make_shape(emit_slots), tla.make_stride(1))
            )
            ub_row_map = tla.make_tensor(pool.ptr, tla.make_layout(tla.make_shape(emit_slots), tla.make_stride(1)))
            ub_packed_vis = tla.make_tensor(
                pool.ptr + emit_cap, tla.make_layout(tla.make_shape(emit_slots), tla.make_stride(1))
            )
            tla.copy(gm_row_map, ub_row_map)
            tla.copy(gm_packed_vis, ub_packed_vis)
        tla.pipe_barrier(tla.pipes.ALL)


def build_pack_schedule(
    indices,
    context_lens,
    visible_out,
    compact_out,
    block_counts_out,
    packed_vis,
    row_map,
    bounds,
    rows,
    kvlen,
    cores,
    *,
    validated=False,
    total_rows=None,
    page_kv=None,
):
    device = indices.device
    tensors = (indices, context_lens, packed_vis, row_map, visible_out, compact_out, block_counts_out, bounds)
    if rows < 1 or rows > CHUNK_ROWS:
        raise ValueError(f"pack plan needs 1..{CHUNK_ROWS} rows, got {rows}")
    if total_rows is None:
        total_rows = rows
    if total_rows < rows:
        raise ValueError("total_rows must be at least rows")
    if not validated and (
        any(t.dtype != torch.int32 for t in tensors)
        or any(t.device != device or not t.is_contiguous() for t in tensors)
        or indices.numel() < total_rows
        or context_lens.numel() < total_rows
        or packed_vis.numel() < _Q * rows
        or row_map.numel() < _Q * rows
        or visible_out.numel() < rows
        or compact_out.numel() < rows
        or block_counts_out.numel() < rows
        or tuple(bounds.shape) != (cores + 1, 2)
    ):
        raise ValueError("pack schedule inputs must be contiguous int32 on one device")
    rows_cap = pack_rows_cap(rows)
    weight = fixed_tile_weight(page_kv)
    key = (device, kvlen, cores, rows_cap, weight)
    with metadata_device(device):
        with _PACK_SCHEDULES_LOCK:
            launch = _PACK_SCHEDULES.get(key)
        if launch is None:
            fake = (
                torch.zeros((rows_cap,), dtype=torch.int32),
                torch.zeros((rows_cap,), dtype=torch.int32),
                torch.zeros((_Q * rows_cap,), dtype=torch.int32),
                torch.zeros((_Q * rows_cap,), dtype=torch.int32),
                torch.zeros((rows_cap,), dtype=torch.int32),
                torch.zeros((rows_cap,), dtype=torch.int32),
                torch.zeros((rows_cap,), dtype=torch.int32),
                torch.zeros((cores + 1, 2), dtype=torch.int32),
            )
            artifact = tla.compile(
                _pack_plan_schedule,
                *map(_bind_row, fake),
                tla.Int32(rows_cap),
                tla.Int32(rows_cap),
                tla.Int32(weight),
                kvlen,
                cores,
                rows_cap,
                _metadata_threads(rows_cap),
                _metadata_threads(rows_cap) // 32,
                options="--npu-arch 3510",
            )
            launch = bind_metadata_kernel(artifact, len(tensors) + 3)
            with _PACK_SCHEDULES_LOCK:
                if len(_PACK_SCHEDULES) >= _PACK_CACHE:
                    _PACK_SCHEDULES.pop(next(iter(_PACK_SCHEDULES)))
                _PACK_SCHEDULES[key] = launch
        launch(*tensors, rows, total_rows, weight, block_num=1, stream=metadata_stream(device))
