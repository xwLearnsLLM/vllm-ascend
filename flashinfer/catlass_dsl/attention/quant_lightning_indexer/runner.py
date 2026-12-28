"""Compile with CATLASS DSL and launch on the calling TorchNPU stream (ACLGraph-safe)."""

from __future__ import annotations

import operator
from threading import Lock

from flashinfer import config
from flashinfer.catlass_dsl._launcher import PreparedLaunch
from flashinfer.operators.attention.quant_lightning_indexer.operator import MAX_DCP_KV_LEN

PAGE = 128
HEADS = 32
DIM = 128
TOPK = 2048

MAX_SPLITN_KEY_BYTES = 198 * 1024 * 1024
FUSED_KV_THRESHOLD = 131072
_STREAM_TILE = 65536
_STREAM_LIMIT = 8192
_STREAM_EXPECTED = 3200
_STREAM_SAMPLE = 4096
_OPTIONS = "--npu-arch 3510"


def _view(torch, tla, tensor, dtype=None):
    storage = tensor if dtype is None else tensor.view(torch.int8)
    view = tla.from_dlpack(storage, layout_tag=tla.arch.RowMajor, element_type=dtype).mark_layout_dynamic()
    view._torch_storage = storage
    return view


def _page_bytes(torch, tensor, page_bytes):
    raw = tensor.view(torch.uint8) if tensor.dtype != torch.uint8 else tensor
    pitch = int(raw.stride(0))
    return raw.as_strided(((raw.shape[0] - 1) * pitch + page_bytes,), (1,)), pitch


def _stream_splits(rows, capacity):
    if capacity <= 65536:
        return 1
    if rows <= 8:
        return 8 if capacity > 262144 else 4
    if capacity > 131072:
        if rows <= 16:
            return 4
        if rows <= 32:
            return 2
    return 1


def _dcp_plan(batches, rows, capacity, period, interleave, vector_cores=64):
    # With the shared four-way scan, extra shard merges outweigh parallelism
    # for larger decode batches. Keep one worker per shard for local part 0.
    if 131072 <= capacity <= MAX_DCP_KV_LEN and rows <= 4 and rows * 4 <= vector_cores:
        return 4, 32768, 8960, 4096
    use_32k = rows == 4 * batches and 256 * PAGE <= capacity <= 264 * PAGE and period == 4 * PAGE and interleave == PAGE
    if use_32k:
        return 1, 32768, 8192, 1024
    return 1, 44032, 10752, 4096


def _select_q_tiling(batches: int, rows: int, *, prefill_q_slots: int) -> tuple[int, int, int]:
    if rows >= batches * 256:
        return 4, prefill_q_slots, 0
    q_est = (rows + batches - 1) // batches
    if q_est <= 3:
        return 3, 1, 0
    if q_est == 4:
        return 4, 1, 0
    if q_est == 5:
        return 3, 2, 2
    if q_est == 6:
        return 3, 2, 0
    if q_est == 7:
        return 4, 2, 3
    return 4, 2, 0


def _fused_ways(batches: int, rows: int, reuse_q: int, capacity: int, cube_cores: int) -> int:
    groups = max(batches, (rows + reuse_q - 1) // reuse_q)
    # Global linear (batch, kv_pair) partitioning (ways == 0) enables device-side auto dispatch:
    # the kernel picks direct output when groups <= workers and KV lengths are balanced, or global
    # linear partitioning when KV lengths are skewed (e.g. mixed long/short) or groups > workers.
    if capacity >= 16384:
        if rows < batches * 256 and groups <= cube_cores * 2:
            return 0
        if rows >= batches * 256:
            waves = (groups + cube_cores - 1) // cube_cores
            # Switch prefill to global linear partitioning only when wave tail loss exceeds ~4% merge overhead.
            if waves * cube_cores * 100 > groups * 104:
                return 0
    return 1


class CatlassDslQuantLightningIndexerRunner:
    """Process-lifetime compiled CATLASS DSL runner supporting non-DCP (splitn/4Q/fused) and DCP modes.

    All shape/batch/DCP geometry parameters (B, T, CAP, physical_pages, period,
    rank_offset, interleave) are passed dynamically at launch time so changing
    batch size, sequence length, or CP rank does not trigger recompilation.
    """

    def __init__(self, _descriptor):
        self._compiled = {}
        self._dummies = {}
        self._cores = {}
        self._deps = None
        self._lock = Lock()

    def _load_deps(self):
        deps = self._deps
        if deps is not None:
            return deps
        if config.jit_disabled():
            raise RuntimeError("CATLASS DSL requires JIT (FLASHINFER_NPU_JIT_DISABLE=1)")
        import torch

        try:
            from catlass import tla
        except ModuleNotFoundError as error:
            if error.name != "catlass":
                raise
            raise RuntimeError("CATLASS DSL requires ascend-catlass. Install the 'catlass-dsl' extra.") from error

        from .kernels.fused_score_topk import fused_segment_capacity, qli_v4_fused_mxfp8
        from .kernels.score_grouped import qli_v4_score_mxfp8_splitn
        from .kernels.topk_stream import qli_dcp_topk, qli_v4_stream

        kernels = {
            "fused": qli_v4_fused_mxfp8,
            "fused_segment_capacity": fused_segment_capacity,
            "splitn_score": qli_v4_score_mxfp8_splitn,
            "stream_topk": qli_v4_stream,
            "dcp_topk": qli_dcp_topk,
        }
        deps = (torch, tla, kernels)
        self._deps = deps
        return deps

    def _device_cores(self, torch, device):
        """Query and cache (cube_cores, vector_cores) from the active NPU device."""
        idx = device.index
        cached = self._cores.get(idx)
        if cached is not None:
            return cached
        props = torch.npu.get_device_properties(device)
        cube_cores = int(props.cube_core_num)
        vector_cores = int(props.vector_core_num)
        if cube_cores <= 0 or vector_cores <= 0:
            raise RuntimeError(f"invalid NPU core counts on {device}: cube={cube_cores}, vector={vector_cores}")
        cached = (cube_cores, vector_cores)
        self._cores[idx] = cached
        return cached

    def _get_dummies(self, torch, device):
        """Return cached 1-element dummy tensors (6 bytes total) for unused slots."""
        dev_idx = device.index
        pair = self._dummies.get(dev_idx)
        if pair is None:
            with self._lock:
                pair = self._dummies.get(dev_idx)
                if pair is None:
                    pair = (
                        torch.empty((1,), device=device, dtype=torch.uint16),
                        torch.empty((1,), device=device, dtype=torch.int32),
                    )
                    self._dummies[dev_idx] = pair
        return pair

    def _get_or_compile(self, torch, key, compile_fn):
        launch = self._compiled.get(key)
        if launch is not None:
            return launch
        if hasattr(torch.npu, "is_current_stream_capturing") and torch.npu.is_current_stream_capturing():
            raise RuntimeError(
                "quant_lightning_indexer requires an eager warmup call with matching "
                "configuration before NPU graph capture"
            )
        with self._lock:
            launch = self._compiled.get(key)
            if launch is None:
                launch = PreparedLaunch(compile_fn())
                self._compiled[key] = launch
        return launch

    def _launch_score(
        self,
        torch,
        tla,
        kernels,
        device,
        q_flat,
        k_bytes,
        w,
        sq,
        sk_bytes,
        qend,
        klen,
        block_table,
        keys,
        global_end,
        qend_v,
        klen_v,
        keys_v,
        glob_v,
        batches,
        rows,
        capacity,
        physical_pages,
        pitches,
        w_fp32,
        is_dcp,
        dcp_period,
        dcp_rank_offset,
        dcp_interleave,
    ):
        cube_cores, _ = self._device_cores(torch, device)
        score_views = (
            _view(torch, tla, q_flat, tla.Float8E4M3FN),
            _view(torch, tla, k_bytes, tla.Float8E4M3FN),
            _view(torch, tla, w),
            _view(torch, tla, sq, tla.Float8E8M0),
            _view(torch, tla, sk_bytes, tla.Float8E8M0),
            qend_v,
            klen_v,
            _view(torch, tla, block_table),
            keys_v,
            glob_v,
        )
        score_tensors = (q_flat, k_bytes, w, sq, sk_bytes, qend, klen, block_table, keys, global_end)
        group_width, q_slots, width1 = _select_q_tiling(batches, rows, prefill_q_slots=3)
        score_key = ("score", device.index, cube_cores, group_width, q_slots, width1, *pitches, w_fp32, is_dcp)
        score_launch = self._get_or_compile(
            torch,
            score_key,
            lambda: tla.compile(
                kernels["splitn_score"],
                *score_views,
                tla.Int32(batches),
                tla.Int32(rows),
                tla.Int32(capacity),
                tla.Int32(physical_pages),
                tla.Int32(dcp_period),
                tla.Int32(dcp_rank_offset),
                tla.Int32(dcp_interleave),
                cube_cores,
                *pitches,
                group_width,
                False,
                w_fp32,
                is_dcp,
                q_slots,
                width1,
                options=_OPTIONS,
            ),
        )
        score_launch(
            (
                *score_views,
                batches,
                rows,
                capacity,
                physical_pages,
                dcp_period,
                dcp_rank_offset,
                dcp_interleave,
            ),
            score_tensors,
            block_num=cube_cores,
        )

    def __call__(
        self,
        query,
        key,
        weights,
        query_scale,
        key_scale,
        cu_seqlens_q,
        seqused_k,
        block_table,
        causal_seqlens_kv_global,
        indices,
        scores,
        *,
        cp_world,
        cp_rank,
        cp_kv_cache_interleave_size,
        topk,
        max_kv_len,
    ):
        torch, tla, kernels = self._load_deps()

        rows = int(query.shape[0])
        batches, table_pages = int(block_table.shape[0]), int(block_table.shape[1])
        physical_pages = int(key.shape[0])
        device = query.device

        q_flat = query.reshape(rows * HEADS, DIM)
        k_bytes, k_pitch = _page_bytes(torch, key, PAGE * DIM)
        sk_bytes, sk_pitch = _page_bytes(torch, key_scale, PAGE * 4)
        sq = query_scale.view(torch.uint8).reshape(rows * HEADS, 4)
        w = weights if weights.is_contiguous() else weights.contiguous()
        qend = cu_seqlens_q[1:]
        w_fp32 = w.dtype == torch.float32

        capacity = table_pages * PAGE
        if max_kv_len is not None:
            capacity = min(capacity, ((operator.index(max_kv_len) + PAGE - 1) // PAGE) * PAGE)

        if causal_seqlens_kv_global is not None:
            capacity = min(capacity, MAX_DCP_KV_LEN)
            self._run_dcp(
                torch,
                tla,
                kernels,
                device,
                q_flat,
                k_bytes,
                w,
                sq,
                sk_bytes,
                qend,
                seqused_k,
                block_table,
                causal_seqlens_kv_global,
                indices,
                scores,
                batches,
                rows,
                capacity,
                physical_pages,
                (k_pitch, sk_pitch),
                w_fp32,
                operator.index(cp_world),
                operator.index(cp_rank),
                operator.index(cp_kv_cache_interleave_size),
            )
            return

        cube_cores, _ = self._device_cores(torch, device)
        use_fused = (
            (2 * rows * capacity > MAX_SPLITN_KEY_BYTES)
            or (capacity >= FUSED_KV_THRESHOLD)
            or (rows >= batches * 256 and capacity >= 16384)
            or (cube_cores <= 28 and capacity >= 81920)
        )
        if use_fused:
            self._run_fused(
                torch,
                tla,
                kernels,
                device,
                q_flat,
                k_bytes,
                w,
                sq,
                sk_bytes,
                qend,
                seqused_k,
                block_table,
                indices,
                batches,
                rows,
                capacity,
                physical_pages,
                (k_pitch, sk_pitch),
                w_fp32,
            )
        else:
            self._run_splitn(
                torch,
                tla,
                kernels,
                device,
                q_flat,
                k_bytes,
                w,
                sq,
                sk_bytes,
                qend,
                seqused_k,
                block_table,
                indices,
                batches,
                rows,
                capacity,
                physical_pages,
                (k_pitch, sk_pitch),
                w_fp32,
            )

    def _run_fused(
        self,
        torch,
        tla,
        kernels,
        device,
        q_flat,
        k_bytes,
        w,
        sq,
        sk_bytes,
        qend,
        klen,
        block_table,
        indices,
        batches,
        rows,
        capacity,
        physical_pages,
        pitches,
        w_fp32,
    ):
        cube_cores, _ = self._device_cores(torch, device)
        group_width, q_slots, width1 = _select_q_tiling(batches, rows, prefill_q_slots=2)
        # OR-TILE: In fused mode, DISJOINT_AIV (Q_SLOTS=2) halves partial merge lanes (LANES_PER_WORKER=1)
        # and eliminates 2-level merge / peer-exchange overhead for q=3,4 on 28C or kv<=256K.
        if (
            rows < batches * 256
            and q_slots == 1
            and ((cube_cores > 28 and capacity <= 262144) or (cube_cores <= 28 and (capacity < 131072 or batches <= 4)))
        ):
            if group_width == 4:
                group_width, q_slots, width1 = 2, 2, 0
            elif group_width == 3:
                group_width, q_slots, width1 = 2, 2, 1
        reuse_q = (group_width + width1) if width1 > 0 else group_width * q_slots
        max_w = max(group_width, width1)
        ways = _fused_ways(batches, rows, reuse_q, capacity, cube_cores)
        seg_cap = kernels["fused_segment_capacity"](q_slots, max_w)
        w1_slots = (8 + reuse_q) * cube_cores if capacity > seg_cap else 8 * cube_cores
        if ways == 0:
            groups_est = max(batches, (rows + reuse_q - 1) // reuse_q)
            base_slots = 2 * (groups_est + cube_cores) * reuse_q
            partial_slots = max(576, w1_slots, base_slots + ((base_slots + 3) // 4) + rows * 2)
        else:
            partial_slots = w1_slots

        with torch.npu.device(device):
            p_keys = torch.empty((partial_slots, TOPK), device=device, dtype=torch.uint16)
            p_ids = torch.empty((partial_slots, TOPK), device=device, dtype=torch.int32)
            idx_2d = indices.view(rows, TOPK)
            views = (
                _view(torch, tla, q_flat, tla.Float8E4M3FN),
                _view(torch, tla, k_bytes, tla.Float8E4M3FN),
                _view(torch, tla, w),
                _view(torch, tla, sq, tla.Float8E8M0),
                _view(torch, tla, sk_bytes, tla.Float8E8M0),
                _view(torch, tla, qend),
                _view(torch, tla, klen),
                _view(torch, tla, block_table),
                _view(torch, tla, idx_2d),
                _view(torch, tla, p_keys),
                _view(torch, tla, p_ids),
            )
            cache_key = ("fused", device.index, cube_cores, group_width, q_slots, width1, *pitches, w_fp32)
            launch = self._get_or_compile(
                torch,
                cache_key,
                lambda: tla.compile(
                    kernels["fused"],
                    *views,
                    tla.Int32(ways),
                    tla.Int32(batches),
                    tla.Int32(rows),
                    tla.Int32(capacity),
                    tla.Int32(physical_pages),
                    cube_cores,
                    *pitches,
                    group_width,
                    False,
                    w_fp32,
                    q_slots,
                    width1,
                    options=_OPTIONS,
                ),
            )
            tensors = (q_flat, k_bytes, w, sq, sk_bytes, qend, klen, block_table, idx_2d, p_keys, p_ids)
            args = (*views, ways, batches, rows, capacity, physical_pages)
            launch(args, tensors, block_num=cube_cores)

    def _run_splitn(
        self,
        torch,
        tla,
        kernels,
        device,
        q_flat,
        k_bytes,
        w,
        sq,
        sk_bytes,
        qend,
        klen,
        block_table,
        indices,
        batches,
        rows,
        capacity,
        physical_pages,
        pitches,
        w_fp32,
    ):
        _, vector_cores = self._device_cores(torch, device)
        s_splits = _stream_splits(rows, capacity)
        tail_rows = (
            rows - vector_cores
            if (
                s_splits == 1
                and vector_cores < rows <= vector_cores + vector_cores // 2
                and 131072 <= capacity <= 262144
            )
            else 0
        )
        has_p0 = s_splits > 1 and rows * s_splits <= vector_cores

        with torch.npu.device(device):
            if capacity > TOPK:
                keys = torch.empty((rows, capacity), device=device, dtype=torch.uint16)
            else:
                keys, _ = self._get_dummies(torch, device)
            idx_2d = indices.view(rows, TOPK)
            qend_v = _view(torch, tla, qend)
            klen_v = _view(torch, tla, klen)
            keys_v = _view(torch, tla, keys)
            idx_v = _view(torch, tla, idx_2d)

            if capacity > TOPK:
                self._launch_score(
                    torch,
                    tla,
                    kernels,
                    device,
                    q_flat,
                    k_bytes,
                    w,
                    sq,
                    sk_bytes,
                    qend,
                    klen,
                    block_table,
                    keys,
                    klen,
                    qend_v,
                    klen_v,
                    keys_v,
                    klen_v,
                    batches,
                    rows,
                    capacity,
                    physical_pages,
                    pitches,
                    w_fp32,
                    False,
                    0,
                    0,
                    1,
                )

            topk_b = batches
            has_p0_i32 = int(has_p0)
            use_tail_i32 = int(tail_rows > 0)
            if s_splits > 1 or tail_rows > 0:
                p_rows = rows * s_splits if s_splits > 1 else tail_rows * 2
                p_keys = torch.empty((p_rows, TOPK), device=device, dtype=torch.uint16)
                p_ids = torch.empty((p_rows, TOPK), device=device, dtype=torch.int32)
                p_cnt = torch.empty((p_rows, 32), device=device, dtype=torch.int32)
            else:
                dummy_u16, dummy_i32 = self._get_dummies(torch, device)
                p_keys = dummy_u16
                p_ids = p_cnt = dummy_i32
            stream_views = (
                keys_v,
                qend_v,
                klen_v,
                idx_v,
                _view(torch, tla, p_keys),
                _view(torch, tla, p_ids),
                _view(torch, tla, p_cnt),
            )
            topk_key = ("stream", device.index)
            topk_launch = self._get_or_compile(
                torch,
                topk_key,
                lambda: tla.compile(
                    kernels["stream_topk"],
                    *stream_views,
                    tla.Int32(batches),
                    tla.Int32(rows),
                    tla.Int32(capacity),
                    tla.Int32(s_splits),
                    tla.Int32(has_p0_i32),
                    tla.Int32(use_tail_i32),
                    _STREAM_TILE,
                    _STREAM_LIMIT,
                    _STREAM_EXPECTED,
                    _STREAM_SAMPLE,
                    options=_OPTIONS,
                ),
            )
            topk_tensors = (keys, qend, klen, idx_2d, p_keys, p_ids, p_cnt)
            blocks = min(rows * s_splits, vector_cores) if s_splits > 1 else min(rows, vector_cores)
            topk_launch(
                (*stream_views, topk_b, rows, capacity, s_splits, has_p0_i32, use_tail_i32),
                topk_tensors,
                block_num=blocks,
            )

    def _run_dcp(
        self,
        torch,
        tla,
        kernels,
        device,
        q_flat,
        k_bytes,
        w,
        sq,
        sk_bytes,
        qend,
        klen,
        block_table,
        causal_global,
        indices,
        scores,
        batches,
        rows,
        capacity,
        physical_pages,
        pitches,
        w_fp32,
        cp_world,
        cp_rank,
        interleave,
    ):
        _, vector_cores = self._device_cores(torch, device)
        period = cp_world * interleave
        rank_offset = cp_rank * interleave
        splits, tile_cfg, limit_cfg, sample_cfg = _dcp_plan(batches, rows, capacity, period, interleave, vector_cores)

        with torch.npu.device(device):
            keys = torch.empty((rows, capacity), device=device, dtype=torch.uint16)
            idx_2d = indices.view(rows, TOPK)
            scores_u16 = scores.view(torch.uint16).view(rows, TOPK)
            if splits > 1:
                shape = (rows * splits, TOPK)
                p_keys = torch.empty(shape, device=device, dtype=torch.uint16)
                p_ids = torch.empty(shape, device=device, dtype=torch.int32)
                p_cnt = torch.empty((rows * splits, 32), device=device, dtype=torch.int32)
            else:
                dummy_u16, dummy_i32 = self._get_dummies(torch, device)
                p_keys, p_ids, p_cnt = dummy_u16, dummy_i32, dummy_i32

            qend_v = _view(torch, tla, qend)
            klen_v = _view(torch, tla, klen)
            glob_v = _view(torch, tla, causal_global)
            keys_v = _view(torch, tla, keys)

            self._launch_score(
                torch,
                tla,
                kernels,
                device,
                q_flat,
                k_bytes,
                w,
                sq,
                sk_bytes,
                qend,
                klen,
                block_table,
                keys,
                causal_global,
                qend_v,
                klen_v,
                keys_v,
                glob_v,
                batches,
                rows,
                capacity,
                physical_pages,
                pitches,
                w_fp32,
                True,
                period,
                rank_offset,
                interleave,
            )

            topk_views = (
                keys_v,
                qend_v,
                klen_v,
                glob_v,
                _view(torch, tla, idx_2d),
                _view(torch, tla, scores_u16),
                _view(torch, tla, p_keys),
                _view(torch, tla, p_ids),
                _view(torch, tla, p_cnt),
            )
            dcp_key = ("dcp_topk", device.index, splits, tile_cfg, limit_cfg, sample_cfg)
            topk_launch = self._get_or_compile(
                torch,
                dcp_key,
                lambda: tla.compile(
                    kernels["dcp_topk"],
                    *topk_views,
                    tla.Int32(batches),
                    tla.Int32(rows),
                    tla.Int32(capacity),
                    tla.Int32(period),
                    tla.Int32(rank_offset),
                    tla.Int32(interleave),
                    splits,
                    tile_cfg,
                    limit_cfg,
                    sample_cfg,
                    options=_OPTIONS,
                ),
            )
            topk_tensors = (keys, qend, klen, causal_global, idx_2d, scores_u16, p_keys, p_ids, p_cnt)
            topk_launch(
                (*topk_views, batches, rows, capacity, period, rank_offset, interleave),
                topk_tensors,
                block_num=min(rows * splits, vector_cores),
            )
