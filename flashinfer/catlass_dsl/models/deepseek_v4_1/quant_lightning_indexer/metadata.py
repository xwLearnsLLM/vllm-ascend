"""Device-side metadata build for QLI with a locked warm-launch cache.

All mutable state lives here: ``_FAST_META`` is an ``OrderedDict`` LRU bounded
by ``_FAST_META_LIMIT`` and guarded by ``_FAST_META_LOCK``.  The metadata build
is serialized, so concurrent callers cannot observe a half-built entry; callers
must still not share one metadata object across concurrent streams (the cached
buffers are reused by later builds for the same input objects).
"""

from __future__ import annotations

from collections import OrderedDict
from ctypes import addressof, c_int32, c_int64, c_uint64, c_uint8
import logging
from threading import Lock

from . import layout
from .validation import attach_metadata, validate_metadata_args

_LOGGER = logging.getLogger(__name__)

_FAST_META = OrderedDict()
_FAST_META_LIMIT = 8
_FAST_META_LOCK = Lock()
_PREBAKE_WARNED = False
_TORCH = None
_STREAM_INDEX_FN = None
_DRAIN_CALL = None
_NPU_CURRENT_DEVICE = None

_CHUNK_ROWS = None
_BUILD_PACK_SCHEDULE = None
_CHUNK_LOCK = Lock()
_CUBE_CORES = {}
_CUBE_CORES_LOCK = Lock()


def _torch():
    global _TORCH
    torch = _TORCH
    if torch is None:
        import torch

        _TORCH = torch
    return torch


def cube_core_count(torch, device):
    """Return and cache the Cube core count of ``device``."""
    key = (device.index, device.type)
    with _CUBE_CORES_LOCK:
        cores = _CUBE_CORES.get(key)
        if cores is None:
            cores = int(torch.npu.get_device_properties(device).cube_core_num)
            _CUBE_CORES[key] = cores
        return cores


def _stream_index_fn():
    global _STREAM_INDEX_FN
    fn = _STREAM_INDEX_FN
    if fn is None:
        from . import kernels

        raw = kernels._npu_stream
        if raw is not None:
            fn = raw
        else:

            def _fallback(index):
                return kernels.torch.npu.current_stream(kernels.torch.device("npu", index)).npu_stream

            fn = _fallback
        _STREAM_INDEX_FN = fn
    return fn


def _metadata_stream(device):
    return _stream_index_fn()(device.index)


def _resolve_drain():
    global _DRAIN_CALL
    from .kernels import resolve_drain_stream

    fn = resolve_drain_stream()
    _DRAIN_CALL = fn
    return fn


def _drain_stream():
    fn = _DRAIN_CALL
    if fn is None:
        fn = _resolve_drain()
    if fn:
        fn()


def _chunk_api():
    global _CHUNK_ROWS, _BUILD_PACK_SCHEDULE
    if _CHUNK_ROWS is None:
        with _CHUNK_LOCK:
            if _CHUNK_ROWS is None:
                from ._pack import CHUNK_ROWS, build_pack_schedule

                _BUILD_PACK_SCHEDULE = build_pack_schedule
                _CHUNK_ROWS = CHUNK_ROWS
    return _CHUNK_ROWS, _BUILD_PACK_SCHEDULE


def _metadata_tensor_snapshot(t):
    """Capture the host-visible properties used by the prebaked launch payload."""
    torch = _torch()
    if not isinstance(t, torch.Tensor):
        return None
    return (t.data_ptr(), t.shape, t.stride(), t.dtype, t.device, t.is_contiguous())


def _metadata_snapshot_matches(t, snapshot):
    if snapshot is None:
        return False
    return (
        t.data_ptr() == snapshot[0]
        and t.shape == snapshot[1]
        and t.stride() == snapshot[2]
        and t.dtype == snapshot[3]
        and t.device == snapshot[4]
        and t.is_contiguous() == snapshot[5]
    )


def _prebake_pack_schedule(
    device,
    indices,
    context_lens,
    visible,
    compact_lens,
    block_counts,
    packed_vis,
    row_map,
    bounds,
    rows,
    kvlen,
    cores,
    total_rows=None,
    page_kv=None,
):
    """Prebuild the pointer+scalar launch payload for the pack/schedule kernel.

    Returns the 5-tuple
    ``(launch_native, function_handle, payload_addr, payload_size, keepalive)``
    or ``None`` when the optional warm-launch ABI is unavailable or the cached
    kernel has no scalar payload.  Only the narrow ``ctypes`` conversion
    failures are downgraded; any internal invariant error is still raised.
    """
    global _PREBAKE_WARNED
    try:
        from ._pack import _PACK_SCHEDULES, _PACK_SCHEDULES_LOCK, fixed_tile_weight, pack_rows_cap
    except ImportError:
        return None
    if total_rows is None:
        total_rows = rows
    rows_cap = pack_rows_cap(rows)
    weight = fixed_tile_weight(page_kv)
    with _PACK_SCHEDULES_LOCK:
        bound = _PACK_SCHEDULES.get((device, kvlen, cores, rows_cap, weight))
    pre = getattr(bound, "_qli_prebake", None)
    if pre is None:
        return None
    launch_native, function_handle, payload_size, plans = pre
    args = (
        indices,
        context_lens,
        packed_vis,
        row_map,
        visible,
        compact_lens,
        block_counts,
        bounds,
        rows,
        total_rows,
        int(weight),
    )
    if len(plans) != len(args):
        raise RuntimeError("warm launch plan length does not match pack schedule arguments")
    try:
        payload = (c_uint8 * payload_size)()
        for (start, is_pointer, width), arg in zip(plans, args):
            if is_pointer:
                c_uint64.from_buffer(payload, start).value = arg.data_ptr()
            elif width == 4:
                c_int32.from_buffer(payload, start).value = int(arg)
            elif width == 8:
                c_int64.from_buffer(payload, start).value = int(arg)
            else:
                raise ValueError(f"unsupported warm launch scalar width {width}")
        payload_addr = addressof(payload)
    except (TypeError, ValueError, OverflowError) as error:
        if not _PREBAKE_WARNED:
            _PREBAKE_WARNED = True
            _LOGGER.debug("QLI warm metadata launch unavailable: %s", error)
        return None
    keepalive = (
        payload,
        indices,
        context_lens,
        visible,
        compact_lens,
        block_counts,
        packed_vis,
        row_map,
        bounds,
    )
    return (launch_native, function_handle, payload_addr, payload_size, keepalive)


def _build_metadata(context_lens, block_table, indices, page_kv, qk_dtype, kvlen):
    """Build the metadata tensor and cache its warm launch path."""
    global _NPU_CURRENT_DEVICE
    torch = _torch()
    CHUNK_ROWS, build_pack_schedule = _chunk_api()
    key = (id(context_lens), id(block_table), id(indices), page_kv, qk_dtype, kvlen)
    with _FAST_META_LOCK:
        entry = _FAST_META.get(key)
        if entry is not None:
            refs, cached, launches, cached_stream, snapshots, device_index = entry
            if (
                refs[0] is context_lens
                and refs[1] is block_table
                and refs[2] is indices
                and _metadata_snapshot_matches(context_lens, snapshots[0])
                and _metadata_snapshot_matches(block_table, snapshots[1])
                and _metadata_snapshot_matches(indices, snapshots[2])
            ):
                current_device = _NPU_CURRENT_DEVICE
                if current_device is None:
                    current_device = torch.npu.current_device
                    _NPU_CURRENT_DEVICE = current_device
                if current_device() == device_index:
                    stream_fn = _STREAM_INDEX_FN
                    if stream_fn is None:
                        stream_fn = _stream_index_fn()
                    stream = stream_fn(device_index)
                    if stream == cached_stream:
                        _FAST_META.move_to_end(key)
                        drain = _DRAIN_CALL
                        if drain is None:
                            drain = _resolve_drain()
                        drain()
                        launch_native, handle, payload_addr, payload_size, _keep = launches[0]
                        status = launch_native(handle, 1, stream, [], payload_addr, payload_size, [], 0)
                        if status:
                            from catlass.base_dsl.runtime.ascend import check_acl_errors

                            check_acl_errors(status, "acl.rt.launch_kernel_with_host_args")
                        for launch_native, handle, payload_addr, payload_size, _keep in launches[1:]:
                            status = launch_native(handle, 1, stream, [], payload_addr, payload_size, [], 0)
                            if status:
                                from catlass.base_dsl.runtime.ascend import check_acl_errors

                                check_acl_errors(status, "acl.rt.launch_kernel_with_host_args")
                        return cached
            _FAST_META.pop(key, None)

        device, rows = validate_metadata_args(context_lens, block_table, indices, page_kv, qk_dtype, kvlen)
        cores = cube_core_count(torch, device)

        pre = None
        if rows <= CHUNK_ROWS:
            buf = torch.empty((27 * rows + 2 * (cores + 1),), dtype=torch.int32, device=device)
            visible = buf[:rows]
            compact_lens = buf[rows : 2 * rows]
            block_counts = buf[2 * rows : 3 * rows]
            packed_vis = buf[3 * rows : 15 * rows]
            row_map = buf[15 * rows : 27 * rows]
            bounds = buf[27 * rows :].view(cores + 1, 2)
            build_pack_schedule(
                indices,
                context_lens,
                visible,
                compact_lens,
                block_counts,
                packed_vis,
                row_map,
                bounds,
                rows,
                kvlen,
                cores,
                validated=True,
                page_kv=page_kv,
            )
            chunks = [(0, rows, packed_vis, row_map, bounds)]
            pre = [
                _prebake_pack_schedule(
                    device,
                    indices,
                    context_lens,
                    visible,
                    compact_lens,
                    block_counts,
                    packed_vis,
                    row_map,
                    bounds,
                    rows,
                    kvlen,
                    cores,
                    page_kv=page_kv,
                )
            ]
        else:
            vc = torch.empty((3 * rows,), dtype=torch.int32, device=device)
            visible = vc[:rows]
            compact_lens = vc[rows : 2 * rows]
            block_counts = vc[2 * rows :]
            chunks = []
            pre = []
            # Split at aligned twelve-row request boundaries so aligned request
            # groups stay chunk-local and keep the aligned fast path.
            step = CHUNK_ROWS - CHUNK_ROWS % layout.ALIGNED_RUN_ROWS
            for start in range(0, rows, step):
                end = min(start + step, rows)
                n = end - start
                prb = torch.empty((24 * n + 2 * (cores + 1),), dtype=torch.int32, device=device)
                packed_vis = prb[: 12 * n]
                row_map = prb[12 * n : 24 * n]
                bounds = prb[24 * n :].view(cores + 1, 2)
                build_pack_schedule(
                    indices[start:],
                    context_lens[start:],
                    visible[start:end],
                    compact_lens[start:end],
                    block_counts[start:end],
                    packed_vis,
                    row_map,
                    bounds,
                    n,
                    kvlen,
                    cores,
                    validated=True,
                    total_rows=rows - start,
                    page_kv=page_kv,
                )
                chunks.append((start, end, packed_vis, row_map, bounds))
                pre.append(
                    _prebake_pack_schedule(
                        device,
                        indices[start:],
                        context_lens[start:],
                        visible[start:end],
                        compact_lens[start:end],
                        block_counts[start:end],
                        packed_vis,
                        row_map,
                        bounds,
                        n,
                        kvlen,
                        cores,
                        total_rows=rows - start,
                        page_kv=page_kv,
                    )
                )

        first_bounds = chunks[0][4]
        metadata = first_bounds.view(torch.uint8).reshape(-1)
        attach_metadata(
            metadata,
            config=(
                rows,
                block_table.shape[1],
                page_kv,
                qk_dtype,
                kvlen,
                layout.CANDIDATE_BLOCK_SIZE,
                layout.CANDIDATE_CAPACITY,
                layout.TOPK,
                layout.TOPK_RANGE,
            ),
            context_lens=context_lens,
            block_table=block_table,
            indices=indices,
            page_kv=page_kv,
            qk_dtype=qk_dtype,
            kvlen=kvlen,
            visible=visible,
            compact_lens=compact_lens,
            block_counts=block_counts,
            chunks=chunks,
            schedule=first_bounds,
            schedules=tuple(c[4] for c in chunks),
        )
        if pre and all(p is not None for p in pre):
            snapshots = tuple(_metadata_tensor_snapshot(t) for t in (context_lens, block_table, indices))
            _FAST_META[key] = (
                (context_lens, block_table, indices),
                metadata,
                pre,
                _metadata_stream(device),
                snapshots,
                device.index,
            )
            _FAST_META.move_to_end(key)
            while len(_FAST_META) > _FAST_META_LIMIT:
                _FAST_META.popitem(last=False)
        return metadata


def build_metadata(context_lens, block_table, indices, page_kv, qk_dtype, kvlen):
    """Build QLI metadata; see the public facade for the contract."""
    return _build_metadata(context_lens, block_table, indices, page_kv, qk_dtype, kvlen)
