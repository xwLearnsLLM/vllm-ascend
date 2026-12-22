import torch

from .kernels import SPARSE_MODE_RAW_CSA_VARLEN, _native_sparse_launch


def _varlen_schedule(q, boundaries, lengths):
    rows = q.shape[0]
    cores = min(rows, torch.npu.get_device_properties(q.device).cube_core_num)
    q_end, ori_end, cmp_end = boundaries
    query = torch.arange(rows, dtype=torch.int32, device=q.device)
    sequence = torch.searchsorted(q_end[1:], query, right=True)
    following = sequence + 1
    q_remaining = q_end.index_select(0, following) - query - 1
    ori_base = ori_end.index_select(0, sequence)
    ori_stop = torch.maximum(ori_end.index_select(0, following) - q_remaining, ori_base)
    ori_count = (ori_stop - ori_base).clamp_max(128)
    cmp_base = cmp_end.index_select(0, sequence)
    cmp_visible = (cmp_end.index_select(0, following) - cmp_base - q_remaining).clamp_min(0)
    cmp_count = torch.minimum(lengths.view(-1), cmp_visible)
    geometry = torch.stack((ori_stop - ori_count, cmp_base, ori_count, cmp_count), dim=1)

    full = (ori_count == 128) & (cmp_count == 2048)
    full_rank = full.cumsum(0, dtype=torch.int32)
    partial_rows = rows - full_rank[-1]
    rank = torch.where(full, partial_rows + full_rank - 1, query - full_rank)
    order = torch.empty_like(query).scatter_(0, rank.to(torch.int64), query)
    # Resolve task ranges independently for each sequence, so a wave of
    # cores reuses the same KV segment even when sequence lengths vary.
    full_ends = torch.cat((query[:1], full_rank)).index_select(0, q_end)
    partial_ends = q_end - full_ends
    core_ids = torch.arange(cores + 1, dtype=torch.int64, device=q.device).view(1, -1)
    full_counts = (full_ends[1:] - full_ends[:-1]).view(-1, 1)
    full_bounds = partial_rows + full_ends[:-1].view(-1, 1) + core_ids * full_counts // cores

    # Preserve query order inside each class. Empty queries still consume a
    # pipeline tick. Full rows contribute zero to the partial-task prefix.
    tiles = ((ori_count + cmp_count + 127) // 128).clamp_min(1)
    prefix = (tiles * ~full).index_select(0, order).cumsum(0, dtype=torch.int64)
    prefix_with_zero = torch.cat((query[:1].to(torch.int64), prefix))
    partial_tile_ends = prefix_with_zero.index_select(0, partial_ends)
    partial_tiles = (partial_tile_ends[1:] - partial_tile_ends[:-1]).view(-1, 1)
    targets = partial_tile_ends[:-1].view(-1, 1) + (core_ids[:, 1:-1] * partial_tiles + cores - 1) // cores
    cuts = torch.searchsorted(prefix, targets, right=False, out_int32=True) + 1
    low, high = partial_ends[:-1].view(-1, 1), partial_ends[1:].view(-1, 1)
    cuts = torch.minimum(torch.maximum(cuts, low), high)
    partial_bounds = torch.cat((low, cuts, high), dim=1)
    ticks = prefix_with_zero.index_select(0, partial_bounds.reshape(-1)).view_as(partial_bounds)
    ticks = (ticks[:, 1:] - ticks[:, :-1]).to(torch.int32)
    partial_ticks = torch.cat((ticks, low * 0), dim=1)
    # Each core reads (partial start, partial ticks, full start) per sequence.
    # The next core's start, including the terminal row, supplies each end.
    wave_geometry = torch.stack((partial_bounds, partial_ticks, full_bounds.to(torch.int32)), dim=2)
    core_geometry = wave_geometry.transpose(0, 1).contiguous().view(cores + 1, -1)
    tile_cap = (rows * 17 + cores - 1) // cores + 16
    return geometry, order, (core_geometry, tile_cap)


def run_rope_csa(q, ori, cmp, ropes, indices, boundaries, lengths, sinks, scale, output, lse):
    geometry, order, schedule = _varlen_schedule(q, boundaries, lengths)
    _native_sparse_launch(
        q,
        ori,
        ropes[0],
        ropes[1],
        indices,
        geometry,
        None,
        order,
        None,
        None,
        sinks,
        scale,
        lse is not None,
        "TND",
        "TND",
        SPARSE_MODE_RAW_CSA_VARLEN,
        core_schedule=schedule,
        cmp_key=cmp,
        cmp_rope=ropes[2],
        output=output,
        lse_output=lse,
    )
