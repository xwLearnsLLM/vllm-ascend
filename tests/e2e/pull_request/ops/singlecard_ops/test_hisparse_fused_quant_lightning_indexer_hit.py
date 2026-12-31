# SPDX-License-Identifier: Apache-2.0
"""Check QLIH and asynchronous FE against native TopK and a CPU cache model on A3 and A5."""

from __future__ import annotations

import json
from itertools import accumulate
from types import SimpleNamespace

import pytest
import torch

from .test_hisparse_fused_scatter_copy_quant_sparse_flash_attention import (
    Case,
    check_attention,
    packed_tokens,
)

TOPK = 2048
BLOCK = 128
HEAD_DIM = 128
MISS_CAPACITY = 32768


@pytest.fixture(scope="module")
def npu():
    torch_npu = pytest.importorskip("torch_npu")
    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op

    bootstrap_custom_op_env()
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")

    device = torch.device("npu", torch.npu.current_device())
    device_type = get_ascend_device_type()
    if device_type not in (AscendDeviceType.A3, AscendDeviceType.A5):
        pytest.skip(f"HiSparse QLIH is unavailable on {device_type.name}")
    enable_custom_op()
    from vllm_ascend import vllm_ascend_C  # noqa: F401

    return device, device_type is AscendDeviceType.A5, torch_npu


def quantize_int8(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize each vector over the head dimension with a representable FP16 scale."""
    quantized = torch.empty_like(tensor, dtype=torch.int8)
    scales = torch.empty(tensor.shape[:-1], dtype=torch.float16, device=tensor.device)
    # Chunk the physical key pool to bound temporary FP32 memory for the 2M sweep.
    for begin in range(0, tensor.shape[0], 1024):
        block = tensor[begin : begin + 1024].float()
        scale = (block.abs().amax(dim=-1) / 127.0).clamp_min(2.0**-24).half()
        quantized[begin : begin + 1024] = (block / scale.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
        scales[begin : begin + 1024] = scale
    return quantized, scales


def _quantized_tensor(case, name):
    tensor = case[name]
    entry = case.get("_quantized_" + name)
    if entry is None or entry[0] is not tensor or entry[1] != tensor._version:
        entry = (tensor, tensor._version, *quantize(case, tensor))
        case["_quantized_" + name] = entry
    return entry[2], entry[3]


def _quantized_inputs(case):
    query, query_scale = _quantized_tensor(case, "query")
    key, key_scale = _quantized_tensor(case, "key")
    return query, query_scale, key, key_scale, case["weights"]


def build_device_case(npu, heads, routes, length):
    """Build one shared key pool and per-request causal query rows."""
    device, fp8, torch_npu = npu
    batch = len(routes)
    query_ends = list(accumulate(routes))
    total_queries = query_ends[-1]
    actual_key = [length] * batch
    blocks = length // BLOCK
    torch.manual_seed(7)
    query = torch.randn(total_queries, heads, HEAD_DIM, dtype=torch.bfloat16, device=device)
    weights = torch.randn(total_queries, heads, dtype=torch.bfloat16, device=device)
    key = torch.randn(blocks, BLOCK, 1, HEAD_DIM, dtype=torch.bfloat16, device=device)
    block_table = torch.arange(blocks, dtype=torch.int32, device=device).repeat(batch, 1)
    # native_topk takes one block-table row per query.
    query_to_request = [request for request, q in enumerate(routes) for _ in range(q)]
    route_table = block_table[torch.tensor(query_to_request, dtype=torch.int64, device=device)].contiguous()
    return {
        "fp8": fp8,
        "torch_npu": torch_npu,
        "q_values": routes,
        "query_ends": query_ends,
        "actual_key": actual_key,
        "query": query,
        "weights": weights,
        "key": key,
        "block_table": block_table,
        "route_table": route_table,
        "metadata": tuple(
            torch.tensor(values, dtype=torch.int32, device=device)
            for values in (
                query_ends,
                actual_key,
            )
        ),
    }


def make_outputs(case: dict[str, object]) -> tuple[torch.Tensor, ...]:
    query = case["query"]
    assert isinstance(query, torch.Tensor)
    total_queries = query.size(0)
    batch = len(case["q_values"])
    device = query.device
    return (
        torch.full((total_queries, 1, TOPK), -313, dtype=torch.int32, device=device),
        torch.full((total_queries, 1, TOPK), -313, dtype=torch.int32, device=device),
        torch.full((total_queries,), -313, dtype=torch.int32, device=device),
        torch.full((batch, MISS_CAPACITY), -313, dtype=torch.int32, device=device),
        torch.full((batch, MISS_CAPACITY), -313, dtype=torch.int32, device=device),
        torch.full((batch,), -313, dtype=torch.int32, device=device),
    )


def visible_lengths(case: dict[str, object]) -> list[int]:
    result: list[int] = []
    for request, q in enumerate(case["q_values"]):
        for route in range(q):
            result.append(case["actual_key"][request] - (q - 1 - route))
    return result


def _assert_topk_members(case, reference, actual, request, route):
    """Permit only cutoff changes explained by C8 rounding or the long-source tag."""
    expected = reference[route, : actual.numel()]
    expected_ids, actual_ids = set(expected.tolist()), set(actual.tolist())
    if expected_ids == actual_ids:
        return
    added, removed = actual_ids - expected_ids, expected_ids - actual_ids
    if len(expected_ids) == len(actual_ids) and added and removed:
        scores, margin = _c8_source_scores(case, request, route, sorted(added | removed))
        # The built-in QLI folds and scales differently. Check each changed
        # member against the omitted members using a local per-source error,
        # rather than allowing a fixed number of arbitrary wrong IDs.
        best_omitted = max(scores[source] - margin[source] for source in removed)
        worst_added = min(scores[source] + margin[source] for source in added)
        if worst_added >= best_omitted:
            return
    raise AssertionError(
        "C8 TopK membership mismatch: " + _topk_mismatch_details(case, reference, actual, request, route)
    )


def _topk_mismatch_details(case, reference, actual, request, route):
    """Collect evidence when the TopK member validation fails.

    Scores below are independent CPU estimates, not the kernel's score
    scratch.  They help distinguish a close cutoff from source decode errors.
    """
    expected = reference[route, : actual.numel()]
    expected_ids, actual_ids = set(expected.tolist()), set(actual.tolist())
    extra, missing = sorted(actual_ids - expected_ids), sorted(expected_ids - actual_ids)
    cutoff = int(expected[-1])
    query, query_scale, key, key_scale, weights = _quantized_inputs(case)
    details = dict(
        request=request,
        route=route,
        Q=case["q_values"][request],
        searched_length=visible_lengths(case)[route],
        query_dtype=str(query.dtype),
        key_dtype=str(key.dtype),
        weights_dtype=str(weights.dtype),
        query_scale_dtype=str(query_scale.dtype),
        key_scale_dtype=str(key_scale.dtype),
        extra_count=len(extra),
        missing_count=len(missing),
        extra=extra[:8],
        missing=missing[:8],
        official_cutoff_source=cutoff,
    )
    try:
        ids = sorted(source for source in set(extra[:8] + missing[:8] + [cutoff]) if source >= 0)
        scores, margins = _c8_source_scores(case, request, route, ids)
        details["cpu_estimated_scores"] = [
            dict(source=source, source_high=source >> 17, score=scores[source], margin=margins[source])
            for source in ids
        ]
    except Exception as error:
        details["score_diagnostic_error"] = str(error)
    return json.dumps(details, ensure_ascii=False)


def _official_int8(torch_npu, query, key, weights, query_scale, key_scale, query_ends, key_lengths, table, sparse_mode):
    result = torch_npu.npu_quant_lightning_indexer(
        query,
        key,
        weights,
        query_dequant_scale=query_scale,
        key_dequant_scale=key_scale,
        query_quant_mode=0,
        key_quant_mode=0,
        actual_seq_lengths_query=query_ends,
        actual_seq_lengths_key=key_lengths,
        block_table=table,
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=TOPK,
        sparse_mode=sparse_mode,
        pre_tokens=torch.iinfo(torch.int64).max,
        next_tokens=torch.iinfo(torch.int64).max,
    )
    return result[0] if isinstance(result, (tuple, list)) else result


def native_topk_int8(case) -> torch.Tensor:
    """Run official quantized LI once per route with the same searched range."""
    query, query_scale, key, key_scale, weights = _quantized_inputs(case)
    weights = weights.half()
    rows = []
    for route, visible in enumerate(visible_lengths(case)):
        output = _official_int8(
            case["torch_npu"],
            query[route : route + 1],
            key,
            weights[route : route + 1],
            query_scale[route : route + 1],
            key_scale,
            torch.tensor([1], dtype=torch.int32, device=query.device),
            torch.tensor([visible], dtype=torch.int32, device=query.device),
            case["route_table"][route : route + 1],
            0,
        )
        rows.append(output.reshape(-1)[:TOPK])
    return torch.stack(rows)


def _int8_source_scores(case, request, route, ids):
    """Reconstruct C8 scores and the local error from documented FP16 rounding."""
    query, query_scale, key, key_scale, weights = _quantized_inputs(case)
    source = torch.tensor(ids, dtype=torch.int64, device="cpu")
    blocks = case["block_table"][request].cpu()[source // BLOCK].to(torch.int64)
    offsets = source % BLOCK
    keys = torch.empty((len(ids), HEAD_DIM), dtype=torch.int8, device="cpu")
    ks = torch.empty(len(ids), dtype=torch.float16, device="cpu")
    # Copy only the touched physical blocks and gather on CPU. The score
    # oracle does not depend on NPU advanced indexing for INT8 tensors.
    for block in blocks.unique().tolist():
        positions = (blocks == block).nonzero(as_tuple=True)[0]
        keys[positions] = key[block, :, 0].cpu()[offsets[positions]]
        ks[positions] = key_scale[block, :, 0].cpu()[offsets[positions]]
    keys, ks = keys.double(), ks.double()
    dot = (keys @ query[route].cpu().double().T).clamp_min(0)
    folded = query_scale[route].cpu().double() * weights[route].cpu().double()
    exact_products = (dot / 1024) * folded * ks[:, None]
    rounded_products = (dot / 1024).half().double() * folded.half().double() * ks[:, None]
    rounded_score = rounded_products.sum(dim=1)
    error = (rounded_products - exact_products).abs().sum(dim=1)
    error += exact_products.abs().sum(dim=1) * (torch.finfo(torch.float16).eps + 2**-18)
    return dict(zip(ids, rounded_score.tolist(), strict=True)), dict(zip(ids, error.tolist(), strict=True))


def quantize_fp8(tensor: torch.Tensor, torch_npu) -> tuple[torch.Tensor, torch.Tensor]:
    """Use the same device quantizer as the A5 operator's callers."""
    quantized = torch.empty_like(tensor, dtype=torch.float8_e4m3fn)
    scales = torch.empty(tensor.shape[:-1], dtype=torch.float32, device=tensor.device)
    # Bound the temporary allocation for the 2M-token physical key pool.
    for begin in range(0, tensor.shape[0], 1024):
        block = tensor[begin : begin + 1024]
        values, scale = torch_npu.npu_dynamic_quant(block, dst_type=torch.float8_e4m3fn)
        quantized[begin : begin + len(block)].copy_(values.reshape_as(block))
        scales[begin : begin + len(block)].copy_(scale.reshape(block.shape[:-1]).float())
    return quantized, scales


def _official_fp8(torch_npu, query, key, weights, query_scale, key_scale, query_ends, key_lengths, table, sparse_mode):
    result = torch_npu.npu_quant_lightning_indexer(
        query=query,
        key=key,
        weights=weights,
        query_dequant_scale=query_scale,
        key_dequant_scale=key_scale,
        query_quant_mode=0,
        key_quant_mode=0,
        actual_seq_lengths_query=query_ends,
        actual_seq_lengths_key=key_lengths,
        block_table=table,
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=TOPK,
        sparse_mode=sparse_mode,
        pre_tokens=torch.iinfo(torch.int64).max,
        next_tokens=torch.iinfo(torch.int64).max,
    )
    if isinstance(result, torch.Tensor):
        return result
    return next(
        value
        for value in result
        if isinstance(value, torch.Tensor) and value.dtype == torch.int32 and value.numel() == query.size(0) * TOPK
    )


def native_topk_fp8(case, *, sparse_mode=3) -> torch.Tensor:
    """Run official quantized LI once per route with the same searched range."""
    query, query_scale, key, key_scale, weights = _quantized_inputs(case)
    rows = []
    for route, visible in enumerate(visible_lengths(case)):
        output = _official_fp8(
            case["torch_npu"],
            query[route : route + 1],
            key,
            weights[route : route + 1],
            query_scale[route : route + 1],
            key_scale,
            torch.tensor([1], dtype=torch.int32, device=query.device),
            torch.tensor([visible], dtype=torch.int32, device=query.device),
            case["route_table"][route : route + 1],
            sparse_mode,
        )
        rows.append(output.reshape(-1)[:TOPK])
    return torch.stack(rows)


def _fp8_source_scores(case, request, route, ids):
    """Reference FP8 dot, ReLU, FP32 weighting and BF16 score rounding."""
    query, query_scale, key, key_scale, weights = _quantized_inputs(case)
    source = torch.tensor(ids, dtype=torch.int64, device="cpu")
    blocks = case["block_table"][request].cpu()[source // BLOCK].long()
    offsets = source % BLOCK
    keys = torch.empty((len(ids), HEAD_DIM), dtype=torch.float64, device="cpu")
    scales = torch.empty(len(ids), dtype=torch.float64, device="cpu")
    for block in blocks.unique().tolist():
        positions = (blocks == block).nonzero(as_tuple=True)[0]
        keys[positions] = key[block, :, 0].float().cpu()[offsets[positions]].double()
        scales[positions] = key_scale[block, :, 0].cpu()[offsets[positions]].double()
    dot = (keys @ query[route].float().cpu().double().T).clamp_min(0)
    folded = query_scale[route].cpu().double() * weights[route].cpu().double()
    products = dot * folded * scales[:, None]
    exact = products.sum(dim=1)
    rounded = exact.to(torch.bfloat16).double()
    # Bound FP32 accumulation and BF16 rounding locally at the cutoff.
    error = products.abs().sum(dim=1) * (2.0**-16)
    error += rounded.abs() * (torch.finfo(torch.bfloat16).eps / 2)
    return dict(zip(ids, rounded.tolist(), strict=True)), dict(zip(ids, error.tolist(), strict=True))


def quantize(case, tensor):
    if case["fp8"]:
        return quantize_fp8(tensor, case["torch_npu"])
    return quantize_int8(tensor)


def native_topk(case):
    if case["fp8"]:
        return native_topk_fp8(case)
    return native_topk_int8(case)


def _c8_source_scores(case, request, route, ids):
    if case["fp8"]:
        return _fp8_source_scores(case, request, route, ids)
    return _int8_source_scores(case, request, route, ids)


def pad_index_storage(tensor, padding, guard):
    # FP8 fill/copy is not required when constructing the padded view.
    is_fp8 = tensor.dtype == torch.float8_e4m3fn
    values = tensor.view(torch.uint8) if is_fp8 else tensor
    block_elements = values[0].numel()
    backing = values.new_full((len(values) + 1, block_elements + padding), guard)
    # A view of a single row can canonicalize its stride to the logical
    # width. Set the page pitch explicitly even for BS1 with MTP0.
    view = backing[1:].as_strided(values.shape, (block_elements + padding, *values.stride()[1:]))
    view.copy_(values)
    assert view.stride(0) == block_elements + padding
    assert view.storage_offset() == view.stride(0)
    return view.view(torch.float8_e4m3fn) if is_fp8 else view


DEMAND_CASES = [
    (32, [6, 8, 9, 11, 12, 13], 65536, 1536, 2),
    (32, [1] * 256, 8192, 0, 1),
    (32, [5, 7, 10, 14], 65536, 1536, 3),
    (33, [14], 65536, 128, 1),
    (32, [1, 2, 3, 4], 64000, 1536, 4),
    (32, [1, 2, 3, 4], 131200, 1536, 4),
    (64, [4] * 6, 65536, 1536, 4),
    (32, [4] * 15, 65536, 1536, 4),
    (32, [1] * 32, 32768, 0, 1),
    (64, [1, 4, 2, 3, 1], 16384, 512, 1),
    (16, [3] * 5, 32768, 1536, 1),
    (8, [2] * 2, 16384, 1024, 4),
    (4, [1], 16384, 1536, 1),
    (1, [4], 16384, 128, 4),
    (24, [1, 2, 3, 4] * 4, 16384, 0, 1),
    (48, [2] * 31 + [3], 16384, 1536, 4),
    (7, [2, 3], 16384, 1536, 2),
    (33, [3, 1, 4], 16384, 1536, 3),
    (16, [4] * 8, 131072, 1536, 4),
    (32, [4] * 16, 65536, 1536, 4),
    (64, [1] * 64, 16384, 512, 1),
    (32, [4], 1048576, 1536, 4),
]


def _demand_reference(case):
    # CANN QLI accepts a subset of shard widths. Give the extra heads a real
    # query but zero weight, independently of the kernel's byte packing.
    q, w = case["query"], case["weights"]
    extra = (32 if q.size(1) <= 32 else 64) - q.size(1)
    if extra:
        case = dict(
            case,
            query=torch.cat((q, q[:, :1].expand(-1, extra, -1)), dim=1),
            weights=torch.cat((w, w.new_zeros((len(w), extra))), dim=1),
        )
    return native_topk(case).cpu()


@pytest.mark.parametrize("heads,routes,length,reserve,group_size", DEMAND_CASES)
def test_demand_query_rows(npu, heads, routes, length, reserve, group_size):
    """Compare TopK, the copy plan and tags across cold, warm and full hot buffers."""
    device = npu[0]
    b, h = len(routes), (1 + max(routes)) * TOPK
    case = build_device_case(npu, heads, routes, length)
    case["weights"].abs_()
    ends, lengths = case["metadata"]
    # Vary the visible tail without changing the resident last page.
    case["actual_key"] = [length - (i * 17 % BLOCK) for i in range(b)]
    lengths.copy_(ends.new_tensor(case["actual_key"]))
    ref = _demand_reference(case)
    q, qs, k, ks, w = _quantized_inputs(case)
    w = pad_index_storage(w, 8, 4)
    if heads in (8, 64):
        k = pad_index_storage(k, 96, 0x7E if case["fp8"] else 127)
        ks = pad_index_storage(ks, 9, 4)
    starts = torch.cat((ends.new_zeros(1), ends))
    owners = torch.arange(b, device=device, dtype=torch.int32)
    requests = ends.new_tensor([i for i, count in enumerate(routes) for _ in range(count)])
    pages = length // BLOCK
    source = torch.arange(1, b * pages + 1, device=device, dtype=torch.int32).view(b, pages)
    resident = torch.zeros_like(source)
    resident[:, -1] = 1
    hot = torch.arange(1, b * (h // BLOCK) + 1, device=device, dtype=torch.int32).view(b, -1)
    tags = ends.new_full((b, h), -1)
    inverse = ends.new_empty((b, b * pages + 1))
    slots = torch.empty((b, length), dtype=torch.int16, device=device)
    tables = ends.new_empty((3, b, pages))
    meta, empty = ends.new_empty((b, 6)), torch.empty_like(tags)
    projection = ends.new_full((b, h + 3), -1) if group_size >= 3 else None
    valid, active = ends.new_empty(1), torch.empty_like(ends)
    scores = torch.empty((b, length), dtype=torch.uint16, device=device)
    out = make_outputs(case)
    ops = torch.ops._C_ascend

    def step():
        ops.hisparse_pre_qlih(
            starts,
            requests,
            lengths,
            owners,
            source,
            resident,
            hot,
            tables,
            valid,
            active,
            tags,
            inverse,
            slots,
            empty,
            meta,
            1,
            projection_state=projection,
        )
        ops.hisparse_fused_quant_lightning_indexer_hit(
            w,
            qs,
            q,
            ks,
            k,
            case["block_table"],
            active,
            lengths,
            valid,
            slots,
            empty,
            meta,
            scores,
            *out,
            max_query_rows=max(4, max(routes)),
        )
        ops.hisparse_post_qlih(meta, scores, *out[3:], tables[0], inverse, tags, empty, reserve, group_size)

    for stage in ("cold", "reuse", "spill"):
        before = tags.cpu()
        step()
        src, dst, sizes, moves, targets, counts = [x.cpu().reshape(x.size(0), -1) for x in out]
        offset = 0
        for i, rows in enumerate(routes):
            base = (1 + i * pages) * BLOCK
            mapping = torch.full((length,), -2, dtype=torch.int32)
            mapping[-BLOCK:] = -1
            live = torch.where(before[i] >= 0)[0]
            mapping[before[i, live].long() - base] = live.int()
            selected = src[offset : offset + rows].long()
            slots_before = mapping[selected]
            union = selected[slots_before == -2].unique(sorted=True)
            count = int(counts[i, 0])
            assert count == len(union)
            if stage == "reuse":
                assert count == 0
            if stage == "spill":
                assert count > 0 and len(live) == h
            assert torch.equal(moves[i, :count], union)
            chosen = targets[i, :count]
            assert len(chosen.unique()) == count and ((chosen >= 0) & (chosen < h)).all()
            assert not torch.isin(chosen, slots_before[slots_before >= 0]).any()
            mapping[union] = chosen
            assert torch.equal(mapping[selected], dst[offset : offset + rows])
            for j in range(rows):
                row = offset + j
                assert len(src[row].unique()) == TOPK
                visible = case["actual_key"][i] - rows + j + 1
                assert (src[row] >= 0).all() and (src[row] < visible).all()
                _assert_topk_members(case, ref, src[row], i, row)
                expected = selected[j][slots_before[j] == -2].sort().values
                assert sizes[row, 0] == len(expected)
                assert torch.equal(selected[j, : len(expected)], expected)
            if stage == "reuse":
                # Force overflow with both hits and misses. These filler tags are real offloaded tokens.
                tags[i].copy_(torch.arange(h, dtype=torch.int32, device=device) + base)
            offset += rows
        if stage != "reuse":
            free = (tags.cpu() < 0).sum(1)
            if stage == "spill":
                assert (free == reserve).all()
            else:
                assert (free >= reserve).all()

    if routes == [1, 2, 3, 4] and length == 64000:
        # The first three state rows are now owned by new short requests.
        # Admission invalidates their physical tags even if the page IDs match.
        tags[:3].fill_(-1)
        if projection is not None:
            projection[:3].fill_(-1)
        _check_short_demand(step, lengths, resident, meta, out)
    if heads in (7, 32, 64) and b in (2, 5, 15):
        _replay_demand(step, routes, owners, valid, active, meta, tags, out, ref, case)


def _check_short_demand(step, lengths, resident, meta, out):
    # One batch spans resident-only requests, a partly offloaded request
    # crossing the TopK boundary and a long request that retains its state.
    lengths[:3].copy_(lengths.new_tensor([1, TOPK, TOPK + 1]))
    resident[:2].fill_(1)
    resident[2, TOPK // BLOCK] = 1
    step()
    src, dst, sizes, _, _, counts = [t.cpu() for t in out]
    assert meta[:3, 5].cpu().tolist() == [0, 0, TOPK]
    assert counts[:3].tolist() == [0, 0, TOPK]
    assert sizes[:3].tolist() == [0, 0, 0]
    assert (dst[:3] == -1).all()
    for row, visible in enumerate((1, TOPK - 1, TOPK, TOPK - 1, TOPK)):
        ids = src[row, 0]
        assert torch.equal(ids[:visible].sort().values, torch.arange(visible, dtype=ids.dtype))
        assert (ids[visible:] == -1).all()
    assert sizes[3:5].tolist() == [TOPK - 1, TOPK]
    step()
    assert out[-1][:3].cpu().tolist() == [0, 0, 0]


def _replay_demand(step, routes, owners, valid, ends, meta, tags, out, ref, case):
    """Replay the same graph with a partial batch, an idle DP rank and a full batch."""
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        step()

    bound = owners.clone()
    for live in (len(routes) - 1, 0, len(routes)):
        owners.copy_(bound)
        owners[live:].fill_(-1)
        before = tags[live:].cpu()
        for tensor in out:
            tensor.fill_(-313)
        graph.replay()
        torch.npu.synchronize()
        assert valid.item() == live
        end = sum(routes[:live])
        assert (ends[live:].cpu() == end).all()
        assert (meta[live:, 0].cpu() == -1).all() and (meta[live:, 1:].cpu() == 0).all()
        assert torch.equal(tags[live:].cpu(), before)
        src, dst, sizes, _, _, counts = out
        assert (src[end:].cpu() == -1).all() and (dst[end:].cpu() == -1).all()
        assert (sizes[end:].cpu() == 0).all() and (counts[live:].cpu() == 0).all()
        offset = 0
        for i, rows in enumerate(routes[:live]):
            for row in range(offset, offset + rows):
                _assert_topk_members(case, ref, src[row, 0].cpu(), i, row)
            offset += rows


@pytest.mark.parametrize("mtp", [0, 3, 5, 13])
def test_qlih_joint_decode(npu, monkeypatch, mtp):
    """Run actual cache binding, all four kernels and a CPU attention oracle across steps."""
    from vllm.v1.hisparse import runtime as core

    from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl
    from vllm_ascend.hisparse import backend
    from vllm_ascend.hisparse.host_pool import allocate_mapped_host
    from vllm_ascend.hisparse.plan_pipeline import AicpuPlanPipeline
    from vllm_ascend.hisparse.qlih_fe import bind_qlih_fe

    device, fp8, _ = npu
    dtype, encoding = (torch.float8_e4m3fn, "fp8") if fp8 else (torch.int8, "int8")
    rows, length, heads = mtp + 1, 32768, 32
    config = SimpleNamespace(
        attention_config=SimpleNamespace(
            hisparse_config=SimpleNamespace(device_buffer_size=None, eager_host_mirror=True)
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=mtp, max_num_new_slots_for_drafting=0),
    )
    resolved = core.ResolvedHiSparseConfig.from_vllm_config(config, TOPK, BLOCK)
    assert resolved.device_buffer_size == (rows + 1) * TOPK
    if mtp == 5:
        config.attention_config.hisparse_config.device_buffer_size = resolved.device_buffer_size - 1
        resolved = core.ResolvedHiSparseConfig.from_vllm_config(config, TOPK, BLOCK)
    config.attention_config.hisparse_config.device_buffer_size = rows * TOPK - 1
    with pytest.raises(ValueError, match="device_buffer_size"):
        core.ResolvedHiSparseConfig.from_vllm_config(config, TOPK, BLOCK)

    # Select the actual Ascend backend in this model-free test process.
    monkeypatch.setattr(core, "get_hisparse_backend", backend.AscendHiSparseBackend)
    monkeypatch.setattr(backend, "is_hisparse_fused_enabled", lambda: True)
    monkeypatch.setattr(backend, "_allocate_resolver_workspace", lambda _: pytest.fail("unexpected Resolve workspace"))
    runtime = core.HiSparseRuntime(resolved, 1, 656, dtype, device, max_swap_rows=rows)
    cache = core.HiSparseCacheHandle(runtime)
    members = [cache]
    if mtp in (3, 13):
        for _ in range(3):
            follower = core.HiSparseRuntime(
                resolved, 1, 656, dtype, device, max_swap_rows=rows, index_group=runtime.index_group
            )
            members.append(core.HiSparseCacheHandle(follower))
    layers = {}
    for i, member in enumerate(members):
        member.index_group_caches = members
        # Skip loading model weights, but use the actual selector and Decode dispatch.
        impl = object.__new__(AscendHiSparseImpl)
        impl.hisparse_cache = member
        impl._fused_enabled, impl.skip_topk = True, i > 0
        impl.scale = 576**-0.5
        impl.index_group_index = i
        impl.index_group = SimpleNamespace(set_logical_topk_ready=lambda index: None)
        impl.ascend_hisparse_cache_handle = None
        layers[f"model.layers.{i}"] = SimpleNamespace(hisparse_cache=member, impl=impl)
    if mtp != 5:  # Exercise binding without a profiled workspace too.
        backend.prepare_hisparse_workspaces(layers)
        assert runtime._ascend_profiled_cache_ops[0] is None
    depth, pages = resolved.device_buffer_size, length // BLOCK
    blocks = (depth + BLOCK - 1) // BLOCK + 2
    slabs = [torch.zeros(blocks * BLOCK * 656, dtype=torch.uint8, device=device) for _ in members]
    hot = torch.arange(2, blocks, device=device, dtype=torch.int32).view(1, -1)
    case = build_device_case(npu, heads, [rows], length)
    case["weights"].abs_()
    if mtp == 13:
        # Query i selects precisely tokens [i*K, (i+1)*K). All are offloaded.
        case["query"].zero_()
        key = case["key"].view(length, HEAD_DIM)
        key.fill_(0.01)
        for row in range(rows):
            case["query"][row, :, row] = 1
            key[row * TOPK : (row + 1) * TOPK, row] = 1
        # Reserve a disjoint slice for the replacement step.
        key[rows * TOPK : (rows + 1) * TOPK, rows] = 1
    q, qs, k, ks, w = _quantized_inputs(case)
    indexer = SimpleNamespace(n_head=heads, enable_sparse_li_c8=True, k_cache=SimpleNamespace(kv_cache=(k, ks)))
    table = SimpleNamespace(block_table=case["block_table"])
    cache.host_block_table = torch.arange(1, pages + 1, dtype=torch.int32, device=device)[None]
    cache.block_table = torch.zeros_like(cache.host_block_table)
    cache.block_table[0, -1] = 1
    ids = torch.zeros(rows, dtype=torch.int32, device=device)
    metadata = SimpleNamespace(
        num_actual_tokens=rows,
        num_decode_tokens=rows,
        num_reqs=1,
        num_decodes=1,
        num_prefills=0,
        max_query_len=rows,
        block_size=BLOCK,
        req_id_per_token=ids,
        query_start_loc=ids.new_tensor([0, rows]),
        seq_lens=ids.new_tensor([length]),
    )
    pool = allocate_mapped_host((len(members), pages + 1, BLOCK, 656), dtype)
    owners = ids.new_zeros(1)
    try:
        for i, (member, slab, host) in enumerate(zip(members, slabs, pool)):
            member.host_block_table, member.block_table = cache.host_block_table, cache.block_table
            member.runtime.bind_hot_cache(
                slab, byte_offset=0, block_stride=BLOCK * 656, num_blocks=blocks, block_size=BLOCK, block_table=hot
            )
            for begin in range(0, length, 2048):
                raw = packed_tokens(torch.arange(begin, begin + 2048), 0, 7 + i, encoding)
                host.view(torch.int8)[1 + begin // BLOCK : 1 + (begin + 2048) // BLOCK].copy_(raw.view(-1, BLOCK, 656))
            slab.view(-1, BLOCK, 656)[1].copy_(host[-1].view(torch.uint8))
            member.runtime.bind_host_cache(host, registered_host_pool=pool)
            member.runtime.request_state_indices = owners
        # Core registers both the MLA wrapper and the attention it delegates to.
        context = {**layers, "model.layers.0.self_attn": SimpleNamespace(impl=layers["model.layers.0"].impl)}
        stream = bind_qlih_fe(context, max_query_rows=max(4, rows))
        assert len(stream.groups) == 1
        assert runtime.cache_ops.workspace is None
        fused = runtime.cache_ops.fused
        if mtp in (3, 13):
            pipeline = AicpuPlanPipeline(context, set())
            assert pipeline.groups == [list(layers)]
            assert fused.qlih_fe.projection_state is not None
        fused.configure_payload(num_heads=heads, kv_lora_rank=512, qk_rope_head_dim=64, dtype=torch.bfloat16)
        for layer in layers.values():
            assert layer.hisparse_cache.runtime.cache_ops.fused is fused
            fused.prepare_host_view(layer.hisparse_cache)
            layer.impl._fused_ops_current = fused
        query = torch.randn(rows, heads, 576, dtype=torch.bfloat16, device=device)

        def decode():
            cache.prepare_group_for_batch(metadata)
            plan = fused.plan_for_batch(cache, cache, metadata)
            outputs = []
            for i, (layer, slab) in enumerate(zip(layers.values(), slabs)):
                impl = layer.impl
                impl._fused_plan = plan
                impl._prepare_indexer_metadata(table, metadata)
                if i == 0:
                    src = table.topk_selector(q, w, indexer, table, qs)
                else:
                    assert table.topk_selector is None
                out = impl._execute_sparse_flash_attention_process(
                    query[:, :, :512],
                    query[:, :, 512:],
                    (slab,),
                    src,
                    metadata,
                    metadata.query_start_loc[1:],
                    metadata.seq_lens,
                )
                outputs.append(out.clone())
            stream.join()
            return src, outputs

        for stage in ("cold", "reuse", "replacement", "recycle"):
            if stage == "replacement":
                # Drastically change TopK and request enough free space to force eviction.
                replacement = torch.randn_like(case["query"])
                if mtp == 13:
                    replacement.zero_()
                    replacement[:, :, rows] = 1
                q, qs = quantize(case, replacement)
                fused.qlih_fe.reserve = depth - 128
            if stage == "recycle":
                stream.invalidate(ids[:1].long())
                fused.qlih_fe.reserve = 1536
            if stage == "reuse" and len(members) > 1:
                torch.npu.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    src, outputs = decode()
                graph.replay()
            else:
                src, outputs = decode()
            torch.npu.synchronize()
            count = int(fused.miss_counts[0])
            if stage == "reuse":
                assert count == 0
            elif mtp == 13 and stage != "cold":
                assert count == TOPK, stage
            else:
                assert count > 0, stage
            if mtp == 13 and stage == "cold":
                assert count == rows * TOPK
                assert torch.equal(src.cpu().flatten().long(), torch.arange(count))
            moves = fused.miss_src[0, 0, :count].cpu().long()
            slots = fused.miss_dst[0, 0, :count].cpu().long()
            if stage == "replacement":
                assert int((runtime.index_group.device_global_indices >= 0).sum()) == 128
            selected = [(0, row.long()) for row in src[:, 0].cpu()]
            for i, (out, slab, host) in enumerate(zip(outputs, slabs, pool)):
                actual = slab.view(-1, 656).view(torch.int8)[2 * BLOCK :].cpu()[slots]
                assert torch.equal(actual, host.view(torch.int8)[1:].view(-1, 656)[moves])
                golden = Case(query.cpu(), host, slab, [], 0, selected, 7 + i, BLOCK, kv_encoding=encoding)
                check_attention(out, golden.golden())
    finally:
        torch.npu.synchronize()
        for member in members:
            member.unbind_cache()
        pool._hisparse_registration.close()
