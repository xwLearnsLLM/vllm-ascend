# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Independent CPU scoring and deterministic IRS acceptance inputs."""

from itertools import accumulate


def golden(
    torch,
    query,
    weights,
    key_summary,
    *,
    actual_kv_lengths,
    block_table,
    cu_seq_lens,
    max_num_regions,
    head_scale=1.0,
    region_size=8,
    top_k=512,
    return_score=False,
):
    tokens, groups, heads, dim = query.shape
    regions = max_num_regions
    scores = torch.full((groups, tokens, regions), -float("inf"), dtype=torch.float32)
    selected = torch.full((groups, tokens, (top_k + 8) // 8 * 8), -1, dtype=torch.int32)
    counts = torch.zeros((groups, tokens), dtype=torch.int32)
    boundaries = cu_seq_lens.tolist()
    for request, (begin, end) in enumerate(zip(boundaries, boundaries[1:])):
        page_size = key_summary.shape[1]
        keys = torch.zeros((regions, dim), dtype=torch.float64)
        for region in range(regions):
            page = int(block_table[request, region // page_size])
            if 0 <= page < key_summary.shape[0]:
                keys[region] = key_summary[page, region % page_size, 0].double()
        for token in range(begin, end):
            position = int(actual_kv_lengths[request]) - (end - begin) + token - begin
            current = position // region_size
            visible = min(regions, max(0, current))
            for group in range(groups):
                dots = query[token, group].double() @ keys[:visible].T
                # Weight scaling precedes the head sum in the native formula.
                values = (dots.clamp_min(0) * (weights[token, group].double() * head_scale)[:, None]).sum(0)
                values = values.float()
                scores[group, token, :visible] = values
                valid = (~values.isnan()).nonzero().flatten().tolist()
                ranked = sorted(valid, key=lambda index: (-float(values[index]), index))[:top_k]
                ranked.sort()
                selected[group, token, : len(ranked)] = torch.tensor(ranked, dtype=torch.int32)
                selected[group, token, len(ranked)] = current
                counts[group, token] = len(ranked) + 1
    return (scores, selected, counts) if return_score else (selected, counts)


def sample(
    torch,
    torch_npu,
    *,
    dtype="bfloat16",
    weight_dtype="float32",
    return_score=True,
    dim=256,
    heads=4,
    groups=1,
    request_lengths=(3, 2),
    regions=33,
    page_size=16,
    top_k=8,
    pitched=False,
    max_num_regions=None,
    negative_weight=False,
):
    tokens = sum(request_lengths)
    rng = torch.Generator().manual_seed(20261124 + dim + regions + top_k)
    q = (torch.rand((tokens, groups, heads, dim), generator=rng) * 0.5 + 0.25).to(getattr(torch, dtype))
    weights = (torch.rand((tokens, groups, heads), generator=rng) + 0.5).to(getattr(torch, weight_dtype))
    if negative_weight:
        weights.fill_(-1e27)
    # Separated positive key magnitudes make exact ID expectations stable across
    # FP8/BF16 multiplication rounding while still testing the full dot product.
    key = torch.arange(1, regions + 1, dtype=torch.float32)[:, None, None].expand(regions, 1, dim).clone()
    key = (key / 16).to(getattr(torch, dtype))
    cu = torch.tensor([0] + list(accumulate(request_lengths)), dtype=torch.int32)
    lengths = torch.tensor([regions * 8 - i * 16 + count for i, count in enumerate(request_lengths)], dtype=torch.int32)
    pages_per_request = (regions + page_size - 1) // page_size
    table = torch.arange(len(request_lengths) * pages_per_request - 1, -1, -1, dtype=torch.int32).reshape(
        len(request_lengths), pages_per_request
    )
    packed = torch.zeros((table.numel(), page_size, 1, dim), dtype=key.dtype)
    for request in range(len(request_lengths)):
        for region in range(regions):
            packed[table[request, region // page_size], region % page_size] = key[region]
    key = packed
    effective_regions = regions if max_num_regions is None else max_num_regions
    options = dict(
        head_scale=0.5, max_num_regions=effective_regions, region_size=8, top_k=top_k, return_score=return_score
    )
    cpu_options = dict(options, actual_kv_lengths=lengths, block_table=table, cu_seq_lens=cu)
    expected = golden(torch, q, weights, key, **cpu_options)

    def device(tensor):
        return None if tensor is None else torch_npu.npu_format_cast(tensor.npu(), 2)

    device_key = device(key)
    if pitched:
        backing = device(torch.zeros((key.shape[0], page_size + 16, 1, dim), dtype=key.dtype))
        device_key = backing[:, :page_size]
        device_key.copy_(device(key))
    options.update(actual_kv_lengths=device(lengths), block_table=device(table), cu_seq_lens=device(cu))
    return (device(q), device(weights), device_key), options, expected


CASE_PARAMETERS = tuple(
    dict(dtype=dtype, weight_dtype=weight, return_score=full)
    for dtype in ("float16", "bfloat16", "float8_e4m3fn")
    for weight in ("float16", "bfloat16", "float32")
    for full in (False, True)
) + (
    dict(pitched=True, dim=128, dtype="float16"),
    dict(pitched=True, return_score=False, dim=128, top_k=64),
    dict(groups=4, heads=8, weight_dtype="float16"),
    dict(groups=1, heads=128, weight_dtype="bfloat16", return_score=False),
    dict(max_num_regions=0, top_k=512),
    dict(max_num_regions=0, top_k=512, return_score=False),
    dict(negative_weight=True, regions=8, request_lengths=(4,), top_k=4),
    dict(regions=1, request_lengths=(4,), top_k=8),
    dict(regions=2, request_lengths=(4,), top_k=8, return_score=False),
    dict(dtype="float8_e4m3fn", request_lengths=(4,) * 20, regions=512, pitched=True, top_k=512, return_score=True),
    dict(dtype="float8_e4m3fn", request_lengths=(4,) * 20, regions=512, pitched=True, top_k=512, return_score=False),
)
TOLERANCES = ((0.02, 0.003), (0, 0), (0, 0))


def output_count(configuration):
    return 3 if configuration.get("return_score", True) else 2


def tolerances(configuration):
    return TOLERANCES if output_count(configuration) == 3 else ((0, 0),) * 3


def comparison_mask(output_index, reference):
    """The CPU sample's -inf marks Score positions outside the visible range."""
    return ~reference.isneginf() if output_index == 0 and reference.is_floating_point() else None
