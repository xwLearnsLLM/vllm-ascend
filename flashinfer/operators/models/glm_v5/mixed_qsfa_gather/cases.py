"""Independent CPU oracle, deterministic fixtures and samples for mixed_qsfa_gather."""

import torch

from . import reference
from .config import PAGE, QUERY_DIM, RECORD_BYTES, TOPK, host_rows, hot_rows
from .records import MappedHost, PAYLOAD_CHUNK, random_records

SEED = 20261202
CASE_PARAMETERS = (
    {"rows": 6, "heads": 16, "kv_tokens": 8192, "miss": 1.0, "decode_batch": True},
    {"rows": 6, "heads": 8, "kv_tokens": 8192, "miss": 0.0, "decode_batch": False},
    {
        "rows": 12,
        "heads": 64,
        "kv_tokens": 16384,
        "miss": 0.5,
        "decode_batch": True,
        "sparse_mode": 0,
    },
    {"rows": 6, "heads": 32, "kv_tokens": 65536, "miss": 0.9, "decode_batch": True},
)
TOLERANCES = ((0.08, 0.02),)
_LIVE_HOST_MAPPINGS = []


def _shapes(rows, heads, kv_tokens):
    return {
        "q": (int(rows), int(heads), QUERY_DIM),
        "host_records": (host_rows(kv_tokens), RECORD_BYTES),
        "hot_records": (hot_rows(rows), RECORD_BYTES),
        "miss_src": (int(rows), TOPK),
        "miss_dst": (int(rows), TOPK),
    }


def plan(shapes, device, ratio=1.0, seed=SEED):
    """Build ``(miss_src, miss_dst, miss_counts, generator)`` for one case."""
    rows = int(shapes["q"][0])
    topk = int(shapes["miss_src"][1])
    pool = int(shapes["host_records"][0])
    hot = int(shapes["hot_records"][0])
    generator = torch.Generator().manual_seed(seed)
    stride = max(1, pool // topk)
    jitter = torch.randint(0, stride, (rows, topk), generator=generator, dtype=torch.int32)
    logical = torch.arange(topk, dtype=torch.int32)[None, :] * stride + jitter
    logical.remainder_(pool)
    page_map = torch.randperm(pool // PAGE, generator=generator).to(torch.int32)
    src = page_map[logical // PAGE]
    src.mul_(PAGE)
    src.add_(logical.remainder_(PAGE))
    del logical, jitter
    dst = torch.randperm(hot, generator=generator)[: rows * topk]
    dst = dst.view(rows, topk).to(torch.int32)
    counts = torch.full((rows,), int(round(topk * float(ratio))), dtype=torch.int32)
    return src.to(device), dst.to(device), counts.to(device), generator


def build_query(shapes, seed=SEED):
    rows = int(shapes["q"][0])
    heads = int(shapes["q"][1])
    generator = torch.Generator().manual_seed(seed + 1)
    return (torch.randn((rows, heads, QUERY_DIM), generator=generator) * 0.15).to(torch.bfloat16)


def fill_host_pool(shapes, src, seed=SEED, host_target=None):
    pool = int(shapes["host_records"][0])
    generator = torch.Generator().manual_seed(seed)
    if host_target is None:
        host_records = torch.empty((pool, RECORD_BYTES), dtype=torch.uint8)
    else:
        if tuple(host_target.shape) != (pool, RECORD_BYTES):
            raise ValueError(f"host_target must be [{pool}, {RECORD_BYTES}]")
        host_records = host_target
    touched = torch.unique(src.detach().cpu().reshape(-1))
    touched = touched[(touched >= 0) & (touched < pool)]
    for start in range(0, int(touched.numel()), PAYLOAD_CHUNK):
        stop = min(start + PAYLOAD_CHUNK, int(touched.numel()))
        payload = random_records(stop - start, generator)
        host_records.index_copy_(0, touched[start:stop].long(), payload)
        del payload
    return host_records


def build_hot_image(shapes, dst, seed=SEED, device=None):
    hot = int(shapes["hot_records"][0])
    generator = torch.Generator().manual_seed(seed)
    dst_cpu = dst.detach().cpu() if dst.device.type != "cpu" else dst
    touched = torch.unique(dst_cpu.reshape(-1))
    del dst_cpu
    target = torch.device(device) if device is not None else torch.device("cpu")
    if target.type == "cpu":
        image = torch.full((hot, RECORD_BYTES), 0xA5, dtype=torch.uint8)
        staging = None
    else:
        image = torch.empty((hot, RECORD_BYTES), dtype=torch.uint8, device=target)
        image.fill_(0xA5)
        staging = torch.empty(
            (min(PAYLOAD_CHUNK, int(touched.numel()) or 1), RECORD_BYTES),
            dtype=torch.uint8,
            device=target,
        )
    for start in range(0, int(touched.numel()), PAYLOAD_CHUNK):
        stop = min(start + PAYLOAD_CHUNK, int(touched.numel()))
        width = stop - start
        payload = random_records(width, generator)
        index = touched[start:stop].long()
        if staging is None:
            image.index_copy_(0, index, payload)
        else:
            staging[:width].copy_(payload.to(target))
            image.index_copy_(0, index.to(target), staging[:width])
        del payload
    return image


def sample(
    torch,
    torch_npu,
    *,
    rows=6,
    heads=16,
    kv_tokens=8192,
    miss=1.0,
    sparse_mode=3,
    decode_batch=True,
    softmax_scale=None,
    seed=SEED,
):
    """Return ``(args, options, expected_attention)`` for the public operator."""
    shapes = _shapes(rows, heads, kv_tokens)
    src_cpu, dst_cpu, counts_cpu, _ = plan(shapes, "cpu", miss, seed)
    hot_cpu = build_hot_image(shapes, dst_cpu, seed)
    host_cpu = fill_host_pool(shapes, src_cpu, seed)
    q_cpu = build_query(shapes, seed)
    scale = 1.0 / (QUERY_DIM**0.5) if softmax_scale is None else float(softmax_scale)
    expected, _ = reference.run(q_cpu, host_cpu, hot_cpu, src_cpu, dst_cpu, counts_cpu, scale, owned=True)
    del host_cpu, hot_cpu

    device = torch.device("npu", torch.npu.current_device())
    hot_flat = build_hot_image(shapes, dst_cpu, seed, device=device)
    pages = int(shapes["hot_records"][0]) // PAGE
    hot = hot_flat.view(pages, PAGE, 1, RECORD_BYTES)
    host = MappedHost(int(shapes["host_records"][0]), RECORD_BYTES)
    _LIVE_HOST_MAPPINGS.append(host)
    fill_host_pool(shapes, src_cpu, seed, host_target=host.tensor)
    q = q_cpu.to(device)
    src = src_cpu.to(device)
    dst = dst_cpu.to(device)
    counts = counts_cpu.to(device)
    args = (q, int(host.device_ptr), int(host.tensor.shape[0]), hot, src, dst)
    options = {
        "host_kv": host.tensor,
        "miss_counts": counts,
        "softmax_scale": scale,
        "sparse_mode": sparse_mode,
        "decode_batch": decode_batch,
    }
    return args, options, expected
