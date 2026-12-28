"""HiSparse Copy-SFA cases: counter-based fixtures and an independent CPU golden.

The fixtures and the golden are ported from the operator team's ``tests/_hisparse_cases.py`` of
nanovllm-DSA-offload @ 4235e004 (branch origin/ops_copysfa_c8_hisparse). ``Case.golden`` recomputes
every query from the original logical KV, so it never reads the copied cache. ``TOLERANCES`` keeps the
operator team's ``check_attention`` values for ``attention_out``. The Ascend910C kernel stores int8 KV
rows and the Ascend950 kernel FP8 rows, so ``parameters_for`` selects the cases by kernel id.
"""

from dataclasses import dataclass
from itertools import accumulate

import torch

from .operator import INPUT_NAMES

TOPK, COPY, ROW, POISON = 2048, 32768, 656, -91
TOLERANCES = ((0.008, 0.05),)

COMMON = {"batch": 2, "routes": 2, "heads": 16, "source_len": 2560, "cache": 2048, "union": 8, "page": 128}


def _case(kv_encoding, **overrides):
    return dict(COMMON, kv_encoding=kv_encoding, **overrides)


CASE_PARAMETERS = (
    # Ascend910C (arch22, int8 KV rows): steady-state copy, whole-cache first fill, 128 heads.
    _case("int8", first_fill=[False, False]),
    _case("int8", first_fill=[True, False]),
    _case("int8", batch=1, routes=1, heads=128, union=0, first_fill=[True]),
    # Ascend950 (arch35, FP8 KV rows): the same three shapes plus FP16 queries.
    _case("fp8", first_fill=[False, False]),
    _case("fp8", first_fill=[True, False]),
    _case("fp8", batch=1, routes=1, heads=128, union=0, first_fill=[True]),
    _case("fp8", dtype=torch.float16),
    # Per-request union limits. One request is enough to force the batch to pre-copy.
    _case("int8", routes=[1, 4], heads=32, source_len=4096, union=[0, 512]),
    _case("int8", routes=[4, 1], heads=64, source_len=4096, union=[7, 513]),
    _case("int8", routes=[1, 4], heads=32, source_len=4096, union=[0, 1024]),
    _case("int8", routes=[4, 1], heads=64, source_len=4096, union=[1025, 1]),
    _case("fp8", routes=[1, 4], heads=32, source_len=4096, union=[512, 0]),
    _case("fp8", routes=[1, 4], heads=32, source_len=4096, union=[0, 513]),
    _case("fp8", routes=[4, 1], heads=64, source_len=4096, union=[8, 1024]),
    _case("fp8", routes=[3, 2], heads=64, source_len=4096, union=[1025, 1]),
    _case("fp8", batch=1, routes=1, heads=128, source_len=4096, union=1024),
)


def parameters_for(kernel_id):
    """Ascend910C runs the int8 cases; every other declared SoC runs the FP8 cases."""
    encoding = "int8" if kernel_id.endswith("Ascend910C") else "fp8"
    return tuple(item for item in CASE_PARAMETERS if item["kv_encoding"] == encoding)


def packed_tokens(tokens, request, seed, kv_encoding="fp8"):
    # Counter-based data: golden can reconstruct the original logical KV without
    # consulting the tested mapping/output cache or retaining a second full DRAM.
    ids = tokens.long().reshape(-1, 1)
    dims = torch.arange(512).reshape(1, -1)
    code = (ids * 1103515245 + dims * 12345 + request * 69069 + seed * 97) & 0x7FFFFFFF
    codes = (code >> 8) % 61 - 30
    if kv_encoding == "fp8":
        latent = (codes.float() / 16).to(torch.float8_e4m3fn)
    elif kv_encoding == "int8":
        latent = codes.to(torch.int8)
    else:
        raise ValueError(f"unsupported C8 encoding {kv_encoding!r}")
    rope_code = ids * 1664525 + torch.arange(64).reshape(1, -1) * 1013904223 + seed + request * 17
    rope = (((rope_code >> 7) % 43 - 21).float() / 64).to(torch.bfloat16)
    scales = 0.02 + ((ids + torch.arange(4) + request) % 13).float() * 0.003
    if kv_encoding == "int8":
        scales = scales / 16  # comparable real-valued KV magnitudes; not FP8 byte reinterpretation
    return torch.cat((latent.view(torch.int8), rope.view(torch.int8), scales.view(torch.int8)), -1)


@dataclass
class Case:
    query: torch.Tensor
    dram: torch.Tensor
    initial: torch.Tensor
    metadata: list
    null_value: int
    selections: list
    seed: int
    page: int
    scale: float = 576**-0.5
    kv_encoding: str = "fp8"

    def golden(self):
        """Attention of every query over its original logical KV (never over the copied cache)."""
        result = torch.zeros((*self.query.shape[:2], 512), dtype=torch.float32)
        for t, (b, ids) in enumerate(self.selections):
            if not len(ids):
                continue
            raw = packed_tokens(ids, b, self.seed, self.kv_encoding)
            value = raw[:, :512].contiguous()
            if self.kv_encoding == "fp8":
                value = value.view(torch.float8_e4m3fn)
            value = value.float()
            scales = raw[:, 640:].contiguous().view(torch.float32)
            value = (value * scales.repeat_interleave(128, -1)).to(self.query.dtype).float()
            rope = raw[:, 512:640].contiguous().view(torch.bfloat16).to(self.query.dtype).float()
            key = torch.cat((value, rope), -1)
            result[t] = ((self.query[t].float() @ key.T) * self.scale).softmax(-1) @ value
        return result

    def expected_cache(self, active=None):
        """HBM cache after the copy plan of every (active) request has been applied."""
        _, _, hot, ends, _, _, _, _, _, cs, cd, cc = self.metadata
        result = self.initial.clone()
        rows = result.view(-1, ROW)
        for b in range(len(ends) if active is None else active):
            n = int(cc[b])
            ids = cs[b, 0, :n].long()
            slots = cd[b, 0, :n].long()
            physical = hot[b, slots // self.page].long() * self.page + slots % self.page
            rows[physical] = packed_tokens(ids, b, self.seed, self.kv_encoding)
        return result


def make_case(
    *,
    batch=3,
    routes=4,
    heads=64,
    source_len=8192,
    cache=4096,
    union=100,
    page=128,
    null_value=0,
    first_fill=None,
    valid=None,
    dtype=torch.bfloat16,
    resident_tokens=256,
    seed=7,
    kv_encoding="fp8",
):
    """Independent requests: a permuted DRAM, a resident HBM region, a hot cache and copy plans."""
    if isinstance(routes, int):
        routes = [routes] * batch
    if len(routes) != batch or any(r < 1 or r > 16 for r in routes):
        raise ValueError("routes must supply 1..16 queries per request")
    if not (0 < page <= 4096 and page & (page - 1) == 0):
        raise ValueError("page must be a power of two in 1..4096")
    if source_len % page or cache % page or cache < TOPK or cache > COPY:
        raise ValueError("source/cache must be page aligned; 2048<=C<=32768")
    if isinstance(union, int):
        union = [union] * batch
    if len(union) != batch or any(u < 0 or u > cache or u > TOPK for u in union):
        raise ValueError("union must fit the Hot cache and be <= 2048")
    first_fill = first_fill or [False] * batch
    t = sum(routes)
    valid = [TOPK] * t if valid is None else list(valid)
    if len(valid) != t or any(v < 0 or v > TOPK for v in valid):
        raise ValueError("valid TopK lengths must be in 0..2048")
    g = torch.Generator().manual_seed(seed)
    nsource, nhot = source_len // page, cache // page
    nresident = (resident_tokens + page - 1) // page
    resident_len = nresident * page
    if source_len < resident_len + cache + max(union) + max(routes):
        raise ValueError("source_len must leave space for private misses beyond resident+cache")
    source = torch.stack([1 + b * nsource + torch.randperm(nsource, generator=g).int() for b in range(batch)])
    # Resident may be narrower than Source. All later logical pages are offloaded.
    resident = torch.full((batch, max(1, nresident + 1)), null_value, dtype=torch.int32)
    hot = torch.stack([b * (nhot + nresident) + torch.randperm(nhot, generator=g).int() for b in range(batch)])
    for b in range(batch):
        resident[b, :nresident] = b * (nhot + nresident) + nhot + torch.arange(nresident, dtype=torch.int32)
    # DRAM block 0 is the null page (poison); every other block holds one source page.
    dram = torch.full((1 + batch * nsource, page, 1, ROW), POISON, dtype=torch.int8)
    initial = torch.full((batch * (nhot + nresident), page, 1, ROW), POISON, dtype=torch.int8)
    for b in range(batch):
        for begin in range(0, source_len, 2048):
            ids = torch.arange(begin, min(begin + 2048, source_len))
            physical = source[b, ids // page].long() * page + ids % page
            dram.view(-1, ROW)[physical] = packed_tokens(ids, b, seed, kv_encoding)
        ids = torch.arange(resident_len)
        physical = resident[b, ids // page].long() * page + ids % page
        initial.view(-1, ROW)[physical] = packed_tokens(ids, b, seed, kv_encoding)
    ends = torch.tensor(list(accumulate(routes)), dtype=torch.int32)
    lens = torch.full((batch,), source_len, dtype=torch.int32)
    fill = torch.tensor(first_fill, dtype=torch.int32)
    src = torch.full((t, 1, TOPK), -1, dtype=torch.int32)
    dst = torch.full_like(src, -1)
    qm = torch.zeros(t, dtype=torch.int32)
    cs = torch.full((batch, 1, COPY), -1, dtype=torch.int32)
    cd = torch.full_like(cs, -1)
    cc = torch.zeros(batch, dtype=torch.int32)
    selections = []
    start = 0
    for b, r in enumerate(routes):
        union_b = union[b]
        cached = torch.arange(resident_len, resident_len + cache)
        spread = source_len - resident_len - cache - max(routes)
        miss_ids = resident_len + cache + torch.randperm(spread, generator=g)[:union_b]
        miss_slots = torch.randperm(cache, generator=g)[:union_b]
        selected = [torch.randperm(union_b, generator=g) for _ in range(r)]
        eligible_hit = torch.ones(cache, dtype=torch.bool)
        eligible_hit[miss_slots] = False
        hit_slots = eligible_hit.nonzero().flatten()
        used = set()
        for route in range(r):
            q = start + route
            pick = selected[route][: valid[q]]
            used.update(pick.tolist())
            m = len(pick)
            qm[q] = m
            ids, slots = miss_ids[pick], miss_slots[pick]
            count = valid[q] - m
            nr = min(resident_len, count // 3)
            resident_ids = torch.randperm(resident_len, generator=g)[:nr]
            hs = hit_slots[torch.randperm(len(hit_slots), generator=g)[: count - nr]]
            if nr + len(hs) != count:
                raise ValueError("cache too small for the selected miss/hit union")
            ids = torch.cat((ids, resident_ids, cached[hs]))
            slots = torch.cat((slots, torch.full((nr,), -1), hs))
            src[q, 0, : valid[q]] = ids.int()
            dst[q, 0, : valid[q]] = slots.int()
            selections.append((b, ids))
        used = torch.tensor(sorted(used), dtype=torch.long)
        full_cached = cached.clone()
        full_cached[miss_slots] = miss_ids
        physical = hot[b, torch.arange(cache) // page].long() * page + torch.arange(cache) % page
        if first_fill[b]:
            plan_src, plan_dst = full_cached, torch.arange(cache)
        else:
            # Leave stale/poisoned KV at miss destinations; all other hot bytes are valid.
            initial.view(-1, ROW)[physical] = packed_tokens(cached, b, seed, kv_encoding)
            initial.view(-1, ROW)[physical[miss_slots[used]]] = POISON
            plan_src, plan_dst = miss_ids[used], miss_slots[used]
        n = len(plan_src)
        cs[b, 0, :n], cd[b, 0, :n], cc[b] = plan_src.int(), plan_dst.int(), n
        start += r
    query = (torch.randn(t, heads, 576, generator=g) * 0.4).to(dtype)
    metadata = [source, resident, hot, ends, lens, fill, src, dst, qm, cs, cd, cc]
    return Case(query, dram, initial, metadata, null_value, selections, seed, page, kv_encoding=kv_encoding)


def make_inputs(**configuration):
    """CPU tensors of one case: ``(buffers by input name, case)``."""
    case = make_case(**configuration)
    tensors = [case.query, case.initial, case.dram, *case.metadata]
    return dict(zip(INPUT_NAMES, tensors)), case


def sample(torch, torch_npu, **configuration):
    """Deterministic inputs on the NPU, the two public attributes and the CPU golden attention."""
    del torch  # the fixtures only need the module imported by the caller
    buffers, case = make_inputs(**configuration)
    # Four-dimensional TorchNPU tensors otherwise default to NCHW, which the runtime adapter refuses.
    args = [torch_npu.npu_format_cast(buffers[name].npu(), 2) for name in INPUT_NAMES]
    options = {"scale_value": case.scale, "resident_block_null_value": case.null_value}
    return args, options, case.golden()
