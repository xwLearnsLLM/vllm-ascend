from flashinfer.operators.models.hy_v4.pool_key_indexer.operator import MAX_CORE_GROUPS, MAX_POOLS, MAX_ROWS, PLAN_WORDS

FAST_VERSION = 6
TILED_VERSION = 7
GENERAL_VERSION = 5
GENERAL_WIDE_VERSION = 8
PREFILL_WIDE_VERSION = 9
LEGACY_MAX_POOLS = 65536
TILE_ROWS = 8
TILE_POOLS = 256  # wire::TilePools in pool_key_indexer_plan.h
LEGACY_CORE_SLOTS = 32  # Fixed v5 jobs and v6 PA/prefill wire capacity, not the launch width.
GENERAL_JOB_BASE, GENERAL_WIDE_JOB_BASE = 2080, 2064
PREFILL_WAVE_BASE, WAVE_JOB_BYTES = 24, 6
PREFILL_PREFIX_BASE, PREFILL_TASK_BASE = 80, 128
PREFILL_CAPACITY, PREFILL_WIDE_CAPACITY = 113, 117
BALANCED_DECODE = 2
BALANCED_CORE_GROUPS = 28


def device_core_groups(torch_npu, device):
    props = torch_npu.npu.get_device_properties(device)
    return min(MAX_CORE_GROUPS, int(props.cube_core_num), int(props.vector_core_num) // 2)


def _general_golden(torch, plan, batches, lengths, options, cores):
    packed = options.get('layout_q') == 'TND'
    paged = options.get('layout_k') == 'PA_BBND'
    pool = options.get('pool_size', 4)
    slots = options.get('topk', 2048) // pool
    stride = (slots - 1 + 15) // 16 * 16
    flags = 4 | (pool << 5) | (slots << 13) | (8 if packed else 0) | (16 if paged else 0)
    flags |= 1 if packed or options.get('seqused_q') is not None else 0
    flags |= 2 if packed or options.get('seqused_k') is not None else 0
    records = lengths.tolist()
    long_plan = any(pools > LEGACY_MAX_POOLS for _, pools, _ in records)
    row_limit = options.get('max_seqlen_q') or MAX_ROWS
    heads = options.get('num_heads_q', 16)
    q = k = 0
    split_parts = []
    for i, (rows, pools, tail) in enumerate(records):
        start = pool * pools + tail - rows
        parts = 1
        if not long_plan:
            for candidate in (8, 4, 2):
                step = pools // (128 * candidate) * 128
                if (
                    candidate * stride <= slots * pool
                    and pools >= candidate * 4096
                    and candidate * len(records) * row_limit <= cores
                    and start // pool >= (candidate - 1) * step + slots
                ):
                    parts = candidate
                    break
        step = pools // (128 * parts) * 128
        batches[i] = torch.tensor([q, k, rows, pools, start, parts, stride, step])
        q += rows
        k += pools
        split_parts.append(parts)
    wide = cores > LEGACY_CORE_SLOTS
    version = GENERAL_WIDE_VERSION if wide else GENERAL_VERSION
    plan[:7] = torch.tensor([version, 0, flags, len(records), q, k, heads])
    total = q if packed else len(records) * row_limit
    pair = (
        not long_plan
        and heads <= 32
        and not (packed or paged or options.get('seqused_q') is not None)
        and row_limit % 2 == 0
        and total >= 2 * cores
    )
    advance = cores * (2 if pair else 1)
    if wide:
        plan[9] = cores
        end = GENERAL_WIDE_JOB_BASE + 3 * MAX_CORE_GROUPS
        jobs = plan[GENERAL_WIDE_JOB_BASE:end].view(MAX_CORE_GROUPS, 3)
    else:
        jobs = plan[GENERAL_JOB_BASE:].view(LEGACY_CORE_SLOTS, 3)
    if 0 < total <= cores // 2:
        row_parts = [
            parts if i < rows else 1
            for (rows, _, _), parts in zip(records, split_parts, strict=True)
            for i in range(rows if packed else row_limit)
        ]
        for core in range(cores):
            part, row = divmod(core, total)
            parts = row_parts[row]
            jobs[core] = torch.tensor([row if part < parts else total, part, parts if parts > 1 and not part else 0])
    else:
        jobs[:cores, 0] = torch.arange(0, advance, 2 if pair else 1)
    plan[14:16] = torch.tensor([advance, bool(jobs[:, 2].any())])
    return plan


def _decode_cores(sizes, starts, partners):
    b, longest = len(sizes), max(sizes)
    if b in (6, 7) or longest > LEGACY_MAX_POOLS:
        # Four reserved slots; even the first row must fill the last shard's list.
        for i, pools in enumerate(sizes):
            stride = max(128, (pools + 511) // 512 * 128)
            parts = 4 if starts[i] // 4 - 3 * stride >= 511 else 1
            yield range(4 * i, 4 * i + parts), stride, False
    elif b == 16 or longest > 24576:
        splits = [1] * b
        if b == 16 and longest > 8192:
            limit = 2048 if longest > 24576 else 1024
            short = [i for i, n in enumerate(sizes) if n <= limit]
            for first, second in zip(short[::2], short[1::2]):
                partners[first] = second + 1
                splits[second] = 0
        for _ in range(LEGACY_CORE_SLOTS - sum(splits)):
            eligible = [
                i
                for i, n in enumerate(sizes)
                if n >= 4096 and splits[i] < (8 if n > 24576 else 5 if 16384 < n <= 19840 else 4)
            ]
            if not eligible:
                break
            owner = max(eligible, key=lambda i: (sizes[i] - 1) // (128 * splits[i]))
            splits[owner] += 1
        core = 0
        for pools, parts in zip(sizes, splits, strict=True):
            if not parts:
                yield (), 0, False
                continue
            stride = ((pools - 1) // (128 * parts) + 1) * 128
            yield range(core, core + parts), stride, parts > 1 and stride <= 4096 and pools <= 24576
            core += parts
    else:
        for i, pools in enumerate(sizes):
            cores = [4 * i]
            if pools >= 4096:
                cores.extend(range(4 * i + 1, 4 * i + 4))
            if sizes[7 - i] < 4096 and 8192 < pools <= 24576:
                cores.extend(range(29 - 4 * i, LEGACY_CORE_SLOTS - 4 * i))
            parts = len(cores)
            raw = parts == 7 or (parts == 4 and pools <= 8192)
            stride = ((pools + 895) // 896 if parts == 7 else pools // 512) * 128
            yield cores, stride, raw


def _balanced_decode(sizes, starts, cores):
    def stride(pools, parts):
        return (pools + parts * 128 - 1) // (parts * 128) * 128

    parts = [1] * len(sizes)
    for _ in range(cores - len(sizes)):
        eligible = (
            i
            for i, (g, s, n) in enumerate(zip(sizes, starts, parts, strict=True))
            if g >= 4096 and n < 8 and s // 4 >= n * stride(g, n + 1) + 511 and stride(g, n + 1) >= 511
        )
        owner = max(eligible, key=lambda i: stride(sizes[i], parts[i]), default=None)
        if owner is None:
            break
        parts[owner] += 1
    return parts


def _prefill_policy(visible):
    return 0 if visible <= 6144 else 1 if visible <= 9216 else 2


def _prefill_wave(rows, start, cores):
    groups = rows // 8  # A final partial launch runs outside the task table.
    spare = groups % cores
    parts = min(8, cores // spare, start // (4 * 640)) if spare else 0
    return (spare, parts) if groups >= cores and parts >= (2 if cores == BALANCED_CORE_GROUPS else 4) else (0, 0)


def _write_prefill_wave(torch, plan, spare, parts, start, cores, slots, capacity_word):
    plan[capacity_word + 3 : capacity_word + 5] = torch.tensor([parts, 8 * spare])
    end = PREFILL_WAVE_BASE + slots * WAVE_JOB_BYTES // 4
    jobs = plan[PREFILL_WAVE_BASE:end].view(torch.uint16).view(slots, 3)  # u16 begin/count, u8 row/mergeRow
    jobs.view(torch.uint8)[:cores, 5] = 2 * torch.arange(cores)
    for i in range(spare):
        end = (start + 8 * i + 7) // 4
        stride = end // (128 * parts) * 128
        shards = jobs[i * parts : (i + 1) * parts]
        shards[:, 0] = torch.arange(parts) * stride
        shards[:, 1] = stride
        shards[-1, 1] = end - (parts - 1) * stride
        shards.view(torch.uint8)[:, 4] = 8 * i


def _tiled_golden(torch, plan, batches, lengths, limit, row_limit, paged, cores):
    rows, pools, tails = lengths.unbind(1)
    block_ends = ((rows + TILE_ROWS - 1) // TILE_ROWS).cumsum(0)
    plan[:7] = torch.tensor([TILED_VERSION, 0, cores, len(lengths), int(block_ends[-1]), 0, 1048576])
    plan[10:15] = torch.tensor([int(rows.sum()), 0, TILE_ROWS, TILE_POOLS, 3 if paged else 2])
    batches[:, 0] = block_ends  # Exclusive end in the global 8-row block sequence.
    batches[:, 4:6] = lengths[:, :2]
    batches[:, 6] = 4 * pools + tails - rows
    batches[:, 7] = 1
    plan[2064:2066] = torch.tensor([limit, row_limit])
    return plan


def golden(torch, lengths, capacity=2048, *, core_groups, options=None):
    """Build all 2176 words for valid per-request (rows, complete pools, tail) triples."""
    if not 1 <= core_groups <= MAX_CORE_GROUPS:
        raise ValueError(f'core_groups must be in [1, {MAX_CORE_GROUPS}]')
    b = len(lengths)
    query_rows, sizes = lengths[:, :2].T.tolist()
    rows = query_rows[0]
    if options is None:
        row_limit = max(query_rows)
        options = dict(max_seqlen_q=row_limit, max_seqlen_k=capacity)
        if any(n != row_limit for n in query_rows):
            options['seqused_q'] = lengths[:, 0]
        if b != 1:
            options['layout_k'] = 'PA_BBND'
        if b != 1 or capacity != sizes[0]:
            options['seqused_k'] = lengths[:, 1]
    plan = torch.zeros(PLAN_WORDS, dtype=torch.int32)
    batches = plan[16 : 16 + 8 * b].view(b, 8)
    capacity = options.get('max_seqlen_k')
    limit = 0 if capacity is None else capacity + 1
    row_limit = options.get('max_seqlen_q') or 0
    paged = options.get('layout_k') == 'PA_BBND'
    model = (options.get('num_heads_q', 16), options.get('topk', 2048), options.get('pool_size', 4))
    model_bsnd = model == (16, 2048, 4) and options.get('layout_q', 'BSND') == 'BSND'
    if not model_bsnd or (not paged and max(query_rows) < TILE_ROWS):
        plan[7], plan[8] = row_limit, limit
        return _general_golden(torch, plan, batches, lengths, options, core_groups)

    prefill = not paged and b == 1 and sizes[0] <= LEGACY_MAX_POOLS
    decode = paged and all(n == 6 for n in query_rows)
    if not (prefill or decode):
        return _tiled_golden(torch, plan, batches, lengths, limit, row_limit, paged, core_groups)

    longest = max(sizes)
    balanced = decode and b in (8, 16) and core_groups == BALANCED_CORE_GROUPS and longest >= 6144
    four_way = 6 <= b <= 8 and 4 * b <= core_groups
    legacy = b in (8, 16) and longest <= LEGACY_MAX_POOLS
    legacy_shards = legacy and core_groups >= LEGACY_CORE_SLOTS and (b == 16 or longest >= 6144)
    compact = b == 8 and legacy and core_groups >= 24 and not legacy_shards
    direct = decode and not (four_way or compact or legacy_shards)
    starts = lengths[:, 1] * 4 + lengths[:, 2] - lengths[:, 0]
    version = FAST_VERSION
    if balanced:
        parts = _balanced_decode(sizes, starts.tolist(), core_groups)
        plan[:16] = torch.tensor(
            [
                version,
                0,
                core_groups,
                b,
                sum(parts),
                0,
                256,
                0,
                0,
                0,
                b * 6,
                0,
                6,
                TILE_POOLS,
                BALANCED_DECODE,
                row_limit,
            ]
        )
        batches[:, 0] = torch.arange(b) * 6
        batches[:, 4:6] = lengths[:, :2]
        batches[:, 6] = starts
        batches[:, 7] = torch.tensor(parts)
        plan[2064] = limit
        return plan
    if prefill:
        wide = core_groups > LEGACY_CORE_SLOTS
        version = PREFILL_WIDE_VERSION if wide else FAST_VERSION
        slots = MAX_CORE_GROUPS if wide else LEGACY_CORE_SLOTS
        capacity_word = PREFILL_WIDE_CAPACITY if wide else PREFILL_CAPACITY
        start = int(starts[0])
        spare, parts = _prefill_wave(rows, start, core_groups)
        launches = range(spare, rows // TILE_ROWS)
        counts = [len(launches[c::core_groups]) for c in range(core_groups)]
        for per_task in (1, 2, 4, 8, 16):
            if sum((count + per_task - 1) // per_task for count in counts) <= 256:
                break
        else:
            return _tiled_golden(torch, plan, batches, lengths, limit, row_limit, paged, core_groups)
        if parts:
            _write_prefill_wave(torch, plan, spare, parts, start, core_groups, slots, capacity_word)
        n, cores, tile = 0, core_groups, TILE_ROWS * per_task
    elif compact:
        n, cores, tile = 24, 24, 2
    else:
        n, cores, tile = (b if direct else LEGACY_CORE_SLOTS), core_groups, 6
    total = int(lengths[:, 0].sum())
    plan[:14] = torch.tensor([version, 0, cores, b, n, 0, 256, 0, 0, 0, total, 0, tile, TILE_POOLS])
    batches[:, 0] = torch.arange(b) * 6
    batches[:, 4:6] = lengths[:, :2]
    batches[:, 6] = starts
    batches[:, 7] = 1
    if compact:
        plan[80:105] = torch.arange(25)
    if prefill:
        plan[capacity_word : capacity_word + 3] = torch.tensor([limit, 0x48595032, row_limit])
        # When skewed, cores with one extra launch share the shorter histories.
        full, extra = divmod(len(launches), cores)
        skew = extra and (extra >= cores // 2 or 4 * sizes[0] < 12 * rows)
        tasks = plan[PREFILL_TASK_BASE:].view(-1, 8)
        for core in range(cores):
            if skew and core < extra:
                assigned = range(core, (full + 1) * extra, extra)
            elif skew:
                assigned = range(full * extra + core, len(launches), cores - extra)
            else:
                assigned = launches[core::cores]
            stride = 8 * assigned.step if skew else 0
            for i in range(0, len(assigned), per_task):
                group = assigned[i : i + per_task]
                ends = [(start + 8 * launch + 7) // 4 for launch in group]
                policy = sum(_prefill_policy(end) << (2 * j) for j, end in enumerate(ends))
                if policy & (1 << 31):  # Streaming on launch 16 sets the int32 sign bit.
                    policy -= 1 << 32
                tasks[n] = torch.tensor([0, 8 * group[0], 8 * len(group), stride, ends[-1], 0, -1, policy])
                n += 1
            plan[PREFILL_PREFIX_BASE + 1 + core] = n
        plan[4] = n
        return plan

    plan[15] = row_limit
    base, cap = (144, 400) if b == 16 else (128, 113)
    if direct:
        # No task table: the capacity follows all 256 possible batch records.
        plan[14], plan[2064] = 1, limit
        if legacy:
            plan[cap] = limit  # The legacy capacity word is also populated for narrow B8/B16.
        return plan
    plan[cap] = limit
    tasks = plan[base:].view(-1, 8)
    if compact:
        for i, batch in enumerate(batches):
            for q in (0, 2, 4):
                tasks[3 * i + q // 2] = torch.tensor([i, q, 2, 0, (int(batch[6]) + q + 1) // 4, 0, -1, 0])
        return plan
    for i, (owners, stride, raw) in enumerate(_decode_cores(sizes, starts.tolist(), plan[cap + 1 :])):
        parts = len(owners)
        batches[i, 7] = parts or 1
        visible = (int(batches[i, 6]) + 5) // 4
        for shard, core in enumerate(owners):
            begin = shard * stride
            end = visible if shard + 1 == parts else min(visible, (shard + 1) * stride)
            merge = 2 * shard if parts > 1 and shard < 3 else -1
            tasks[core] = torch.tensor([i, raw, stride, begin, end, parts, merge, shard])
    return plan


def sample(torch, torch_npu, *, batch=1, split=False, extended=False, core_groups=None):
    rows = 4096 if batch == 1 else 6
    if batch == 1:
        sizes = [MAX_POOLS if extended else 2048]
    elif split:
        sizes = [511, 513, 2048, 4096, 4097, 6144, 8192, LEGACY_MAX_POOLS]
    else:
        sizes = list(range(513, 513 + batch))
        if extended:
            sizes[-8:] = [4097, 2048, 2048, 65535, 65536, 65537, 262143, MAX_POOLS][-batch:]
    capacity = None if extended and batch in (8, 16) else max(2048, max(sizes))
    x = torch.tensor([[rows, n, i % 4] for i, n in enumerate(sizes)])
    kw = dict(max_seqlen_q=rows, max_seqlen_k=capacity, pool_tail_k=x[:, 2].contiguous().npu())
    if batch != 1:
        kw.update(layout_k='PA_BBND', seqused_k=x[:, 1].contiguous().npu())
    if core_groups is None:
        core_groups = device_core_groups(torch_npu, kw['pool_tail_k'].device.index)
    return (16, 2048, 4), kw, golden(torch, x, core_groups=core_groups, options=kw)


CASE_PARAMETERS = (
    {},
    dict(batch=8),
    dict(batch=8, split=True),
    *(dict(batch=b, extended=True) for b in (1, 8, 16, 32)),
)
TOLERANCES = ((0, 0),)
