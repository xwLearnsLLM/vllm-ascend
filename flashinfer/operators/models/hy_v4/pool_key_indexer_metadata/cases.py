FAST_VERSION = 6
GENERAL_VERSION = 5
MAX_ROWS = 32768
LEGACY_MAX_POOLS = 65536
MAX_POOLS = 262144


def _general_golden(torch, plan, batches, lengths, options, parts):
    """General cases use a uniform split count and cyclic row jobs."""
    packed = options.get('layout_q') == 'TND'
    paged = options.get('layout_k') == 'PA_BBND'
    pool = options.get('pool_size', 4)
    slots = options.get('topk', 2048) // pool
    stride = (slots - 1 + 15) // 16 * 16
    flags = 4 | (pool << 5) | (slots << 13) | (8 if packed else 0) | (16 if paged else 0)
    flags |= 1 if packed or options.get('seqused_q') is not None else 0
    flags |= 2 if packed or options.get('seqused_k') is not None else 0
    q = k = 0
    for i, (rows, pools, tail) in enumerate(lengths.tolist()):
        step = pools // (128 * parts) * 128
        batches[i] = torch.tensor([q, k, rows, pools, pool * pools + tail - rows, parts, stride, step])
        q += rows
        k += pools
    plan[:7] = torch.tensor([GENERAL_VERSION, 0, flags, len(lengths), q, k, options.get('num_heads_q', 16)])
    plan[14:16] = torch.tensor([32, parts > 1])
    total = q if packed else len(lengths) * (options.get('max_seqlen_q') or MAX_ROWS)
    jobs = plan[2080:].view(32, 3)
    for core in range(32):
        part, row = divmod(core, total) if 0 < total <= 16 else (0, core)
        jobs[core] = torch.tensor([row if part < parts else total, part, parts if parts > 1 and not part else 0])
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
        for _ in range(32 - sum(splits)):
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
                cores.extend(range(29 - 4 * i, 32 - 4 * i))
            parts = len(cores)
            raw = parts == 7 or (parts == 4 and pools <= 8192)
            stride = ((pools + 895) // 896 if parts == 7 else pools // 512) * 128
            yield cores, stride, raw


def _prefill_policy(visible):
    return 0 if visible <= 6144 else 1 if visible <= 9216 else 2


def _prefill_launches(torch, plan, rows, start):
    groups = rows // 8  # A final partial launch runs outside the task table.
    spare = groups % 32
    parts = min(8, 32 // spare, start // (4 * 640)) if spare else 0
    if groups < 32 or parts < 4:
        return range(groups)

    # Split the shortest histories before packing the remaining full waves.
    plan[116:118] = torch.tensor([parts, 8 * spare])
    jobs = plan[24:72].view(torch.uint16).view(32, 3)  # u16 begin/count, u8 row/mergeRow
    jobs.view(torch.uint8)[:, 5] = 2 * torch.arange(32)
    for i in range(spare):
        end = (start + 8 * i + 7) // 4
        stride = end // (128 * parts) * 128
        shards = jobs[i * parts : (i + 1) * parts]
        shards[:, 0] = torch.arange(parts) * stride
        shards[:, 1] = stride
        shards[-1, 1] = end - (parts - 1) * stride
        shards.view(torch.uint8)[:, 4] = 8 * i
    return range(spare, groups)


def golden(torch, lengths, capacity=2048, *, options=None, parts=1):
    """Build all 2176 words from per-request (rows, complete pools, tail) triples."""
    b = len(lengths)
    sizes = lengths[:, 1].tolist()
    if options is None:
        options = dict(max_seqlen_q=int(lengths[0, 0]) if b == 1 else 6, max_seqlen_k=capacity)
        if b != 1:
            options['layout_k'] = 'PA_BBND'
        if b != 1 or capacity != sizes[0]:
            options['seqused_k'] = lengths[:, 1]
    plan = torch.zeros(2176, dtype=torch.int32)
    batches = plan[16 : 16 + 8 * b].view(b, 8)
    capacity = options.get('max_seqlen_k')
    limit = 0 if capacity is None else capacity + 1
    row_limit = options.get('max_seqlen_q') or 0
    paged = options.get('layout_k') == 'PA_BBND'
    rows = int(lengths[0, 0])
    prefill = b == 1 and not paged and rows >= 8 and rows // 4 <= sizes[0] <= LEGACY_MAX_POOLS
    decode = paged and bool((lengths[:, 0] == 6).all())
    model = (options.get('num_heads_q', 16), options.get('topk', 2048), options.get('pool_size', 4))
    if model != (16, 2048, 4) or options.get('layout_q') == 'TND' or not (prefill or decode):
        plan[7], plan[8] = row_limit, limit
        return _general_golden(torch, plan, batches, lengths, options, parts)

    direct = decode and b not in (6, 7, 8) and (b != 16 or max(sizes) > LEGACY_MAX_POOLS)
    small = b == 8 and max(sizes) < 6144
    starts = lengths[:, 1] * 4 + lengths[:, 2] - lengths[:, 0]
    if prefill:
        start = int(starts[0])
        if start < 0 or not 0 <= int(lengths[0, 2]) < 4:
            plan[:14] = torch.tensor([FAST_VERSION, 2, 32, 1, 0, 0, 256, 0, 0, 0, 0, 0, 16, 256])
            return plan
        launches = _prefill_launches(torch, plan, rows, start)
        per_task = 1
        while len(launches) > 256 * per_task:
            per_task *= 2
        n, cores, tile = 0, 32, 8 * per_task
    elif small:
        n, cores, tile = 24, 24, 2
    else:
        n, cores, tile = (b if direct else 32), 32, 6
    total = int(lengths[:, 0].sum())
    plan[:14] = torch.tensor([FAST_VERSION, 0, cores, b, n, 0, 256, 0, 0, 0, total, 0, tile, 256])
    batches[:, 0] = torch.arange(b) * 6
    batches[:, 4:6] = lengths[:, :2]
    batches[:, 6] = starts
    batches[:, 7] = 1
    if small:
        plan[80 : 81 + cores] = torch.arange(cores + 1) * (n // cores)
    if prefill:
        plan[113:116] = torch.tensor([limit, 0x48595032, row_limit])
        # When skewed, cores with one extra launch share the shorter histories.
        full, extra = divmod(len(launches), cores)
        skew = extra and (extra >= cores // 2 or 4 * sizes[0] < 12 * rows)
        tasks = plan[128:].view(-1, 8)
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
            plan[81 + core] = n
        plan[4] = n
        return plan

    plan[15] = row_limit
    if direct:
        # No task table: the capacity follows all 256 possible batch records.
        plan[14], plan[2064] = 1, limit
        return plan
    base, cap = (144, 400) if b == 16 else (128, 113)
    plan[cap] = limit
    tasks = plan[base:].view(-1, 8)
    if small:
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


def sample(torch, torch_npu, *, batch=1, split=False, extended=False):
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
    return (16, 2048, 4), kw, golden(torch, x, options=kw)


CASE_PARAMETERS = (
    {},
    dict(batch=8),
    dict(batch=8, split=True),
    *(dict(batch=b, extended=True) for b in (1, 8, 16, 32)),
)
TOLERANCES = ((0, 0),)
