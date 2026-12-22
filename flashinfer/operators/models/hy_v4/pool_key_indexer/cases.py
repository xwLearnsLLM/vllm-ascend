def round_key(torch, x):
    # CAST_ROUND: nearest, midpoint away from zero (not torch BF16 RNE).
    bits = x.contiguous().view(torch.int32)
    return ((bits + 0x8000) & -65536).view(torch.float32)


def fast_scores(torch, dots, weights, query_scale, key_scale):
    effective = weights * query_scale
    total = torch.zeros_like(dots[:, 0])
    for h in range(dots.shape[1]):
        total.addcmul_(dots[:, h].relu(), effective[:, h, None])
    return round_key(torch, total * key_scale.flatten())


def golden(torch, q, k, w, tail, qs, ks, lengths=None, table=None, *, row_ids=None):
    # Sample long prefills without changing the right alignment of the original query.
    full_rows = q.shape[1]
    if row_ids is not None:
        q, w, qs = (x.index_select(1, row_ids) for x in (q, w, qs))
    outputs = []
    for b in range(len(q)):
        if table is not None:
            g = int(lengths[b])
            keys = k.float()[table[b].long()].reshape(-1, 128)[:g]
            scales = ks[table[b].long()].reshape(-1, 1)[:g]
        else:
            keys, scales = k[b, :, 0].float(), ks[b]
        rows = q.shape[1]
        start = 4 * len(keys) + int(tail[b]) - full_rows
        result = torch.full((rows, 2048), -1, dtype=torch.int32)
        for a in range(0, rows, 32):
            dots = q[b, a : a + 32].float() @ keys.T
            score = fast_scores(torch, dots, w[b, a : a + 32], qs[b, a : a + 32], scales)
            for j, scores in enumerate(score):
                row = a + j if row_ids is None else int(row_ids[a + j])
                h, r = divmod(start + row, 4)
                pools = scores[:h].argsort(descending=True, stable=True)[:511]
                n = 4 * len(pools)
                result[a + j, :n] = (4 * pools[:, None] + torch.arange(4)).flatten()
                result[a + j, n : n + r + 1] = 4 * h + torch.arange(r + 1)
        outputs.append(result)
    return torch.stack(outputs), torch.empty(0)


def sample(torch, torch_npu, *, pa=True, sign=1):
    import flashinfer

    b, s = (8, 6) if pa else (1, 4096)
    shape = (264, 16, 1) if pa else (1, 2048, 1)
    q = torch.ones(b, s, 16, 128).to(torch.float8_e4m3fn)
    k = torch.ones(*shape, 128).to(torch.float8_e4m3fn)
    w = torch.full((b, s, 16), float(sign))
    qs = torch.ones_like(w)
    ks = torch.arange(1, k.numel() // 128 + 1, dtype=torch.float32).reshape(shape)
    tail = torch.arange(b) % 4
    lengths = torch.tensor([513, 510, 511, 512, 513, 2, 3, 528]) if pa else None
    table = torch.arange(263, -1, -1, dtype=torch.int32).reshape(8, 33) if pa else None
    expected = golden(torch, q, k, w, tail, qs, ks, lengths, table)
    kwargs = dict(block_table=table.npu()) if pa else {}
    tail = tail.npu()
    kwargs['metadata'] = flashinfer.hy_v4.pool_key_indexer_metadata(
        16,
        2048,
        4,
        max_seqlen_q=s,
        max_seqlen_k=528 if pa else 2048,
        layout_k='PA_BBND' if pa else 'BSND',
        seqused_k=lengths.npu() if pa else None,
        pool_tail_k=tail,
    )
    return (q.npu(), k.npu(), w.npu(), qs.npu(), ks.npu(), 2048, 4), kwargs, expected


CASE_PARAMETERS = ({}, dict(sign=-1), dict(sign=0), dict(pa=False))
TOLERANCES = ((0, 0), (0, 0))


def canonicalize_output(index, actual, reference):
    if index != 0:
        return actual, reference
    assert actual.dtype == reference.dtype
    assert (actual.eq(-1) == reference.eq(-1)).all(), 'incorrect padding positions'

    # The reference appends the current prefix after complete 4-token pools.
    def grouped(x):
        return x.reshape(-1, x.shape[-1])

    a, r = grouped(actual), grouped(reference)
    for line, expected in zip(a, r, strict=True):
        valid = int((expected != -1).sum())
        past = max(0, (valid - 1) // 4 * 4)
        assert line[past:].equal(expected[past:]), 'incorrect current prefix'
        pools = line[:past].reshape(-1, 4)
        assert (pools[:, 0] % 4 == 0).all() and (pools.diff(dim=1) == 1).all(), 'invalid pool order'
        assert pools[:, 0].sort().values.equal(expected[:past:4].sort().values), 'incorrect pool membership'
    # Equality was checked above. Return one representative per aligned pool
    # for the framework's numerical comparison, including all padding groups.
    return a[:, ::4].sort(dim=-1).values, r[:, ::4].sort(dim=-1).values
