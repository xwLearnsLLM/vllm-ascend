# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Independent GLM V5 attention reference with non-contiguous physical page order."""


def golden(torch, query, kv, ids, scale, query_rope, key_rope, table):
    output = torch.zeros_like(query)
    for batch, rows in enumerate(ids[:, :, 0]):
        for row, positions in enumerate(rows):
            valid = positions[positions >= 0].long()
            if not valid.numel():
                continue
            pages, offsets = table[batch, valid // 128].long(), valid % 128
            latent = kv[pages, offsets, 0].double()
            rope = key_rope[pages, offsets, 0].double()
            scores = query[batch, row].double() @ latent.T + query_rope[batch, row].double() @ rope.T
            output[batch, row] = torch.softmax(scores * scale, dim=-1) @ latent
    return output, torch.empty(0), torch.empty(0)


def sample(torch, torch_npu, *, count=2048):
    rng = torch.Generator().manual_seed(5416)

    def random(shape):
        return (torch.randn(shape, generator=rng) * 0.2).bfloat16()

    def device(tensor):
        return torch_npu.npu_format_cast(tensor.npu(), 2)

    query = random((2, 8, 64, 512))
    query_rope = random((2, 8, 64, 64))
    kv = random((34, 128, 1, 512))
    key_rope = random((34, 128, 1, 64))
    table = torch.randperm(34, generator=rng, dtype=torch.int32).view(2, 17)
    lengths = torch.tensor([2176, 133], dtype=torch.int32)
    ids = torch.full((2, 8, 1, 2048), -1, dtype=torch.int32)
    for b, length in enumerate(lengths.tolist()):
        for row in range(8):
            visible = length - 8 + row + 1
            chosen = torch.randperm(visible, generator=rng, dtype=torch.int32)[:count]
            ids[b, row, 0, : len(chosen)] = chosen
    scale = 1 / 24
    expected = golden(torch, query, kv, ids, scale, query_rope, key_rope, table)
    shared = device(kv)
    return (
        (device(query), shared, shared, device(ids), scale),
        dict(
            block_table=device(table),
            actual_seq_lengths_kv=device(lengths),
            layout_kv="PA_BSND",
            query_rope=device(query_rope),
            key_rope=device(key_rope),
        ),
        expected,
    )


CASE_PARAMETERS = (dict(count=2048), dict(count=0))
TOLERANCES = ((0.006, 0.03), (0.0, 0.0), (0.0, 0.0))
