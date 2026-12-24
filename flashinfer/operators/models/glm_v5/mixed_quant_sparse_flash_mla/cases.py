"""Deterministic paged inputs and CPU references for the CSA specialization."""

# Different ORI and CMP lengths within a batch, including partial pages.
CASE_PARAMETERS = (
    {},
    {"batch": 20, "span": 6, "kv_length": 2305, "lse": True, "fp8_view": True},
    {"batch": 50, "span": 6, "kv_length": 1048573, "lse": True},
    {"batch": 2, "span": 135, "kv_length": 129, "lse": True, "scale": 0.03125},
    {"batch": 1, "span": 1025, "kv_length": 2049, "lse": True},
)
L2_LIMITS = {"bf16": 0.012, "fp64": 0.014}
TOLERANCES = ((0.006, 0.02), (0.0001, 0.0))


def make_inputs(torch, *, batch=1, span=6, kv_length=257, **_options):
    from .reference import pack_pages

    rng = torch.Generator().manual_seed(8801 + batch + span + kv_length)
    pages = 19
    width = (kv_length + 127) // 128
    tokens = batch * span
    q = (torch.randn(tokens, 64, 576, generator=rng) * 0.25).bfloat16()
    pools = []
    tables = []
    for _ in range(2):
        nope = torch.randn(pages, 128, 512, generator=rng).to(torch.float8_e4m3fn)
        rope = (torch.randn(pages, 128, 64, generator=rng) * 0.5).bfloat16()
        scales = torch.rand(pages, 128, 4, generator=rng) * 0.75 + 0.25
        pools.append(pack_pages(nope, rope, scales))
        # Nonmonotonic physical pages with shared pages across requests.
        tables.append(torch.randint(0, pages, (batch, width), generator=rng, dtype=torch.int32))
    ori_lengths = kv_length - torch.arange(batch, dtype=torch.int32) % 7
    cmp_lengths = kv_length - torch.arange(batch, dtype=torch.int32) % 11
    indices = torch.full((tokens, 2048), -1, dtype=torch.int32)
    for sequence, length in enumerate(cmp_lengths.tolist()):
        for row in range(span):
            end = max(0, length - span + row + 1)
            count = min(48, end)
            if count:
                indices[sequence * span + row, :count] = torch.randint(0, end, (count,), generator=rng)
    # Leave one whole request without valid ORI or CMP in the prefill tail case.
    if span == 135:
        tables[0][0, 0] = -1
        tables[1][0, 0] = -1
        ori_lengths[0] = 0
        cmp_lengths[0] = 0
    return q, *pools, *tables, indices, ori_lengths, cmp_lengths


def golden(torch, inputs, *, lse=False, scale=None, fp64=False, dense_fp32=False, cu_seqlens_q=None, rows=None):
    from . import reference

    q, ori, cmp, ori_table, cmp_table, indices, ori_lengths, cmp_lengths = inputs
    batch = len(ori_lengths)
    return reference.run(
        q,
        ori_kv=ori,
        cmp_kv=cmp,
        ori_block_table=ori_table,
        cmp_block_table=cmp_table,
        cmp_sparse_indices=indices,
        seqused_ori_kv=ori_lengths,
        seqused_cmp_kv=cmp_lengths,
        seqused_q=torch.full((batch,), len(q) // batch, dtype=torch.int32) if cu_seqlens_q is None else None,
        cu_seqlens_q=cu_seqlens_q,
        rows=rows,
        softmax_scale=scale,
        return_softmax_lse=lse,
        fp64=fp64,
        dense_fp32=dense_fp32,
    )


def device_inputs(torch, inputs, device, fp8_view=False):
    tensors = tuple(t.to(device) for t in inputs)
    if fp8_view:
        # Preserve the page's bytes even though the storage Tensor is typed E4M3.
        tensors = (
            tensors[0],
            tensors[1].view(torch.float8_e4m3fn),
            tensors[2],
            *tensors[3:5],
            tensors[5].unsqueeze(1),
            *tensors[6:],
        )
    return tensors


def sample(torch, _torch_npu, *, lse=False, scale=None, fp8_view=False, **configuration):
    inputs = make_inputs(torch, **configuration)
    options = {"return_softmax_lse": lse}
    if scale is not None:
        options["softmax_scale"] = scale
    return device_inputs(torch, inputs, "npu", fp8_view), options, golden(torch, inputs, lse=lse, scale=scale)
