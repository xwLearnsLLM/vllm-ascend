"""Ascend950 mixed quantized flash attention samples and CPU golden."""

from itertools import accumulate

from flashinfer.operators.attention.mixed_quant_flash_attn_metadata.cases import golden as metadata_golden
from flashinfer.operators.attention.mixed_quant_flash_attn_metadata.operator import KernelSplitMode


def sample(
    torch,
    torch_npu,
    *,
    dim=128,
    kv_layout="PA_BNBD",
    bn_split_mode=KernelSplitMode.BN1_S1_S2,
    scale_dtype="bf16",
    causal=False,
    strided=False,
    lse=True,
    page=128,
    q_lengths=(1, 3, 2),
    kv_lengths=None,
    used_q=None,
    heads=4,
    kv_heads=2,
    max_q=-1,
    max_kv=-1,
    metadata_builder=None,
):
    from ._cpu_golden import convert_cache, generate_data, golden

    device = torch.device("npu", torch.npu.current_device())
    if kv_lengths is None:
        kv_lengths = (page + 1, 1, 0)
    p = dict(
        dim=dim,
        heads=heads,
        kv_heads=kv_heads,
        page=page,
        scale_dtype=scale_dtype,
        q_lengths=q_lengths,
        kv_lengths=kv_lengths,
        used_q=used_q,
        lse=lse,
        bn_split_mode=bn_split_mode,
        max_q=max_q,
        mask_mode=3 if causal else 0,
        softmax_scale=dim**-0.5,
        seed=421,
    )
    data = generate_data(p)

    def to_nd(tensor):
        return tensor.reshape(-1).to(device).reshape(tensor.shape)

    def cache(name, *, scale):
        tensor = to_nd(convert_cache(data[name], kv_layout, scale=scale))
        if strided:
            pages, *inner = tensor.shape
            if kv_layout == "PA_BBND":
                shape = (2 * pages, *inner)
                view = torch.empty(tensor.numel() * 2, dtype=tensor.dtype, device=device).reshape(shape)[1::2]
            else:
                cache_heads, *inner = inner
                shape = (2 * cache_heads, 2 * pages, *inner)
                backing = torch.empty(tensor.numel() * 4, dtype=tensor.dtype, device=device).reshape(shape)
                view = backing[1::2, 1::2].transpose(0, 1)
            view.copy_(tensor)
            tensor = view
        if not scale:
            return tensor.view(torch.float4_e2m1fn_x2)
        return tensor.view(torch.float8_e8m0fnu) if scale_dtype == "e8m0" else tensor

    args = (
        to_nd(data["q"]),
        cache("k", scale=False),
        cache("v", scale=False),
        cache("k_scale", scale=True),
        cache("v_scale", scale=True),
    )
    lengths = dict(
        cu_seqlens_q=torch.tensor(tuple(accumulate(q_lengths, initial=0)), dtype=torch.int32, device=device),
        seqused_kv=torch.tensor(kv_lengths, dtype=torch.int32, device=device),
    )
    if used_q is not None:
        lengths["seqused_q"] = torch.tensor(used_q, dtype=torch.int32, device=device)
    options = dict(layout_kv=kv_layout, mask_mode=p["mask_mode"], max_seqlen_q=max_q, max_seqlen_kv=max_kv)
    if metadata_builder is None:
        props = torch_npu.npu.get_device_properties(device.index)
        schedule = metadata_golden(
            torch,
            dim=dim,
            heads=heads,
            kv_heads=kv_heads,
            bn_split_mode=bn_split_mode,
            q_lengths=q_lengths,
            kv_lengths=kv_lengths,
            used_q=used_q,
            mask_mode=p["mask_mode"],
            aic=props.cube_core_num,
            aiv=props.vector_core_num,
            max_q=max_q,
        )
        metadata = to_nd(schedule)
    else:
        metadata = metadata_builder(
            heads, kv_heads, dim, **lengths, **options, bn_split_mode=bn_split_mode, backend="ascendc"
        )
        schedule = metadata.cpu()
    options.update(
        lengths,
        metadata=metadata,
        block_table=to_nd(data["block_table"]),
        softmax_scale=p["softmax_scale"],
        return_softmax_lse=lse,
    )
    if causal:
        options["attn_mask"] = torch.ones((2048, 2048), dtype=torch.int8, device=device).triu_(1)
    return args, options, golden(data, p, schedule)


CASE_PARAMETERS = (
    dict(page=64, causal=True, used_q=(1, 2, 2)),
    dict(page=128, strided=True, used_q=(1, 2, 2)),
    dict(page=256, used_q=(1, 2, 2)),
    dict(page=512, causal=True, lse=False, used_q=(1, 2, 2)),
    dict(
        dim=128,
        kv_layout="PA_BNBD",
        scale_dtype="bf16",
        bn_split_mode=KernelSplitMode.BN1_S1_S2,
        causal=True,
        heads=8,
        kv_heads=1,
        page=128,
        q_lengths=(1, 1),
        kv_lengths=(64, 4096),
        strided=True,
    ),
    dict(
        dim=128,
        kv_layout="PA_BNBD",
        scale_dtype="e8m0",
        bn_split_mode=KernelSplitMode.BN2_S1G_S2,
        causal=True,
        heads=8,
        kv_heads=2,
        page=256,
        q_lengths=(3, 17),
        kv_lengths=(256, 257),
        strided=True,
    ),
    dict(
        dim=128,
        kv_layout="PA_BBND",
        scale_dtype="bf16",
        bn_split_mode=KernelSplitMode.BN2_S1G_S2,
        causal=True,
        heads=16,
        kv_heads=2,
        page=512,
        q_lengths=(33, 65),
        kv_lengths=(511, 512),
        strided=True,
    ),
    dict(
        dim=128,
        kv_layout="PA_BBND",
        scale_dtype="e8m0",
        bn_split_mode=KernelSplitMode.BN1_S1_S2,
        causal=True,
        heads=4,
        kv_heads=1,
        page=128,
        q_lengths=(1000, 257),
        kv_lengths=(1024, 1025),
        strided=True,
    ),
    dict(
        dim=128,
        kv_layout="PA_NZ",
        scale_dtype="bf16",
        bn_split_mode=KernelSplitMode.BN1_S1_S2,
        causal=True,
        heads=32,
        kv_heads=4,
        page=256,
        q_lengths=(7, 63),
        kv_lengths=(255, 1024),
        strided=True,
    ),
    dict(
        dim=128,
        kv_layout="PA_NZ",
        scale_dtype="e8m0",
        bn_split_mode=KernelSplitMode.BN2_S1G_S2,
        causal=True,
        heads=64,
        kv_heads=4,
        page=512,
        q_lengths=(15, 31),
        kv_lengths=(513, 128),
        strided=True,
    ),
    dict(
        dim=256,
        kv_layout="PA_BNBD",
        scale_dtype="bf16",
        bn_split_mode=KernelSplitMode.BN2_S1G_S2,
        causal=True,
        heads=4,
        kv_heads=1,
        page=256,
        q_lengths=(512, 129),
        kv_lengths=(2048, 1023),
        strided=True,
    ),
    dict(
        dim=256,
        kv_layout="PA_BNBD",
        scale_dtype="e8m0",
        bn_split_mode=KernelSplitMode.BN1_S1_S2,
        causal=True,
        heads=32,
        kv_heads=4,
        page=512,
        q_lengths=(9, 127),
        kv_lengths=(1536, 513),
        strided=True,
    ),
    dict(
        dim=256,
        kv_layout="PA_BBND",
        scale_dtype="bf16",
        bn_split_mode=KernelSplitMode.BN1_S1_S2,
        causal=True,
        heads=64,
        kv_heads=4,
        page=128,
        q_lengths=(5, 29),
        kv_lengths=(128, 257),
        strided=True,
    ),
    dict(
        dim=256,
        kv_layout="PA_BBND",
        scale_dtype="e8m0",
        bn_split_mode=KernelSplitMode.BN2_S1G_S2,
        causal=True,
        heads=8,
        kv_heads=1,
        page=256,
        q_lengths=(768, 257),
        kv_lengths=(1025, 513),
        strided=True,
    ),
    dict(
        dim=256,
        kv_layout="PA_NZ",
        scale_dtype="bf16",
        bn_split_mode=KernelSplitMode.BN2_S1G_S2,
        causal=True,
        heads=8,
        kv_heads=2,
        page=512,
        q_lengths=(191, 96),
        kv_lengths=(1537, 2048),
        strided=True,
    ),
    dict(
        dim=256,
        kv_layout="PA_NZ",
        scale_dtype="e8m0",
        bn_split_mode=KernelSplitMode.BN1_S1_S2,
        causal=True,
        heads=16,
        kv_heads=2,
        page=128,
        q_lengths=(255, 32),
        kv_lengths=(2305, 127),
        strided=True,
    ),
    dict(
        dim=256,
        scale_dtype="e8m0",
        kv_layout="PA_BBND",
        heads=40,
        kv_heads=1,
        causal=True,
        bn_split_mode=KernelSplitMode.BN2_S1G_S2,
        page=256,
        q_lengths=(9,),
        kv_lengths=(2,),
    ),
    dict(dim=128, scale_dtype="e8m0", kv_layout="PA_BBND", page=512, q_lengths=(1,), kv_lengths=(8193,)),
    dict(
        dim=256,
        scale_dtype="e8m0",
        kv_layout="PA_NZ",
        causal=True,
        bn_split_mode=KernelSplitMode.BN2_S1G_S2,
        heads=6,
        kv_heads=2,
        page=128,
        q_lengths=(1,),
        kv_lengths=(4097,),
    ),
    dict(
        dim=256,
        scale_dtype="e8m0",
        kv_layout="PA_NZ",
        causal=True,
        bn_split_mode=KernelSplitMode.BN2_S1G_S2,
        heads=8,
        kv_heads=4,
        page=512,
        q_lengths=(17, 17),
        kv_lengths=(65536, 65537),
    ),
    dict(
        dim=256, q_lengths=(2, 0, 2), kv_lengths=(0, 0, 0), bn_split_mode=KernelSplitMode.BN1_S1_S2, kv_layout="PA_BBND"
    ),
    dict(
        dim=256,
        scale_dtype="e8m0",
        kv_layout="PA_BNBD",
        bn_split_mode=KernelSplitMode.BN1_S1_S2,
        max_q=8,
        max_kv=1024,
        q_lengths=(5, 1),
        kv_lengths=(641, 513),
        used_q=(4, 0),
        page=256,
        lse=False,
    ),
    dict(dim=256, page=64, heads=256, kv_heads=4, q_lengths=(2,), kv_lengths=(128,)),
    dict(dim=128, scale_dtype="e8m0", q_lengths=(3, 0, 2), used_q=(0, 0, 0), kv_lengths=(1, 129, 1)),
)
TOLERANCES = ((1e-4, 0.0078125), (2.5e-5, 0.005))
