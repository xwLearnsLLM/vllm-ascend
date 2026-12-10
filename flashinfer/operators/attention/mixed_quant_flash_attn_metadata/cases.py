"""mixed quantized flash attention AICPU metadata samples and CPU reference."""

from itertools import accumulate

from flashinfer.operators.attention.mixed_quant_flash_attn.operator import schedule_capacity

from ._cpu_golden import forward_metadata, schedule_words
from .operator import KernelSplitMode


def golden(
    torch,
    *,
    dim,
    q_lengths,
    kv_lengths,
    aic,
    aiv,
    heads=4,
    kv_heads=2,
    used_q=None,
    bn_split_mode=KernelSplitMode.BN2_S1G_S2,
    mask_mode=0,
    max_q=-1,
):
    words = forward_metadata(
        dim=dim,
        heads=heads,
        kv_heads=kv_heads,
        q_lengths=q_lengths,
        kv_lengths=kv_lengths,
        used_q=used_q,
        bn_split_mode=bn_split_mode,
        mask_mode=mask_mode,
        aic=aic,
        aiv=aiv,
        max_q=max_q,
    )
    metadata = torch.zeros((1, schedule_capacity(len(q_lengths), heads)), dtype=torch.int32)
    if len(words) > metadata.shape[1]:
        raise ValueError("golden schedule exceeds metadata capacity")
    metadata[0, : len(words)] = torch.tensor(words, dtype=torch.int32)
    return metadata


def sample(
    torch,
    torch_npu,
    *,
    dim=128,
    q_lengths,
    kv_lengths,
    heads=4,
    kv_heads=2,
    used_q=None,
    bn_split_mode=None,
    kv_layout="PA_BNBD",
    mask_mode=0,
    max_q=-1,
    max_kv=-1,
):
    device = torch.device("npu", torch.npu.current_device())
    props = torch_npu.npu.get_device_properties(device.index)
    split = {} if bn_split_mode is None else {"bn_split_mode": bn_split_mode}
    expected = golden(
        torch,
        dim=dim,
        q_lengths=q_lengths,
        kv_lengths=kv_lengths,
        heads=heads,
        kv_heads=kv_heads,
        used_q=used_q,
        mask_mode=mask_mode,
        max_q=max_q,
        aic=props.cube_core_num,
        aiv=props.vector_core_num,
        **split,
    )
    options = dict(
        mask_mode=mask_mode,
        layout_kv=kv_layout,
        max_seqlen_q=max_q,
        max_seqlen_kv=max_kv,
        **split,
    )
    if used_q is not None:
        options["seqused_q"] = torch.tensor(used_q, device=device, dtype=torch.int32)
    cu_q = torch.tensor(tuple(accumulate(q_lengths, initial=0)), device=device, dtype=torch.int32)
    used_kv = torch.tensor(kv_lengths, device=device, dtype=torch.int32)
    return (heads, kv_heads, dim, cu_q, used_kv), options, expected


def comparison_mask(_output_index, reference):
    """Compare the initialized prefix, including inactive cores and padding."""
    import torch

    mask = torch.zeros_like(reference, dtype=torch.bool)
    mask[0, : schedule_words(reference[0].tolist())] = True
    return mask


CASE_PARAMETERS = (
    dict(q_lengths=(1,), kv_lengths=(1,), max_q=1, max_kv=1, bn_split_mode=KernelSplitMode.BN1_S1_S2),
    dict(dim=256, q_lengths=(1,), kv_lengths=(257,), kv_layout="PA_NZ", bn_split_mode=KernelSplitMode.BN1_S1_S2),
    dict(
        q_lengths=(1, 4, 2),
        kv_lengths=(257, 129, 0),
        used_q=(1, 3, 0),
        mask_mode=3,
        bn_split_mode=KernelSplitMode.BN1_S1_S2,
    ),
    dict(
        dim=256,
        q_lengths=(4, 0, 5),
        kv_lengths=(11, 33, 1),
        mask_mode=3,
        kv_layout="PA_BBND",
        bn_split_mode=KernelSplitMode.BN1_S1_S2,
    ),
    dict(q_lengths=(2, 2), kv_lengths=(0, 0), bn_split_mode=KernelSplitMode.BN2_S1G_S2),
    dict(q_lengths=(3, 0, 2), used_q=(0, 0, 0), kv_lengths=(1, 129, 1), bn_split_mode=KernelSplitMode.BN1_S1_S2),
    dict(
        dim=256,
        q_lengths=(5, 1),
        kv_lengths=(641, 513),
        used_q=(4, 1),
        max_q=8,
        max_kv=1024,
        bn_split_mode=KernelSplitMode.BN2_S1G_S2,
        mask_mode=3,
        kv_layout="PA_NZ",
    ),
    dict(q_lengths=(17, 33), kv_lengths=(513, 1025), heads=12, kv_heads=4),
    dict(q_lengths=(9,), kv_lengths=(2,), heads=40, kv_heads=1, bn_split_mode=KernelSplitMode.BN2_S1G_S2, mask_mode=3),
    dict(q_lengths=(1,), kv_lengths=(8193,), kv_layout="PA_BBND", bn_split_mode=KernelSplitMode.BN1_S1_S2),
    dict(
        dim=256,
        q_lengths=(1,),
        kv_lengths=(4097,),
        heads=6,
        kv_heads=2,
        bn_split_mode=KernelSplitMode.BN2_S1G_S2,
        mask_mode=3,
    ),
    dict(
        dim=256,
        q_lengths=(17, 17),
        kv_lengths=(65536, 65537),
        heads=8,
        kv_heads=4,
        bn_split_mode=KernelSplitMode.BN2_S1G_S2,
        mask_mode=3,
        kv_layout="PA_NZ",
    ),
    dict(
        dim=256,
        q_lengths=(129, 145),
        kv_lengths=(65536, 65537),
        heads=8,
        kv_heads=4,
        mask_mode=3,
        bn_split_mode=KernelSplitMode.BN1_S1_S2,
    ),
    dict(
        q_lengths=(9, 35),
        kv_lengths=(8193, 65),
        heads=8,
        kv_heads=1,
        mask_mode=0,
        bn_split_mode=KernelSplitMode.BN2_S1G_S2,
        kv_layout="PA_BBND",
    ),
    dict(dim=256, q_lengths=(2,), kv_lengths=(128,), heads=256, kv_heads=4, bn_split_mode=KernelSplitMode.BN1_S1_S2),
)
TOLERANCES = ((0, 0),)
