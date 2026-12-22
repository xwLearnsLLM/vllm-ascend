"""Pure-Python golden and public samples for C4A4 metadata."""

from itertools import accumulate

from ._cpu_golden import forward_metadata


def golden(
    torch,
    *,
    dim,
    heads,
    kv_heads,
    q_lengths,
    kv_lengths,
    used_q,
    qscale_layout,
    mask_mode,
    aic,
    aiv,
    layout_q="TND",
    max_seqlen_q=-1,
):
    forward = forward_metadata(
        dim=dim,
        heads=heads,
        kv_heads=kv_heads,
        q_lengths=q_lengths,
        kv_lengths=kv_lengths,
        used_q=used_q,
        qscale_layout=qscale_layout,
        mask_mode=mask_mode,
        aic=aic,
        aiv=aiv,
        layout_q=layout_q,
        max_seqlen_q=max_seqlen_q,
    )
    elements = 16 * (1 + 108 * len(q_lengths) * heads)
    capacity = (elements + 4095) // 4096 * 4096
    metadata = torch.zeros((1, capacity), dtype=torch.int32)
    metadata[0, : len(forward)] = torch.tensor(forward, dtype=torch.int32)
    return metadata


def _sample_c4a4(
    torch,
    torch_npu,
    *,
    dim,
    q_lengths,
    kv_lengths,
    heads=1,
    kv_heads=1,
    used_q=None,
    layout_q="TND",
    qscale_layout=None,
    kv_layout="PA_BBND",
    mask_mode=0,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
):
    device = torch.device("npu", torch.npu.current_device())
    props = torch.npu.get_device_properties(device.index)
    resolved_qscale = layout_q if qscale_layout is None else qscale_layout
    expected = golden(
        torch,
        dim=dim,
        heads=heads,
        kv_heads=kv_heads,
        q_lengths=q_lengths,
        kv_lengths=kv_lengths,
        used_q=used_q,
        qscale_layout=resolved_qscale,
        mask_mode=mask_mode,
        aic=props.cube_core_num,
        aiv=props.vector_core_num,
        layout_q=layout_q,
        max_seqlen_q=max_seqlen_q,
    )
    options = dict(
        layout_q=layout_q,
        layout_q_descale=resolved_qscale,
        layout_kv=kv_layout,
        layout_out=layout_q,
        mask_mode=mask_mode,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_kv,
    )
    if layout_q == "TND":
        options["cu_seqlens_q"] = torch.tensor((0, *accumulate(q_lengths)), dtype=torch.int32, device=device)
    else:
        options["batch_size"] = len(q_lengths)
    if used_q is not None:
        options["seqused_q"] = torch.tensor(used_q, dtype=torch.int32, device=device)
    elif layout_q != "TND" and max_seqlen_q < 0:
        options["seqused_q"] = torch.tensor(q_lengths, dtype=torch.int32, device=device)
    if kv_layout == "TND":
        options["cu_seqlens_kv"] = torch.tensor((0, *accumulate(kv_lengths)), dtype=torch.int32, device=device)
    elif kv_layout.startswith("PA_") or max_seqlen_kv < 0:
        options["seqused_kv"] = torch.tensor(kv_lengths, dtype=torch.int32, device=device)
    return (heads, kv_heads, dim), options, expected


def comparison_mask(output_index, reference):
    import torch

    if reference.shape[0] == 2:
        from ._int8_cases import comparison_mask as int8_comparison_mask

        return int8_comparison_mask(output_index, reference)
    sections = int(reference[0, 0])
    aic, aiv = reference[0, 4:6].tolist()
    initialized = 16 * (1 + sections * (aic + aiv))
    assert sections > 0 and aic > 0 and aiv > 0 and initialized <= reference.shape[1]
    mask = torch.zeros_like(reference, dtype=torch.bool)
    mask[0, :initialized] = True
    return mask


CASE_PARAMETERS = (
    dict(dim=128, q_lengths=(1,), kv_lengths=(1,)),
    dict(dim=256, q_lengths=(1,), kv_lengths=(1,)),
    dict(dim=128, heads=2, q_lengths=(3, 3), kv_lengths=(7, 7)),
    dict(dim=256, heads=4, kv_heads=2, q_lengths=(2, 2), kv_lengths=(7, 7), qscale_layout="N2TGD", kv_layout="PA_BNBD"),
    dict(dim=128, heads=4, kv_heads=2, q_lengths=(2,), kv_lengths=(4,), qscale_layout="N2TGD", kv_layout="PA_NZ"),
    dict(dim=256, q_lengths=(256,), used_q=(128,), kv_lengths=(9,), kv_layout="PA_BNBD"),
    dict(dim=128, q_lengths=(4,), kv_lengths=(2,), kv_layout="PA_NZ", mask_mode=3),
    dict(dim=256, heads=2, q_lengths=(2, 0, 2), kv_lengths=(7, 7, 7), kv_layout="PA_BNBD"),
    dict(dim=128, heads=4, kv_heads=2, q_lengths=(2, 2), kv_lengths=(0, 0), qscale_layout="N2TGD", kv_layout="PA_NZ"),
    dict(dim=128, q_lengths=(256,), kv_lengths=(129,)),
    dict(dim=128, heads=4, q_lengths=(17,), kv_lengths=(257,)),
    dict(dim=256, heads=8, q_lengths=(1, 1), kv_lengths=(5, 5), qscale_layout="N2TGD", kv_layout="PA_NZ"),
    dict(dim=128, heads=32, kv_heads=4, q_lengths=(17, 33), kv_lengths=(257, 513), kv_layout="PA_BNBD"),
    dict(dim=256, heads=32, kv_heads=2, q_lengths=(3,), kv_lengths=(4096,), kv_layout="PA_NZ"),
    dict(
        dim=256,
        heads=8,
        kv_heads=4,
        q_lengths=(129, 145, 514, 130),
        kv_lengths=(65536, 65536, 65536, 65536),
        kv_layout="PA_NZ",
    ),
)
TOLERANCES = ((0, 0),)


def parameters_for(kernel_id):
    from flashinfer.runtime.targets import ARCH22_SOCS
    from . import _int8_cases

    if kernel_id.rsplit("/", 1)[-1] in ARCH22_SOCS:
        return tuple(dict(case, quant_mode=12) for case in _int8_cases.CASE_PARAMETERS)
    return CASE_PARAMETERS


def sample(torch, torch_npu, *, quant_mode=5, **configuration):
    if quant_mode == 12:
        from ._int8_cases import sample as sample_int8

        return sample_int8(torch, torch_npu, **configuration)
    return _sample_c4a4(torch, torch_npu, **configuration)
