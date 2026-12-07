"""CPU reference for the initialized fields of the V6 metadata header."""

from itertools import accumulate

CASE_PARAMETERS = (
    dict(dim=256, q_lengths=(1,), kv_lengths=(513,)),
    dict(dim=128, q_lengths=(1, 33), kv_lengths=(511, 577), layout="PA_BNBD", mask=3),
    dict(dim=256, q_lengths=(31, 32), kv_lengths=(137, 641), layout="PA_BBND"),
)
TOLERANCES = ((0, 0),)


def sample(torch, torch_npu, *, dim, q_lengths, kv_lengths, layout="PA_NZ", mask=0):
    device = torch.device("npu", torch.npu.current_device())
    cu_q = torch.tensor((0, *accumulate(q_lengths)), dtype=torch.int32, device=device)
    used_kv = torch.tensor(kv_lengths, dtype=torch.int32, device=device)
    q_max, kv_max = max(q_lengths), max(kv_lengths)
    result = torch.zeros((2, 4096), dtype=torch.int32)
    result[0, :11] = torch.tensor(
        (
            0x51464136,
            6,
            12,
            mask,
            ("PA_BBND", "PA_BNBD", "PA_NZ").index(layout),
            len(q_lengths),
            4,
            2,
            dim,
            q_max,
            kv_max,
        ),
        dtype=torch.int32,
    )
    result[0, 15:17] = torch.tensor((q_max, kv_max), dtype=torch.int32)
    return (
        (4, 2, dim, cu_q, used_kv),
        dict(
            quant_mode=12,
            layout_kv=layout,
            mask_mode=mask,
            max_seqlen_q=q_max,
            max_seqlen_kv=kv_max,
        ),
        result,
    )


def comparison_mask(_output_index, reference):
    import torch

    valid = reference.new_zeros(reference.shape, dtype=torch.bool)
    valid[0, :11] = True
    valid[0, 15:17] = True
    return valid
