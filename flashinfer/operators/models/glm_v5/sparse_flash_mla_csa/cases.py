"""Full-output analytic oracle for an all-zero attention score matrix."""

CASE_PARAMETERS = ({},)
TOLERANCES = ((0.004, 0.01), (0.001, 0.001))


def sample(torch, torch_npu):
    n = 16384

    def tensor(shape, value=0, dtype=torch.bfloat16):
        return torch_npu.npu_format_cast(torch.full(shape, value, dtype=dtype, device="npu"), 2)

    q = tensor((1, n, 64, 512))
    ori, cmp = (tensor((1, n, 1, 512), value) for value in (1, -1))
    qr, kr, cr = (tensor((1, n, h, 64)) for h in (64, 1, 1))
    visible = torch.arange(1, n + 1, dtype=torch.int32)
    counts = visible.clamp_max(2048)
    counts[2048] = 129
    indices = torch.arange(2048, dtype=torch.int32).expand(1, n, 1, 2048).contiguous()
    lens = counts.view(1, n, 1)
    ori_count = visible.clamp_max(128)
    expected = ((ori_count - counts) / (ori_count + counts)).bfloat16()
    expected = expected.view(1, n, 1, 1).expand(q.shape)
    return (
        (q, ori, cmp, torch_npu.npu_format_cast(indices.npu(), 2), lens.npu(), qr, kr, cr),
        {},
        (expected, torch.empty(0, dtype=torch.float32)),
    )
