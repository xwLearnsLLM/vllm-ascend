"""Compare both outputs with an independent CPU projection on raw FP4 nibbles."""

CASE_PARAMETERS = tuple(
    dict(m=m, e=e, group_list_type=kind)
    for e, m in (
        (14, 1),
        (14, 256),
        (14, 1345),
        (14, 2048),
        (14, 3585),
        (14, 4096),
        (28, 1),
        (28, 28),
        (28, 2689),
        (28, 4096),
    )
    for kind in (0, 1)
)
TOLERANCES = ((0.0, 0.0), (0.0, 0.0))


def golden(torch, x, x_scale, packed, weight_scale, counts):
    # The sample has two active K columns in different MX blocks and nibbles.
    columns = x.float().abs().amax(dim=0).nonzero().flatten()
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
    rows = []
    offset = 0
    for expert, count in enumerate(counts):
        if count:
            codes = (packed[expert, :, columns // 2] >> (4 * (columns % 2))) & 15
            weights = levels[codes.long()] * weight_scale[expert].float()[:, columns // 32]
            activations = (
                x[offset : offset + count].float()[:, columns]
                * x_scale[offset : offset + count].float()[:, columns // 32]
            )
            gate, up = (activations @ weights.T).bfloat16().float().chunk(2, dim=1)
            # SiTU = 100 * sigmoid(gate) * tanh(gate/4) * tanh(up/25).
            # Keep the device's single FP32 division before BF16 rounding.
            # Rounding each factor separately can cross a BF16 midpoint.
            sig_exp = (-gate.abs()).exp()
            gate_exp = (-0.5 * gate.abs()).exp()
            up_exp = (-0.08 * up.abs()).exp()
            gate_num = (1 - gate_exp) * torch.where(gate >= 0, 1.0, -sig_exp)
            up_num = (1 - up_exp) * up.sign()
            denominator = (1 + gate_exp) * (1 + sig_exp) * (1 + up_exp)
            rows.append((gate_num * up_num * 100 / denominator).bfloat16().float())
        offset += count
    values = torch.cat(rows).reshape(x.shape[0], -1, 32)
    peaks = values.abs().amax(dim=-1)
    exponent = (peaks.log2().floor() - 8).clamp(-127, 127)
    scale = exponent.exp2()
    quantized = (values / scale.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return quantized.reshape(-1, 3072), (exponent + 127).byte().reshape(-1, 48, 2).view(torch.float8_e8m0fnu)


def sample(torch, torch_npu, *, m, e, group_list_type):
    rng = torch.Generator().manual_seed(2026 + m)
    # Distinct expert/channel/block values expose wrong expert offsets, swapped
    # projections, half-tile packing and applying an MX scale after reduction.
    x = torch.zeros(m, 3584)
    x[:, 31] = torch.randint(1, 5, (m,), generator=rng)
    x[:, 96] = torch.randint(-3, 0, (m,), generator=rng)
    x = x.to(torch.float8_e4m3fn)
    xs = torch.randint(124, 128, (m, 112), generator=rng, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    packed = torch.randint(0, 256, (e, 6144, 1792), generator=rng, dtype=torch.uint8)
    ws = torch.randint(124, 128, (e, 6144, 112), generator=rng, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    counts = [m // e + (i < m % e) for i in range(e)]
    counts[-1] += counts[0]
    counts[0] = 0
    expected = golden(torch, x, xs, packed, ws, counts)
    groups = torch.tensor(counts, dtype=torch.int64)
    if group_list_type == 0:
        groups = groups.cumsum(0)
    return (
        (
            x.npu(),
            packed.npu().view(torch.float4_e2m1fn_x2),
            ws.view(torch.uint8).reshape(e, 6144, 56, 2).npu(),
            xs.view(torch.uint8).reshape(m, 56, 2).npu(),
            groups.npu(),
        ),
        dict(group_list_type=group_list_type),
        expected,
    )
