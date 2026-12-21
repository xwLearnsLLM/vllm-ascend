"""Independent CPU golden for the routed and shared expert branches."""


def _routed_reference(torch, normalized, down_coefficients):
    """Evaluate the sparse A8W4 matrices directly, using signed INT4 coefficients."""
    row_scale = normalized.float().abs().amax(dim=-1) / 127
    scale = torch.where(row_scale > 0, row_scale, 1)
    gate = (normalized[:, 0].float() / scale).round() * row_scale * (3 / 8)
    up = (normalized[:, 1].float() / scale).round() * row_scale * (-2 / 8)
    hidden = torch.nn.functional.silu(gate) * up
    # There is only one nonzero hidden channel, so dynamic INT8 quantization
    # maps its nonzero magnitude to 127 and dequantizes to the same value.
    expert_values = (hidden[:, None] * down_coefficients.float() / 4).to(torch.bfloat16)
    return expert_values.float().mean(dim=-1).to(torch.bfloat16)


def sample(torch, torch_npu, *, tokens=4, top_k=8, routed=False):
    h, i, e = 2048, 512, 256
    epsilon = 1e-6
    generator = torch.Generator().manual_seed(6132)
    attention = (torch.randint(-8, 9, (tokens, h), generator=generator) / 16).to(torch.bfloat16)
    residual = (torch.randint(-4, 5, (tokens, h), generator=generator) / 16).to(torch.bfloat16)
    residual_out = attention + residual
    x = residual_out.float()
    normalized = (x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + epsilon)).to(torch.bfloat16)
    expected = torch.zeros_like(attention)
    # Shared gate/up read columns 0 and 1, the down projection writes column 2,
    # and the zero shared gate weight contributes a sigmoid of one half.
    shared_activation = torch.nn.functional.silu(normalized[:, 0].float()) * normalized[:, 1].float()
    expected[:, 2] = shared_activation.to(torch.bfloat16).float() * 0.5

    def nd(tensor):
        return torch_npu.npu_format_cast(tensor.npu(), 2)

    def zeros(shape, dtype):
        return torch_npu.npu_format_cast(torch.zeros(shape, dtype=dtype, device="npu"), 2)

    up = torch.zeros((2 * i, h), dtype=torch.bfloat16)
    down = torch.zeros((h, i), dtype=torch.bfloat16)
    up[0, 0] = up[i, 1] = down[2, 0] = 1
    gate_weight = zeros((e, 2 * i // 64, h // 16, 16, 8), torch.int32)
    down_weight = zeros((e, h // 64, i // 16, 16, 8), torch.int32)
    gate_assist = torch.zeros((e, 2 * i), dtype=torch.float32)
    down_assist = torch.zeros((e, h), dtype=torch.float32)
    if routed:
        # Equal FP32 router logits select experts 0..top_k-1. Later experts
        # produce a different value so that a cutoff tie error is observable.
        coefficients = torch.arange(e, dtype=torch.int32) % 7 + 1
        coefficients[top_k:] = -8
        gate_weight[:, 0, 0, 0, 0] = 3
        gate_weight[:, i // 64, 0, 1, 0] = 14
        down_weight[:, 0, 0, 0, 0] = nd((coefficients & 15) << 12)
        gate_assist[:, 0] = 3
        gate_assist[:, i] = -2
        down_assist[:, 3] = 2 * coefficients
        expected[:, 3] = _routed_reference(torch, normalized, coefficients[:top_k])
    gate_scale = torch.tensor(0.125, dtype=torch.float32).view(torch.int32).item()
    down_scale = torch.tensor(0.25, dtype=torch.float32).view(torch.int32).item()
    inputs = (
        nd(attention),
        nd(residual),
        nd(torch.ones(h, dtype=torch.bfloat16)),
        zeros((e, h), torch.bfloat16),
        gate_weight,
        nd(torch.full((e, 2 * i), gate_scale, dtype=torch.int64)),
        nd(gate_assist),
        down_weight,
        nd(torch.full((e, h), down_scale, dtype=torch.int64)),
        nd(down_assist),
        nd(up),
        nd(down),
        zeros((1, h), torch.bfloat16),
    )
    return inputs, {"top_k": top_k, "epsilon": epsilon}, (expected, residual_out)


CASE_PARAMETERS = ({}, {"tokens": 8, "routed": True}, {"tokens": 128, "top_k": 10, "routed": True})
TOLERANCES = ((0.0156, 0.0156), (0, 0))
