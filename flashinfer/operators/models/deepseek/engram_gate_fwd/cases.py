"""Independent CPU oracle and deterministic acceptance inputs for the engram gate.

The oracle is written from the documented maths, in float64, and never calls a
device kernel. Only the final output is rounded back to the input dtype, which
is the one rounding the kernel also performs.

Image tokens take a pass-through branch that writes no statistics at all, so the
oracle marks those rows NaN and ``comparison_mask`` drops them: those bytes are
never written by the kernel and must not be read by the test.

TOLERANCES are roughly ten times the error measured on an Ascend950 against the
oracle below, per output. The absolute term alone covers every case measured;
the relative term is headroom for shapes the cases do not reach.
"""


def golden(
    torch,
    hidden_states,
    kv,
    weight_xk_fused,
    eps,
    clamp_value,
    *,
    weight_value=None,
    image_token_mask=None,
    save_for_backward=True,
):
    _, chunks, hidden_size = hidden_states.shape
    scalar = hidden_size**-0.5
    x = hidden_states.double()
    k = kv[:, :chunks, :].double()
    v = kv[:, chunks, :].double()
    w = weight_xk_fused.double()

    rstd_x = torch.rsqrt(x.pow(2).mean(-1) + eps)
    rstd_k = torch.rsqrt(k.pow(2).mean(-1) + eps)
    raw_dot = (x * w * k).sum(-1)
    normalized = raw_dot * rstd_x * rstd_k * scalar
    # A floor on the magnitude, applied before the square root; the sign is
    # restored afterwards, so the gate stays monotone through zero.
    signed_root = torch.sqrt(normalized.abs().clamp(min=clamp_value)) * torch.where(
        normalized >= 0, torch.ones_like(normalized), -torch.ones_like(normalized)
    )
    gate = torch.sigmoid(signed_root)

    if weight_value is None:
        rstd_v = None
        applied = gate.unsqueeze(-1) * v.unsqueeze(1)
    else:
        rstd_v = torch.rsqrt(v.double().pow(2).mean(-1) + eps)
        applied = (gate * rstd_v.unsqueeze(-1)).unsqueeze(-1) * weight_value.double() * v.unsqueeze(1)
    output = x + applied

    if image_token_mask is not None:
        passthrough = image_token_mask.bool()
        output = torch.where(passthrough.reshape(-1, 1, 1), x, output)
        # The kernel leaves every statistic for these tokens untouched.
        nan = torch.full((), float("nan"), dtype=torch.float64)
        rows = passthrough.reshape(-1, 1).expand(-1, chunks)
        raw_dot = torch.where(rows, nan, raw_dot)
        gate = torch.where(rows, nan, gate)
        rstd_x = torch.where(rows, nan, rstd_x)
        rstd_k = torch.where(rows, nan, rstd_k)
        if rstd_v is not None:
            rstd_v = torch.where(passthrough, nan, rstd_v)

    output = output.to(hidden_states.dtype)
    if not save_for_backward:
        empty = torch.zeros((0,), dtype=torch.float64)
        return output, empty, empty.clone(), empty.clone(), empty.clone()
    rstd_kv = rstd_k if rstd_v is None else torch.cat([rstd_k, rstd_v.unsqueeze(-1)], dim=-1)
    return output, raw_dot, gate, rstd_x, rstd_kv


def comparison_mask(output_index, reference):
    """Statistics for image tokens are never written; the oracle marks them NaN."""
    if output_index == 0 or reference.numel() == 0:
        return None
    import torch

    return ~torch.isnan(reference)


def tolerances(configuration):
    """float32 hidden states carry no bf16 rounding in the residual.

    Only the output moves: the four statistics are accumulated in float32
    whatever the hidden dtype is, and measured the same either way.
    """
    if configuration.get("dtype", "bfloat16") == "float32":
        return ((2e-6, 1e-5),) + TOLERANCES[1:]
    return TOLERANCES


def sample(
    torch,
    torch_npu,
    *,
    dtype="bfloat16",
    hidden_size=512,
    tokens=7,
    eps=1e-6,
    clamp_value=1e-4,
    value_norm=True,
    image_mask=False,
    save_for_backward=True,
    weight_value_dtype=None,
):
    chunks = 4
    rng = torch.Generator().manual_seed(20261214 + hidden_size + tokens)
    hidden_dtype = getattr(torch, dtype)

    def normal(shape, target):
        return (torch.randn(shape, generator=rng) * 0.2).to(target)

    hidden_states = normal((tokens, chunks, hidden_size), hidden_dtype)
    kv = normal((tokens, chunks + 1, hidden_size), torch.bfloat16)
    # The fused hidden x embedding RMSNorm weight is centred on one.
    weight_xk_fused = (1.0 + torch.randn((chunks, hidden_size), generator=rng) * 0.05).to(torch.float32)
    weight_value = None
    if value_norm:
        target = getattr(torch, weight_value_dtype or dtype)
        weight_value = (1.0 + torch.randn((hidden_size,), generator=rng) * 0.05).to(target)
    image_token_mask = None
    if image_mask:
        # A deterministic, non-trivial split: neither all nor none are images.
        image_token_mask = (torch.arange(tokens) % 3) == 0

    expected = golden(
        torch,
        hidden_states,
        kv,
        weight_xk_fused,
        eps,
        clamp_value,
        weight_value=weight_value,
        image_token_mask=image_token_mask,
        save_for_backward=save_for_backward,
    )

    def device(tensor):
        return None if tensor is None else torch_npu.npu_format_cast(tensor.npu(), 2)

    args = (device(hidden_states), device(kv), device(weight_xk_fused), eps, clamp_value)
    options = dict(
        weight_value=device(weight_value),
        image_token_mask=device(image_token_mask),
        save_for_backward=save_for_backward,
    )
    return args, options, expected


CASE_PARAMETERS = (
    dict(),
    dict(value_norm=False),
    dict(dtype="float32"),
    dict(image_mask=True),
    dict(image_mask=True, value_norm=False),
    dict(save_for_backward=False),
    dict(hidden_size=128, tokens=1),
    dict(hidden_size=1024, tokens=16, weight_value_dtype="float32"),
)
# Measured worst case on an Ascend950, in the order of ``output_names``:
# output 2.0e-3, dot 3.6e-7, gate_score 1.0e-7, rstd_x 5.8e-7, rstd_kv 7.1e-7.
# The output carries bf16 rounding of the residual, which is why it is four
# orders looser than the float32 statistics beside it.
TOLERANCES = ((0.02, 0.02), (4e-6, 1e-4), (1e-6, 1e-5), (6e-6, 1e-5), (8e-6, 1e-5))
