"""Independent CPU oracle for the packed RecoverSSM decode block."""

import torch
import torch.nn.functional as F
from torch import Tensor


def _rms(x, weight, eps):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight.float()


def _project(x, weight, scale, outputs):
    """Dense BF16 projection or per-token W8A8 with integer accumulation."""
    inputs = x.shape[1]
    if weight.dtype == torch.bfloat16:
        if scale is not None or weight.shape != (outputs, inputs):
            raise ValueError("BF16 weight requires [out,in] and scale=None")
        return (x.float() @ weight.float().T).bfloat16()
    nz_shape = ((outputs + 31) // 32, (inputs + 15) // 16, 16, 32)
    if weight.dtype != torch.int8 or tuple(weight.shape) != nz_shape:
        raise ValueError(f"expected BF16 [out,in] or INT8 NZ {nz_shape}")
    if scale is None or scale.dtype != torch.bfloat16 or scale.shape != (outputs,):
        raise ValueError(f"quantized weight requires BF16 channel scale [{outputs}]")
    rhs = weight.permute(1, 2, 0, 3).reshape(nz_shape[1] * 16, nz_shape[0] * 32)
    token_scale = x.float().abs().amax(-1, keepdim=True) / 127
    divisor = torch.where(token_scale == 0, 1.0, token_scale)
    codes = (x.float() / divisor).round().clamp(-127, 127).int()
    # CPU int32 matmul is exact for the documented contracting dimensions.
    # Some accelerators do not implement torch.mm for int32 tensors.
    acc = codes.cpu() @ rhs[:inputs, :outputs].to(device="cpu", dtype=torch.int32)
    return (acc.to(x.device, torch.float32) * token_scale * scale.float()).bfloat16()


def _conv_verify(x, weight, page):
    # The previous commit has compacted the W-1 accepted history into the prefix.
    history = page[: weight.shape[0] - 1]
    window = torch.cat((history, x))
    taps = window.unfold(0, weight.shape[0], 1).transpose(1, 2)
    filtered = F.silu((taps.float() * weight.float()).sum(1)).bfloat16()
    return filtered, window[1:]


def _verify(q, k, v, a, b, a_log, dt_bias, initial):
    def normalize_heads(x):
        x = x.float()
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)

    ratio = v.shape[1] // k.shape[1]
    q = normalize_heads(q).repeat_interleave(ratio, dim=1) * k.shape[-1] ** -0.5
    k = normalize_heads(k).repeat_interleave(ratio, dim=1)
    decay = (-a_log.float().exp() * F.softplus(a.float() + dt_bias.float())).exp()
    beta = b.float().sigmoid()
    state = initial.float()
    corrections, outputs = [], []
    for t in range(v.shape[0]):
        key = k[t].unsqueeze(-1)
        decayed = state * decay[t, :, None, None]
        u = beta[t, :, None] * (v[t].float() - (decayed @ key).squeeze(-1))
        state = decayed + u.unsqueeze(-1) * key.transpose(1, 2)
        corrections.append(u)
        outputs.append((state @ q[t].unsqueeze(-1)).squeeze(-1))
    records = torch.cat((torch.stack(corrections), k, decay.unsqueeze(-1)), dim=-1)
    return torch.stack(outputs).bfloat16(), records.transpose(0, 1)


@torch.no_grad()
def golden(
    x: Tensor,
    qkvz_weight: Tensor,
    ba_weight: Tensor,
    o_weight: Tensor,
    conv_weight: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    gated_norm_weight: Tensor,
    conv_cache: Tensor,
    checkpoint_state: Tensor,
    replay_cache: Tensor,
    query_start_loc: Tensor,
    state_indices: Tensor,
    *,
    qkvz_scale: Tensor | None = None,
    ba_scale: Tensor | None = None,
    o_scale: Tensor | None = None,
    gated_eps: float = 1e-6,
) -> Tensor:
    """Project packed BF16 activations and return the local O projection."""
    if x.ndim != 2:
        raise ValueError("expected packed projection input [tokens,hidden]")
    tokens, hidden = x.shape
    pages, hv, dv, dk = checkpoint_state.shape
    width, channels = conv_weight.shape
    z_dim = hv * dv
    if not dk or not dv:
        raise ValueError("invalid head width")
    hk, rem = divmod(channels - z_dim, 2 * dk)
    if (
        (dk, dv, width) != (128, 128, 4)
        or rem
        or (hidden, hk, hv)
        not in (
            (5120, 8, 24),
            (2048, 16, 32),
            (4096, 4, 16),
            (2560, 8, 24),
            (2560, 16, 48),
            (2048, 8, 16),
        )
    ):
        raise ValueError(f"unsupported model geometry: (H,K,V)={(hidden, hk, hv)}")
    if replay_cache.ndim != 4:
        raise ValueError("expected [pages,heads,window,record] replay")
    window = replay_cache.shape[2]
    if replay_cache.shape != (pages, hv, window, dv + dk + 1) or window < 1:
        raise ValueError("invalid replay dimensions")
    if conv_cache.shape != (pages, width - 2 + window, channels):
        raise ValueError("invalid speculative convolution cache geometry")
    if gated_norm_weight.shape != (dv,):
        raise ValueError("invalid RMSNorm weight shape")
    if a_log.shape != (hv,) or dt_bias.shape != (hv,):
        raise ValueError("expected one gate parameter per value head")
    bf16 = (x, gated_norm_weight, conv_cache, conv_weight)
    if any(t.dtype != torch.bfloat16 for t in bf16):
        raise ValueError("BF16 inputs, norm weights, convolution required")
    if checkpoint_state.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("expected BF16 or FP32 checkpoint")
    if any(t.dtype != torch.float32 for t in (replay_cache, a_log, dt_bias)):
        raise ValueError("expected FP32 replay, a_log and dt_bias")
    if any(t.ndim != 1 or t.dtype not in (torch.int32, torch.int64) for t in (query_start_loc, state_indices)):
        raise ValueError("expected integer offset and page vectors")
    offsets, page_ids = query_start_loc.tolist(), state_indices.tolist()
    if len(offsets) != len(page_ids) + 1 or offsets[0] != 0 or offsets[-1] != tokens or offsets != sorted(offsets):
        raise ValueError("invalid packed offsets")
    if not 1 <= len(page_ids) <= pages:
        raise ValueError("expected 1 <= N <= M")
    active_pages = set()
    for page, beg, end in zip(page_ids, offsets, offsets[1:]):
        if end - beg > window:
            raise ValueError("request exceeds replay window")
        if end > beg and page > 0:
            if page >= pages or page in active_pages:
                raise ValueError("live requests require distinct, valid pages")
            active_pages.add(page)

    merged = _project(x, qkvz_weight, qkvz_scale, channels + z_dim)
    qkv, z = merged.split((channels, z_dim), dim=-1)
    z = z.reshape(tokens, hv, dv)
    b, a = _project(x, ba_weight, ba_scale, 2 * hv).chunk(2, dim=-1)
    core = torch.zeros_like(z)
    pending = []
    for page, beg, end in zip(page_ids, offsets, offsets[1:]):
        if page <= 0 or beg == end:
            continue
        filtered, history = _conv_verify(qkv[beg:end], conv_weight, conv_cache[page])
        q, k, v = filtered.split((hk * dk, hk * dk, z_dim), dim=-1)
        core[beg:end], records = _verify(
            q.reshape(-1, hk, dk),
            k.reshape(-1, hk, dk),
            v.reshape(-1, hv, dv),
            a[beg:end],
            b[beg:end],
            a_log,
            dt_bias,
            checkpoint_state[page],
        )
        pending.append((page, history, records))

    gated = (_rms(core, gated_norm_weight, gated_eps) * F.silu(z.float())).bfloat16()
    output = _project(gated.flatten(1), o_weight, o_scale, hidden)
    for page, history, records in pending:
        conv_cache[page, : history.shape[0]].copy_(history)
        replay_cache[page, :, : records.shape[1]].copy_(records)
    return output


def cpu_inputs(
    *,
    geometry=(4096, 4, 16),
    lengths=(2, 0, 3),
    pages=(1, 0, 2),
    modes=(False, False, False),
    checkpoint_fp32=False,
    wide_offsets=False,
    wide_pages=False,
    window=5,
):
    h, k, v = geometry
    t = sum(lengths)
    m = max(4, len(pages) + 1, max(pages) + 1)
    z, c = 128 * v, 256 * k + 128 * v
    generator = torch.Generator().manual_seed(397)

    def normal(shape, factor, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=generator) * factor).to(dtype)

    def weight(rows, inner, quantized):
        if not quantized:
            return normal((rows, inner), 0.02), None
        packed = torch.randint(
            -3, 4, ((rows + 31) // 32, (inner + 15) // 16, 16, 32), dtype=torch.int8, generator=generator
        )
        return packed, torch.full((rows,), 0.004, dtype=torch.bfloat16)

    qkvz, sqkvz = weight(c + z, h, modes[0])
    ba, sba = weight(2 * v, h, modes[1])
    o, so = weight(h, z, modes[2])
    args = (
        normal((t, h), 0.1),
        qkvz,
        ba,
        o,
        normal((4, c), 0.05),
        normal((v,), 0.1, torch.float32),
        normal((v,), 0.1, torch.float32),
        torch.ones(128, dtype=torch.bfloat16),
        torch.full((m, window + 2, c), 0.125, dtype=torch.bfloat16),
        normal((m, v, 128, 128), 0.03, torch.float32 if checkpoint_fp32 else torch.bfloat16),
        torch.full((m, v, window, 257), -1.0, dtype=torch.float32),
        torch.tensor(
            [0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int64 if wide_offsets else torch.int32
        ),
        torch.tensor(pages, dtype=torch.int64 if wide_pages else torch.int32),
    )
    return args, dict(qkvz_scale=sqkvz, ba_scale=sba, o_scale=so)


def device_inputs(torch_npu, args, options):
    def nd(value):
        if value is None:
            return None
        tensor = value.npu()
        return tensor if torch_npu.get_npu_format(tensor) == 2 else torch_npu.npu_format_cast(tensor, 2)

    return tuple(nd(value) for value in args), {key: nd(value) for key, value in options.items() if value is not None}


def sample(torch, torch_npu, **configuration):
    args, options = cpu_inputs(**configuration)
    device_args, device_options = device_inputs(torch_npu, args, options)
    return device_args, device_options, golden(*args, **options)


CASE_PARAMETERS = (
    {},
    dict(geometry=(2048, 16, 32), lengths=(1,), pages=(2,), checkpoint_fp32=True),
    dict(
        geometry=(5120, 8, 24),
        lengths=(2, 1),
        pages=(1, -1),
        modes=(True, True, True),
        wide_offsets=True,
        wide_pages=True,
    ),
)
TOLERANCES = ((0.005, 0.015),)
