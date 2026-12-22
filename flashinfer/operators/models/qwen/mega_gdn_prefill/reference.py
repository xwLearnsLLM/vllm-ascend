"""CPU oracle for packed Qwen3 GDN prefill. SSM state is value-major."""

import inspect
import math

import torch
import torch.nn.functional as F


def _tensor(name, value, shape, dtype):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a tensor")
    if value.dtype != dtype:
        raise TypeError(f"{name} must be {dtype}, got {value.dtype}")
    if tuple(value.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(value.shape)}")
    if value.device.type != "cpu" or not value.is_contiguous():
        raise ValueError(f"{name} must be a contiguous CPU tensor in the CPU reference")


def _weight(name, weight, scale, inputs, outputs):
    if isinstance(weight, torch.Tensor) and weight.dtype == torch.int8:
        _tensor(f"{name}_weight", weight, (inputs, outputs), torch.int8)
        _tensor(f"{name}_scale", scale, (outputs,), torch.bfloat16)
    else:
        _tensor(f"{name}_weight", weight, (outputs, inputs), torch.bfloat16)


def _project(x, weight, scale):
    if weight.dtype == torch.bfloat16:
        return F.linear(x, weight.to(x.dtype))
    compute = x if x.dtype == torch.float64 else x.float()
    token_scale = compute.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
    quant = (compute / token_scale).round().clamp(-128, 127)
    if x.dtype != torch.float64:
        return ((quant * token_scale) @ weight.float() * scale.float()).to(x.dtype)
    # Integer products and sums fit exactly in binary64 at all model widths.
    accum = (quant.double() @ weight.double()).to(compute.dtype)
    return (accum * token_scale * scale.to(compute.dtype)).to(x.dtype)


def _recurrent(q, k, v, log_decay, beta, initial):
    """One request, all value heads; independent of the kernel's chunk algorithm."""
    calc = initial.dtype

    def normalize(x):
        fp = x.to(calc)
        return (fp * fp.square().sum(-1, keepdim=True).clamp_min(1e-12).rsqrt()).to(x.dtype)

    ratio = v.shape[1] // q.shape[1]
    q = normalize(q).repeat_interleave(ratio, dim=1).to(calc)
    k = normalize(k).repeat_interleave(ratio, dim=1).to(calc)
    scale = k.shape[-1] ** -0.5
    state = initial
    output = torch.empty_like(v)
    for t in range(v.shape[0]):
        prior = log_decay[t].exp()[:, None, None] * state
        key = k[t].unsqueeze(-1)
        predicted = torch.bmm(prior, key).squeeze(-1)
        delta = beta[t].to(calc)[:, None] * (v[t].to(calc) - predicted)
        state = prior + delta.unsqueeze(-1) * key.transpose(1, 2)
        output[t] = scale * torch.bmm(state, q[t].unsqueeze(-1)).squeeze(-1)
    return output, state


@torch.no_grad()
def mega_gdn_prefill(
    x,
    qkvz_weight,
    qkvz_scale,
    ba_weight,
    ba_scale,
    conv_weight,
    a_log,
    dt_bias,
    gated_norm_weight,
    out_proj_weight,
    out_proj_scale,
    conv_cache,
    ssm_cache,
    state_indices,
    has_initial_state,
    query_start_loc,
    *,
    num_k_heads,
    num_v_heads,
    qkvz_layout,
    eps,
    validate_request_metadata=True,
):
    del validate_request_metadata
    outputs = _compute(**locals(), high_precision=False, update_cache=True)
    return outputs[0]


@torch.no_grad()
def benchmark_outputs(*args, high_precision, **kwargs):
    """Return attention and selected cache rows for an ATK reference node.

    Both nodes start from identical source inputs. Each owns private mutable cache
    storage, so running the first reference cannot change the second one's inputs.
    """
    bound = inspect.signature(mega_gdn_prefill).bind(*args, **kwargs)
    return _compute(**bound.arguments, high_precision=high_precision, update_cache=False)


def _compute(
    x,
    qkvz_weight,
    qkvz_scale,
    ba_weight,
    ba_scale,
    conv_weight,
    a_log,
    dt_bias,
    gated_norm_weight,
    out_proj_weight,
    out_proj_scale,
    conv_cache,
    ssm_cache,
    state_indices,
    has_initial_state,
    query_start_loc,
    *,
    num_k_heads,
    num_v_heads,
    qkvz_layout,
    eps,
    high_precision,
    update_cache,
):
    if x.ndim != 2 or x.size(0) == 0:
        raise ValueError("x must have shape [S,H] with positive S")
    s, h = x.shape
    k, v, dk, dv = num_k_heads, num_v_heads, 128, 128
    if (h, k, v) not in {(2048, 16, 32), (4096, 2, 8), (5120, 8, 24)}:
        raise ValueError(f"unsupported (hidden_size,num_k_heads,num_v_heads)={(h, k, v)}")
    if qkvz_layout not in ("flat", "interleaved"):
        raise ValueError("qkvz_layout must be flat or interleaved")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    c, z = 2 * k * dk + v * dv, v * dv
    n = state_indices.numel()
    if conv_cache.ndim != 3 or conv_cache.size(1) < 3:
        raise ValueError("conv_cache must have shape [M,L,C] with L >= 3")
    m, length = conv_cache.shape[:2]
    bf = torch.bfloat16
    for name, arg, shape, dtype in (
        ("x", x, (s, h), bf),
        ("conv_weight", conv_weight, (4, c), bf),
        ("a_log", a_log, (v,), torch.float32),
        ("dt_bias", dt_bias, (v,), torch.float32),
        ("gated_norm_weight", gated_norm_weight, (dv,), bf),
        ("conv_cache", conv_cache, (m, length, c), bf),
        ("ssm_cache", ssm_cache, (m, v, dv, dk), torch.float32),
        ("state_indices", state_indices, (n,), torch.int32),
        ("has_initial_state", has_initial_state, (n,), torch.bool),
        ("query_start_loc", query_start_loc, (n + 1,), torch.int32),
    ):
        _tensor(name, arg, shape, dtype)
    _weight("qkvz", qkvz_weight, qkvz_scale, h, c + z)
    _weight("ba", ba_weight, ba_scale, h, 2 * v)
    _weight("out_proj", out_proj_weight, out_proj_scale, z, h)
    slots = state_indices.tolist()
    starts = query_start_loc.tolist()
    if not slots or len(set(slots)) != n or min(slots) < 0 or max(slots) >= m:
        raise ValueError("state_indices must select distinct slots in [0,M) for N >= 1")
    if starts[0] != 0 or starts[-1] != s or any(b <= a for a, b in zip(starts, starts[1:])):
        raise ValueError("query_start_loc must increase strictly from 0 to S")

    calc = torch.float64 if high_precision else torch.float32
    activation = torch.float64 if high_precision else bf
    selected = state_indices.long()
    # Only selected rows are needed in FP64, including warm convolution history.
    conv_rows = conv_cache[:, :3].index_select(0, selected).to(activation)
    state_rows = ssm_cache.index_select(0, selected).to(calc)
    normalized = x.to(activation)
    packed = _project(normalized, qkvz_weight, qkvz_scale)
    ba = _project(normalized, ba_weight, ba_scale)
    if qkvz_layout == "interleaved":
        group = v // k * dv
        q_raw, k_raw, v_raw, gate_z = packed.reshape(s, k, -1).split((dk, dk, group, group), dim=-1)
        qkv = torch.cat([part.reshape(s, -1) for part in (q_raw, k_raw, v_raw)], dim=-1)
        b, a = (part.reshape(s, v) for part in ba.reshape(s, k, 2, -1).unbind(2))
    else:
        qkv, gate_z = packed.split((c, z), dim=-1)
        b, a = ba.chunk(2, dim=-1)
    gate_z = gate_z.reshape(s, v, dv)
    log_decay = -a_log.to(calc).exp() * F.softplus(a.to(calc) + dt_bias.to(calc))
    beta = b.to(calc).sigmoid().to(activation)

    filtered_weight = conv_weight.to(activation).T.unsqueeze(1)
    core = torch.empty_like(gate_z)
    for i in range(n):
        begin, end = starts[i : i + 2]
        history = conv_rows[i]
        initial = state_rows[i]
        if not has_initial_state[i]:
            history, initial = torch.zeros_like(history), torch.zeros_like(initial)
        window = torch.cat((history, qkv[begin:end]), dim=0)
        filtered = F.silu(F.conv1d(window.T.unsqueeze(0), filtered_weight, groups=c)).squeeze(0).T
        queries, keys, values = filtered.split((k * dk, k * dk, z), dim=-1)
        core[begin:end], final = _recurrent(
            queries.reshape(-1, k, dk),
            keys.reshape(-1, k, dk),
            values.reshape(-1, v, dv),
            log_decay[begin:end],
            beta[begin:end],
            initial,
        )
        conv_rows[i].copy_(window[-3:])
        state_rows[i].copy_(final)
    core_fp = core.to(calc)
    norm = (core_fp.square().mean(-1, keepdim=True) + eps).rsqrt()
    gated = (core_fp * norm * gated_norm_weight.to(calc) * F.silu(gate_z.to(calc))).to(activation)
    attention = _project(gated.reshape(s, z), out_proj_weight, out_proj_scale)
    if update_cache:
        conv_cache[:, :3].index_copy_(0, selected, conv_rows)
        ssm_cache.index_copy_(0, selected, state_rows)
    return attention, conv_rows, state_rows
