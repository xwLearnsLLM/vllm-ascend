"""Independent CPU FP64 oracle and deterministic A2 acceptance inputs for glm.flash_kda."""

import math

from .operator import DEFAULT_EPSILON, DEFAULT_LOWER_BOUND, DEFAULT_SCALE

CHUNK_SIZE = 32


def _stable_causal_scores(torch, q, k, g, scale):
    batch_heads, length, _ = q.shape
    qk = torch.zeros((batch_heads, length, length), dtype=q.dtype, device=q.device)
    kk = torch.zeros_like(qk)
    cols = torch.arange(length, device=q.device)
    for row_start in range(0, length, 16):
        row_end = min(row_start + 16, length)
        shift = g[:, row_end - 1 : row_end]
        left_factor = torch.exp2(g[:, row_start:row_end] - shift)
        right_factor = torch.exp2(shift - g[:, :row_end])
        right = k[:, :row_end] * right_factor
        q_left = q[:, row_start:row_end] * left_factor
        k_left = k[:, row_start:row_end] * left_factor
        q_scores = torch.bmm(q_left, right.transpose(1, 2)).mul(float(scale))
        k_scores = torch.bmm(k_left, right.transpose(1, 2))
        causal = cols[:row_end].unsqueeze(0) <= cols[row_start:row_end].unsqueeze(1)
        qk[:, row_start:row_end, :row_end] = q_scores.masked_fill(~causal, 0.0)
        kk[:, row_start:row_end, :row_end] = k_scores.masked_fill(~causal, 0.0)
    return qk, kk


def _run_chunk_batch(torch, q_blk, k_blk, v_blk, beta_blk, gate_blk, state_seq, scale, epsilon, inv_ln2):
    """Process one or more same-length chunks sequentially through state_seq ([H, 128, 128])."""
    num_chunks, heads, length, dim = q_blk.shape
    flat = num_chunks * heads
    qf = q_blk.reshape(flat, length, dim)
    kf = k_blk.reshape(flat, length, dim)
    vf = v_blk.reshape(flat, length, dim)
    bf = beta_blk.reshape(flat, length)
    gf = torch.cumsum(gate_blk.reshape(flat, length, dim), dim=1) * inv_ln2

    qf = qf * torch.rsqrt(qf.square().sum(dim=-1, keepdim=True) + float(epsilon))
    kf = kf * torch.rsqrt(kf.square().sum(dim=-1, keepdim=True) + float(epsilon))
    bf = torch.sigmoid(bf)

    exp_g = torch.exp2(gf)
    qg = qf * exp_g
    qk, kk = _stable_causal_scores(torch, qf, kf, gf, float(scale))
    strict = torch.ones((length, length), dtype=torch.bool).tril(-1)
    lhs = kk.mul(bf.unsqueeze(-1)).masked_fill(~strict, 0.0)
    eye = torch.eye(length, dtype=torch.float64).expand(flat, -1, -1)
    inverse = torch.linalg.solve_triangular(lhs + eye, eye, upper=False)

    w_all = torch.bmm(inverse, kf * bf.unsqueeze(-1) * exp_g).reshape(num_chunks, heads, length, dim)
    u_all = torch.bmm(inverse, vf * bf.unsqueeze(-1)).reshape(num_chunks, heads, length, dim)
    last_g_all = gf[:, -1].reshape(num_chunks, heads, dim)
    decay_all = torch.exp2(last_g_all).unsqueeze(-1)
    kg_all = (kf * torch.exp2(gf[:, -1:].sub(gf))).reshape(num_chunks, heads, length, dim)
    qg_all = qg.reshape(num_chunks, heads, length, dim)
    qk_all = qk.reshape(num_chunks, heads, length, length)

    out = torch.empty((num_chunks, heads, length, dim), dtype=torch.bfloat16)
    state = state_seq
    for c in range(num_chunks):
        v_new = u_all[c] - torch.bmm(w_all[c], state)
        out_c = torch.bmm(qg_all[c], state) * float(scale) + torch.bmm(qk_all[c], v_new)
        state = decay_all[c] * state + torch.bmm(kg_all[c].transpose(1, 2), v_new)
        out[c] = out_c.to(torch.bfloat16)
    return out, state


def golden(
    torch,
    q,
    k,
    v,
    g,
    beta,
    a_log,
    dt_bias,
    *,
    initial_state=None,
    cu_seqlens=None,
    scale=DEFAULT_SCALE,
    lower_bound=DEFAULT_LOWER_BOUND,
    epsilon=DEFAULT_EPSILON,
    state_v_first=False,
    output_final_state=False,
):
    _, tokens, heads, dim = q.shape
    spans = [(0, tokens)] if cu_seqlens is None else list(zip(cu_seqlens[:-1], cu_seqlens[1:]))
    sequences = len(spans)

    eig = torch.exp(a_log.double()).view(1, 1, heads, 1)
    raw = g.double() + dt_bias.double().view(1, 1, heads, dim)
    gate = float(lower_bound) * torch.sigmoid(eig * raw)

    if initial_state is None:
        state = torch.zeros((sequences, heads, dim, dim), dtype=torch.float64)
    else:
        state = initial_state.double()
        if state_v_first:
            state = state.transpose(-1, -2)
        state = state.clone()

    output = torch.zeros((1, tokens, heads, dim), dtype=torch.bfloat16)
    inv_ln2 = 1.0 / math.log(2.0)

    for seq_id, (seq_start, seq_end) in enumerate(spans):
        seq_len = seq_end - seq_start
        full_chunks = seq_len // CHUNK_SIZE
        full_end = seq_start + full_chunks * CHUNK_SIZE
        cur_state = state[seq_id]
        if full_chunks > 0:
            q_full = q[0, seq_start:full_end].double().view(full_chunks, CHUNK_SIZE, heads, dim).permute(0, 2, 1, 3)
            k_full = k[0, seq_start:full_end].double().view(full_chunks, CHUNK_SIZE, heads, dim).permute(0, 2, 1, 3)
            v_full = v[0, seq_start:full_end].double().view(full_chunks, CHUNK_SIZE, heads, dim).permute(0, 2, 1, 3)
            b_full = beta[0, seq_start:full_end].double().view(full_chunks, CHUNK_SIZE, heads).permute(0, 2, 1)
            g_full = gate[0, seq_start:full_end].view(full_chunks, CHUNK_SIZE, heads, dim).permute(0, 2, 1, 3)
            out_full, cur_state = _run_chunk_batch(
                torch, q_full, k_full, v_full, b_full, g_full, cur_state, scale, epsilon, inv_ln2
            )
            output[0, seq_start:full_end] = out_full.permute(0, 2, 1, 3).reshape(full_chunks * CHUNK_SIZE, heads, dim)
        if full_end < seq_end:
            tail = seq_end - full_end
            q_tail = q[0, full_end:seq_end].double().view(1, tail, heads, dim).permute(0, 2, 1, 3)
            k_tail = k[0, full_end:seq_end].double().view(1, tail, heads, dim).permute(0, 2, 1, 3)
            v_tail = v[0, full_end:seq_end].double().view(1, tail, heads, dim).permute(0, 2, 1, 3)
            b_tail = beta[0, full_end:seq_end].double().view(1, tail, heads).permute(0, 2, 1)
            g_tail = gate[0, full_end:seq_end].view(1, tail, heads, dim).permute(0, 2, 1, 3)
            out_tail, cur_state = _run_chunk_batch(
                torch, q_tail, k_tail, v_tail, b_tail, g_tail, cur_state, scale, epsilon, inv_ln2
            )
            output[0, full_end:seq_end] = out_tail[0].permute(1, 0, 2)
        state[seq_id] = cur_state

    if not output_final_state:
        return output, torch.empty((0,), dtype=torch.float32)
    final_state = state.transpose(-1, -2) if state_v_first else state
    return output, final_state.float()


def sample(
    torch,
    torch_npu,
    *,
    heads=8,
    tokens=128,
    cu_seqlens=None,
    lower_bound=DEFAULT_LOWER_BOUND,
    initial_state=False,
    output_final_state=False,
    state_v_first=False,
):
    seed = 20261214 + heads * 97 + tokens + (len(cu_seqlens) if cu_seqlens else 0) * 13 + int(state_v_first) * 7
    rng = torch.Generator().manual_seed(seed)

    def _device(tensor):
        # Four-dimensional TorchNPU tensors otherwise default to NCHW.
        return torch_npu.npu_format_cast(tensor.npu(), 2)

    q = torch.randn((1, tokens, heads, 128), generator=rng, dtype=torch.float32).to(torch.bfloat16)
    k = torch.randn((1, tokens, heads, 128), generator=rng, dtype=torch.float32).to(torch.bfloat16)
    v = (torch.randn((1, tokens, heads, 128), generator=rng, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    g = torch.randn((1, tokens, heads, 128), generator=rng, dtype=torch.float32)
    beta = torch.randn((1, tokens, heads), generator=rng, dtype=torch.float32)
    a_log = torch.randn((heads,), generator=rng, dtype=torch.float32) * 0.5
    dt_bias = torch.randn((heads * 128,), generator=rng, dtype=torch.float32) * 0.5 - 1.0

    sequences = 1 if cu_seqlens is None else len(cu_seqlens) - 1
    init_state_cpu = None
    if initial_state:
        init_state_cpu = (torch.rand((sequences, heads, 128, 128), generator=rng, dtype=torch.float32) * 0.04) - 0.02

    options = dict(
        scale=DEFAULT_SCALE,
        lower_bound=float(lower_bound),
        epsilon=DEFAULT_EPSILON,
        state_v_first=bool(state_v_first),
        output_final_state=bool(output_final_state),
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        use_qk_l2norm_in_kernel=True,
        safe_gate=True,
        allow_neg_eigval=False,
        backend="ascendc",
    )
    if init_state_cpu is not None:
        options["initial_state"] = _device(init_state_cpu)
    if cu_seqlens is not None:
        options["cu_seqlens"] = _device(torch.tensor(cu_seqlens, dtype=torch.int64))

    expected = golden(
        torch,
        q,
        k,
        v,
        g,
        beta,
        a_log,
        dt_bias,
        initial_state=init_state_cpu,
        cu_seqlens=cu_seqlens,
        scale=DEFAULT_SCALE,
        lower_bound=float(lower_bound),
        epsilon=DEFAULT_EPSILON,
        state_v_first=bool(state_v_first),
        output_final_state=bool(output_final_state),
    )
    args = (
        _device(q),
        _device(k),
        _device(v),
        _device(g),
        _device(beta),
        _device(a_log),
        _device(dt_bias),
    )
    return args, options, expected


CASE_PARAMETERS = (
    # H=8 aligned dense (H8Dense)
    dict(heads=8, tokens=128),
    # H=8 unaligned tail with KV initial/final state (H8DenseTail)
    dict(heads=8, tokens=149, initial_state=True, output_final_state=True),
    # H=8 varlen aligned with VK initial/final state (H8Persistent)
    dict(
        heads=8,
        tokens=192,
        cu_seqlens=(0, 64, 128, 192),
        initial_state=True,
        output_final_state=True,
        state_v_first=True,
    ),
    # H=8 varlen unaligned with custom lower_bound (H8Persistent)
    dict(
        heads=8,
        tokens=173,
        cu_seqlens=(0, 37, 100, 173),
        lower_bound=-2.0,
        output_final_state=True,
    ),
    # H=4 aligned dense (H4Dense)
    dict(heads=4, tokens=128),
    # H=4 unaligned tail with VK initial/final state (H4DenseTail)
    dict(heads=4, tokens=93, initial_state=True, output_final_state=True, state_v_first=True),
    # H=4 varlen unaligned with KV initial/final state (H4Persistent)
    dict(
        heads=4,
        tokens=192,
        cu_seqlens=(0, 45, 110, 192),
        initial_state=True,
        output_final_state=True,
    ),
    # H=4 long aligned dense exercising intra-head CP split (H4DenseCp)
    dict(
        heads=4,
        tokens=16384,
        lower_bound=-5.0,
        initial_state=True,
        output_final_state=True,
    ),
    # H=4 long skewed varlen exercising intra-head varlen CP split (H4PersistentCp)
    dict(
        heads=4,
        tokens=16448,
        cu_seqlens=(0, 16384, 16448),
        lower_bound=-5.0,
        output_final_state=True,
    ),
)
# Bounds cover BF16 matmul / recurrent state rounding against the CPU FP64 oracle.
TOLERANCES = ((0.02, 0.03), (0.01, 0.02))
