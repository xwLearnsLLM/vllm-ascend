"""Independent CPU oracle and deterministic NPU inputs for indexer_prolog.

The oracle mirrors the frozen BF16 materialization points and FP8 dynamic
quantization of the fused kernel.  The public ABI names follow the requirement:
hidden_states, wk_weights, q_c, q_c_scale, wqb_weights, wqb_weights_scale,
ln_w, ln_b, hadamard, k_cache, k_scale_cache, slots.  ln_w/ln_b are required by
the LayerNormV4 sibling op in the small-op chain.

Batch generalization is represented by flattened T = batch * seq_len.  With
4 or 8 sequences per batch, B in [1,32] maps to T = 4*B or 8*B in [4,256], all
within the kernel's T range.  The cases below include the boundary B=1/B=32
and the typical T=32/64/128 points.

Public output order is (q_fp8, q_scale, weights); weights_dtype selects BF16
(default) or FP32.  The Kimi cache contract is block_size=128, matching the
flattened cache/slot contract of the sibling IndexerQuantCache small-op.
"""

from __future__ import annotations

from . import _golden as golden

MIN_B = 1
MAX_B = 32
SEQUENCE_CHOICES = (4, 8)
CACHE_ROWS = 128
HEAD_DIM = 128
NUM_HEADS = 32
Q_LORA = 1536
HIDDEN = 7168
KW_WIDTH = 160

TOLERANCES = ((1.0, 0.125), (0.01, 0.01), (0.015625, 0.015625))


def _tokens(configuration):
    if "batch_size" in configuration:
        batch = int(configuration["batch_size"])
        seq = int(configuration["seq_len"])
        if not MIN_B <= batch <= MAX_B:
            raise ValueError("batch_size must be in [1,32]")
        if seq not in SEQUENCE_CHOICES:
            raise ValueError("seq_len must be 4 or 8 for the Kimi decode contract")
        t = batch * seq
    else:
        t = int(configuration["tokens"])
    if not 1 <= t <= 256:
        raise ValueError("T must be in [1,256] after flattening batch*seq")
    return t


def _make_spec(tokens, weights_dtype, input_mode, cache_mode, special, seed, pages):
    return {
        "tokens": tokens,
        "weights_dtype": weights_dtype,
        "seed": seed,
        "input_mode": input_mode,
        "cache_mode": cache_mode,
        "special": special,
        "slots_mode": "seq",
        "inputs": {
            "hidden": {"type": "randn", "dtype": "bfloat16", "shape": [tokens, HIDDEN]},
            "wk_w": {"type": "randn", "dtype": "bfloat16", "shape": [KW_WIDTH, HIDDEN]},
            "q_c": {
                "type": "randint",
                "dtype": "uint8",
                "shape": [tokens, Q_LORA],
                "range": [0, 127],
            },
            "q_c_scale": {
                "type": "randint",
                "dtype": "uint8",
                "shape": [tokens, 24, 2],
                "range": [120, 132],
            },
            "wq_b": {
                "type": "randint",
                "dtype": "uint8",
                "shape": [NUM_HEADS * HEAD_DIM, Q_LORA],
                "range": [0, 127],
            },
            "wq_b_scale": {
                "type": "randint",
                "dtype": "uint8",
                "shape": [24, NUM_HEADS * HEAD_DIM, 2],
                "range": [120, 132],
            },
            "ln_w": {"type": "ones", "dtype": "float32", "shape": [HEAD_DIM]},
            "ln_b": {"type": "zeros", "dtype": "float32", "shape": [HEAD_DIM]},
            "had": {
                "type": "randn",
                "dtype": "bfloat16",
                "shape": [HEAD_DIM, HEAD_DIM],
            },
            "k_cache": {
                "type": "zeros",
                "dtype": "uint8",
                "shape": [pages, CACHE_ROWS, 1, HEAD_DIM],
            },
            "k_scale_cache": {
                "type": "zeros",
                "dtype": "float32",
                "shape": [pages, CACHE_ROWS, 1, 1],
            },
            "slots": {"type": "zeros", "dtype": "int32", "shape": [tokens]},
        },
    }


def sample(
    torch,
    torch_npu,
    *,
    tokens=None,
    batch_size=None,
    seq_len=None,
    weights_dtype="bfloat16",
    input_mode="uint8_nd",
    cache_mode="contiguous",
    special="none",
    seed=20261219,
):
    """Build NPU inputs in requirement order and CPU same-precision goldens."""
    if tokens is None:
        if batch_size is None:
            raise ValueError("provide tokens or batch_size/seq_len")
        configuration = {"batch_size": batch_size, "seq_len": seq_len}
        tokens = _tokens(configuration)
    else:
        tokens = int(tokens)
        configuration = {"tokens": tokens}
        if not 1 <= tokens <= 256:
            raise ValueError("T must be in [1,256]")
    batch_size = int(batch_size) if batch_size is not None else None
    seq_len = int(seq_len) if seq_len is not None else None
    if batch_size is not None and (not MIN_B <= batch_size <= MAX_B or seq_len not in SEQUENCE_CHOICES):
        raise ValueError("batch_size must be in [1,32] and seq_len must be 4 or 8")
    pages = max(2, (tokens + CACHE_ROWS - 1) // CACHE_ROWS + 1)
    spec = _make_spec(tokens, weights_dtype, input_mode, cache_mode, special, int(seed), pages)
    cpu_values, _keep = golden.build_base_inputs(spec)
    expected_values, _expected_keep = golden.build_base_inputs(spec)
    expected_weights, expected_q, expected_scale = golden.golden_small_ops(spec, expected_values)
    expected = (expected_q, expected_scale, expected_weights)

    device = torch.device("npu", torch_npu.npu.current_device())
    npu_values = golden.to_npu_inputs(spec, cpu_values, device)
    # TorchNPU labels 4-D tensors NCHW by default; the kernel cache ABI is ND.
    for index in (9, 10):
        value = npu_values[index]
        if value.dim() == 4 and torch_npu.get_npu_format(value) != 2:
            npu_values[index] = torch_npu.npu_format_cast(value, 2)
    args = tuple(npu_values)
    options = {"weights_dtype": weights_dtype}
    if batch_size is not None:
        # Kept only as accepted sample metadata; the public ABI receives the
        # flattened T tensors, not B/seq as extra inputs.
        del batch_size, seq_len
    return args, options, expected


# Boundary, typical decode, both weight-output dtypes, native NZ, non-contiguous
# cache, one special-value stress case, and flattened B/seq coverage.
CASE_PARAMETERS = (
    {"tokens": 1},
    {"tokens": 1, "weights_dtype": "float32"},
    {"tokens": 32},
    {"tokens": 32, "weights_dtype": "float32"},
    {"tokens": 64, "input_mode": "native_nz", "cache_mode": "noncontiguous"},
    {"tokens": 128, "input_mode": "native_nz_forward"},
    {"tokens": 256, "special": "zero_q"},
    {"batch_size": 1, "seq_len": 4},
    {"batch_size": 4, "seq_len": 8},
    {"batch_size": 8, "seq_len": 4},
    {"batch_size": 8, "seq_len": 8},
    {"batch_size": 16, "seq_len": 8},
    {"batch_size": 32, "seq_len": 4},
    {"batch_size": 32, "seq_len": 8},
)
