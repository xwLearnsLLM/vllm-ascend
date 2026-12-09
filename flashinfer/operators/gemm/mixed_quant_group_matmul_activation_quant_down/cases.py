"""Exactly representable expert projections with an empty middle expert."""

CASE_PARAMETERS = (
    {"route": "w2", "activation_type": "swiglu"},
    {"route": "w4", "activation_type": "swiglu_clamped"},
    {"route": "mixed", "activation_type": "situ_glu"},
    {"route": "w2_gate_w4_down", "activation_type": "swiglu"},
)
TOLERANCES = ((0.0, 0.0),)


def sample(torch, torch_npu, *, route="mixed", activation_type="swiglu"):
    counts = (1, 0, 2)
    k, n, d = 64, 128, 32
    e, m = len(counts), sum(counts)
    gate = {"w2": 0, "w4": 7, "mixed": 4, "w2_gate_w4_down": 0}[route]
    down = {"w2": 0, "w4": 7, "mixed": 5, "w2_gate_w4_down": 7}[route]

    def stage(inner, channels, mask):
        weights, tables, scales = [], [], []
        for expert in range(e):
            w4 = bool(mask & (1 << expert))
            # E2M1 nibble 2 encodes one; W2 code zero selects an E4M3 LUT pair of ones.
            weights.append(
                torch.full(
                    (inner * channels // (2 if w4 else 4),),
                    0x22 if w4 else 0,
                    dtype=torch.uint8,
                )
            )
            if w4:
                scales.append(torch.full((inner * channels // 32,), 127, dtype=torch.uint8))
            else:
                tables.append(torch.full((inner * channels // 32,), 0x38, dtype=torch.uint8))
                scales.append(torch.full((channels,), 0x3F800000, dtype=torch.int64).view(torch.uint8))
        return (
            torch.cat(weights).npu(),
            torch.cat(scales).reshape(-1, channels).npu(),
            torch.cat(tables).npu() if tables else None,
        )

    x = torch.full((m, k), 0x38, dtype=torch.uint8).npu().view(torch.float8_e4m3fn)
    xs = torch.full((m, k // 64, 2), 127, dtype=torch.uint8).npu().view(torch.float8_e8m0fnu)
    gw, gs, gt = stage(k, n, gate)
    dw, ds, dt = stage(n // 2, d, down)
    args = (
        x,
        gw,
        gs,
        dw,
        ds,
        xs,
        torch.tensor(counts, dtype=torch.int64).npu(),
        torch.tensor([gate], dtype=torch.int32).npu().view(torch.uint32),
        torch.tensor([down], dtype=torch.int32).npu().view(torch.uint32),
    )
    # Each Gate/Up dot product is 64. After SwiGLU and MXFP8 rounding the
    # hidden coordinates are 4096 (standard) or 96 (clamped and SiTU).
    expected = torch.full(
        (m, d),
        (4096 if activation_type == "swiglu" else 96) * (n // 2),
        dtype=torch.bfloat16,
    )
    options = {
        "activation_type": activation_type,
    }
    if gt is not None:
        options["gate_up_weight_table"] = gt
    if dt is not None:
        options["down_weight_table"] = dt
    return args, options, expected
