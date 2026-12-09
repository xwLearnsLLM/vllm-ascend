"""Mixed W2/W4 weight layouts, gated activations and MXFP8 quantization.

MatMul1 的逻辑列顺序为 [Gate, Up]；设备权重按 Gate32、Up32 交错存放。
SwiGLU 使用 BF16 Gate/Up，FP32 计算后舍入 BF16；每 32 个 H 共用一个 E8M0 scale。
"""

from __future__ import annotations

from pathlib import Path
import argparse
import json

import ml_dtypes
import numpy as np


FP8 = ml_dtypes.float8_e4m3fn
BF16 = ml_dtypes.bfloat16
MX_SCALE_GROUP = 32
E4M3FN_MAX = np.float32(448.0)
ZN_K0 = 16
ZN_N0 = 32
CODEBOOK_K = 32
CODEBOOK_N = 32
FP4_LUT_HALF_BYTES = 256
FP4_LUT_BYTES = 2 * FP4_LUT_HALF_BYTES

# E2M1 code order is s|ee|m.  Code 0x8 is negative zero.
E2M1_VALUES = np.asarray(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=np.float32,
)

E2M1_TO_E4M3_BITS = np.asarray(
    [
        0x00,
        0x30,
        0x38,
        0x3C,
        0x40,
        0x44,
        0x48,
        0x4C,
        0x80,
        0xB0,
        0xB8,
        0xBC,
        0xC0,
        0xC4,
        0xC8,
        0xCC,
    ],
    dtype=np.uint8,
)


def validate_w2_shape(codes: np.ndarray) -> None:
    if codes.dtype != np.uint8:
        raise TypeError(f"codes 必须是 uint8，实际为 {codes.dtype}")
    if codes.shape[-1] % 4 != 0:
        raise ValueError("最后一维必须是 4 的倍数")
    if codes.size and int(codes.max()) > 3:
        raise ValueError("2-bit code 必须位于 [0,3]")


def pack_2bit_codes(codes: np.ndarray) -> np.ndarray:
    """将最后一维每 4 个 2-bit code 打包为 1 个 uint8。"""
    codes = np.ascontiguousarray(codes, dtype=np.uint8)
    validate_w2_shape(codes)
    packed = codes[..., 0::4] | (codes[..., 1::4] << np.uint8(2))
    packed |= (codes[..., 2::4] << np.uint8(4)) | (codes[..., 3::4] << np.uint8(6))
    return np.ascontiguousarray(packed, dtype=np.uint8)


def unpack_2bit_codes(packed: np.ndarray) -> np.ndarray:
    """将 uint8 还原为最后一维连续的 2-bit code。"""
    packed = np.ascontiguousarray(packed, dtype=np.uint8)
    out = np.empty(packed.shape[:-1] + (packed.shape[-1] * 4,), dtype=np.uint8)
    out[..., 0::4] = packed & np.uint8(0x03)
    out[..., 1::4] = (packed >> np.uint8(2)) & np.uint8(0x03)
    out[..., 2::4] = (packed >> np.uint8(4)) & np.uint8(0x03)
    out[..., 3::4] = (packed >> np.uint8(6)) & np.uint8(0x03)
    return out


def pack_zn_2bit_codes(codes: np.ndarray) -> np.ndarray:
    """将逻辑 `[...,N,K]` W2 code 转为 packed zN `[...,N/32,K/16,16,8]`。"""
    codes = np.ascontiguousarray(codes, dtype=np.uint8)
    validate_w2_shape(codes)
    if codes.ndim < 2:
        raise ValueError("codes 至少需要 N、K 两维")

    n, k = codes.shape[-2:]
    if n % ZN_N0 != 0:
        raise ValueError(f"N 必须是 {ZN_N0} 的倍数")
    if k % ZN_K0 != 0:
        raise ValueError(f"K 必须是 {ZN_K0} 的倍数")

    prefix = codes.shape[:-2]
    dims = tuple(range(len(prefix)))
    logical_kn = np.swapaxes(codes, -2, -1)
    zn_codes = logical_kn.reshape(prefix + (k // ZN_K0, ZN_K0, n // ZN_N0, ZN_N0))
    zn_codes = zn_codes.transpose(dims + (len(prefix) + 2, len(prefix), len(prefix) + 1, len(prefix) + 3))
    return pack_2bit_codes(zn_codes)


def unpack_zn_2bit_codes(packed: np.ndarray) -> np.ndarray:
    """将 packed zN W2 code 还原为逻辑 `[...,N,K]`。"""
    packed = np.ascontiguousarray(packed, dtype=np.uint8)
    if packed.ndim < 4:
        raise ValueError("packed zN 末四维必须是 [N/32,K/16,16,8]")
    if packed.shape[-2] != ZN_K0 or packed.shape[-1] != ZN_N0 // 4:
        raise ValueError(f"packed zN 最后两维必须是 [{ZN_K0},{ZN_N0 // 4}]")

    prefix = packed.shape[:-4]
    dims = tuple(range(len(prefix)))
    n_blocks, k_blocks = packed.shape[-4:-2]
    zn_codes = unpack_2bit_codes(packed)
    logical_kn = zn_codes.transpose(dims + (len(prefix) + 1, len(prefix) + 2, len(prefix), len(prefix) + 3))
    logical_kn = logical_kn.reshape(prefix + (k_blocks * ZN_K0, n_blocks * ZN_N0))
    return np.ascontiguousarray(np.swapaxes(logical_kn, -2, -1))


def reshape_codes_by_codebook(codes: np.ndarray) -> np.ndarray:
    """将逻辑 code 转为 `[...,N/32,K/32,32,32]`，末两维为 N、K。"""
    codes = np.ascontiguousarray(codes, dtype=np.uint8)
    validate_w2_shape(codes)
    if codes.ndim < 2:
        raise ValueError("codes 至少需要 N、K 两维")

    n, k = codes.shape[-2:]
    if n % CODEBOOK_N != 0:
        raise ValueError(f"N 必须是 {CODEBOOK_N} 的倍数")
    if k % CODEBOOK_K != 0:
        raise ValueError(f"K 必须是 {CODEBOOK_K} 的倍数")

    prefix = codes.shape[:-2]
    dims = tuple(range(len(prefix)))
    grouped = codes.reshape(prefix + (n // CODEBOOK_N, CODEBOOK_N, k // CODEBOOK_K, CODEBOOK_K))
    return np.ascontiguousarray(
        grouped.transpose(dims + (len(prefix), len(prefix) + 2, len(prefix) + 1, len(prefix) + 3))
    )


def restore_codes_from_codebook_groups(grouped: np.ndarray) -> np.ndarray:
    """将 `[...,N/32,K/32,32,32]` 还原为逻辑 `[...,N,K]`。"""
    grouped = np.ascontiguousarray(grouped)
    if grouped.ndim < 4:
        raise ValueError("grouped code 末四维必须是 [N/32,K/16,32,16]")
    if grouped.shape[-2:] != (CODEBOOK_N, CODEBOOK_K):
        raise ValueError(f"grouped code 最后两维必须是 [{CODEBOOK_N},{CODEBOOK_K}]")

    prefix = grouped.shape[:-4]
    dims = tuple(range(len(prefix)))
    n_groups, k_blocks = grouped.shape[-4:-2]
    logical = grouped.transpose(dims + (len(prefix), len(prefix) + 2, len(prefix) + 1, len(prefix) + 3))
    return np.ascontiguousarray(logical.reshape(prefix + (n_groups * CODEBOOK_N, k_blocks * CODEBOOK_K)))


def build_pair_lut(levels: np.ndarray) -> np.ndarray:
    """将 4 个 level 展开为 16 项 pair LUT，输出形状为 `[...,16,2]`。"""
    if levels.shape[-1] != 4:
        raise ValueError("levels 最后一维必须包含 4 个值")
    pair_index = np.arange(16, dtype=np.uint8)
    first = np.take(levels, pair_index & np.uint8(0x03), axis=-1)
    second = np.take(levels, pair_index >> np.uint8(2), axis=-1)
    return np.ascontiguousarray(np.stack((first, second), axis=-1))


def validate_fp4_codes(codes: np.ndarray) -> None:
    if codes.dtype != np.uint8:
        raise TypeError(f"codes must be uint8, got {codes.dtype}")
    if codes.size and int(codes.max()) > 15:
        raise ValueError("E2M1 code must be in [0,15]")


def pack_nibbles(codes: np.ndarray) -> np.ndarray:
    """Pack adjacent E2M1 codes; the earlier element occupies the low nibble."""
    codes = np.ascontiguousarray(codes, dtype=np.uint8)
    validate_fp4_codes(codes)
    if codes.shape[-1] % 2:
        raise ValueError("the last dimension must be even")
    return np.ascontiguousarray(codes[..., 0::2] | (codes[..., 1::2] << np.uint8(4)), dtype=np.uint8)


def unpack_nibbles(packed: np.ndarray) -> np.ndarray:
    packed = np.ascontiguousarray(packed, dtype=np.uint8)
    out = np.empty(packed.shape[:-1] + (packed.shape[-1] * 2,), dtype=np.uint8)
    out[..., 0::2] = packed & np.uint8(0x0F)
    out[..., 1::2] = packed >> np.uint8(4)
    return out


def pack_zn_fp4(codes: np.ndarray) -> np.ndarray:
    """Convert logical ``[...,N,K]`` codes to ``[...,N/32,K/16,16,16]`` packed zN."""
    codes = np.ascontiguousarray(codes, dtype=np.uint8)
    validate_fp4_codes(codes)
    if codes.ndim < 2:
        raise ValueError("codes must have at least N and K dimensions")

    n, k = codes.shape[-2:]
    if n % ZN_N0:
        raise ValueError(f"N must be divisible by {ZN_N0}")
    if k % ZN_K0:
        raise ValueError(f"K must be divisible by {ZN_K0}")

    prefix = codes.shape[:-2]
    dims = tuple(range(len(prefix)))
    logical_kn = np.swapaxes(codes, -2, -1)
    zn = logical_kn.reshape(prefix + (k // ZN_K0, ZN_K0, n // ZN_N0, ZN_N0))
    zn = zn.transpose(dims + (len(prefix) + 2, len(prefix), len(prefix) + 1, len(prefix) + 3))
    return pack_nibbles(zn)


def unpack_zn_fp4(packed: np.ndarray) -> np.ndarray:
    """Restore logical ``[...,N,K]`` E2M1 codes from packed zN."""
    packed = np.ascontiguousarray(packed, dtype=np.uint8)
    if packed.ndim < 4:
        raise ValueError("packed zN must end in [N/32,K/16,16,16]")
    if packed.shape[-2:] != (ZN_K0, ZN_N0 // 2):
        raise ValueError(f"packed zN must end in [{ZN_K0},{ZN_N0 // 2}]")

    prefix = packed.shape[:-4]
    dims = tuple(range(len(prefix)))
    n_blocks, k_blocks = packed.shape[-4:-2]
    zn = unpack_nibbles(packed)
    logical_kn = zn.transpose(dims + (len(prefix) + 1, len(prefix) + 2, len(prefix), len(prefix) + 3))
    logical_kn = logical_kn.reshape(prefix + (k_blocks * ZN_K0, n_blocks * ZN_N0))
    return np.ascontiguousarray(np.swapaxes(logical_kn, -2, -1))


def decode_e2m1(codes: np.ndarray) -> np.ndarray:
    codes = np.asarray(codes, dtype=np.uint8)
    validate_fp4_codes(codes)
    return E2M1_VALUES[codes]


def encode_e2m1_as_e4m3(codes: np.ndarray) -> np.ndarray:
    """Convert E2M1 codes to equal-valued E4M3 bytes, preserving signed zero."""
    codes = np.asarray(codes, dtype=np.uint8)
    validate_fp4_codes(codes)
    return np.ascontiguousarray(E2M1_TO_E4M3_BITS[codes], dtype=np.uint8)


def build_fp4_to_fp8_lut() -> np.ndarray:
    """Return [low[256], high[256]] bytes indexed by the full packed byte."""
    packed = np.arange(FP4_LUT_HALF_BYTES, dtype=np.uint8)
    return np.concatenate(
        (
            encode_e2m1_as_e4m3(packed & np.uint8(0x0F)),
            encode_e2m1_as_e4m3(packed >> np.uint8(4)),
        )
    )


def gather_packed_fp4_to_e4m3(packed: np.ndarray) -> np.ndarray:
    """Reference for two B8 gathers followed by a low/high interleaved store."""
    packed = np.ascontiguousarray(packed, dtype=np.uint8)
    table = build_fp4_to_fp8_lut()
    out = np.empty(packed.shape[:-1] + (packed.shape[-1] * 2,), dtype=np.uint8)
    out[..., 0::2] = table[:FP4_LUT_HALF_BYTES][packed]
    out[..., 1::2] = table[FP4_LUT_HALF_BYTES:][packed]
    return out


def decode_e4m3fn(bits: np.ndarray) -> np.ndarray:
    """Decode finite E4M3FN bit patterns to float32."""
    bits = np.asarray(bits, dtype=np.uint8)
    sign = np.where((bits & np.uint8(0x80)) != 0, -1.0, 1.0).astype(np.float32)
    exponent = ((bits >> np.uint8(3)) & np.uint8(0x0F)).astype(np.int32)
    mantissa = (bits & np.uint8(0x07)).astype(np.float32)

    subnormal = (mantissa / np.float32(8.0)) * np.float32(2.0**-6)
    normal = (np.float32(1.0) + mantissa / np.float32(8.0)) * np.exp2(exponent - 7).astype(np.float32)
    value = np.where(exponent == 0, subnormal, normal).astype(np.float32)
    if np.any((exponent == 15) & (mantissa == 7)):
        value = np.where((exponent == 15) & (mantissa == 7), np.nan, value)
    return sign * value


def decode_e8m0(codes: np.ndarray) -> np.ndarray:
    codes = np.asarray(codes, dtype=np.uint8)
    if np.any(codes == np.uint8(0xFF)):
        raise ValueError("0xFF is reserved and is not emitted by this generator")
    return np.exp2(codes.astype(np.int32) - 127).astype(np.float32)


def expand_mx_scale(scale_codes: np.ndarray) -> np.ndarray:
    """Expand one E8M0 scale per K32 group along the final K dimension."""
    return np.repeat(decode_e8m0(scale_codes), MX_SCALE_GROUP, axis=-1)


def validate_conversion() -> None:
    codes = np.arange(16, dtype=np.uint8)
    converted = decode_e4m3fn(encode_e2m1_as_e4m3(codes))
    expected = decode_e2m1(codes)
    if not np.array_equal(converted, expected) or not np.array_equal(np.signbit(converted), np.signbit(expected)):
        raise AssertionError("E2M1 -> E4M3 conversion check failed")

    packed = np.arange(FP4_LUT_HALF_BYTES, dtype=np.uint8)
    actual = decode_e4m3fn(gather_packed_fp4_to_e4m3(packed))
    expected = decode_e2m1(unpack_nibbles(packed))
    if not np.array_equal(actual, expected) or not np.array_equal(np.signbit(actual), np.signbit(expected)):
        raise AssertionError("packed E2M1 -> E4M3 gather check failed")


def interleave_gate_up(data: np.ndarray, axis: int, block_size: int = 32) -> np.ndarray:
    """把指定轴的 [Gate,Up] 两半改为 Gate块、Up块交错；块内次序不变。

    对逻辑权重使用 block_size=32；对已经按 N32 分组的 LUT 使用 block_size=1。
    两者必须使用相同的 N32 块次序，K16 码表分组保持不变。
    """
    count = data.shape[axis]
    if block_size <= 0 or count % (2 * block_size):
        raise ValueError("Gate/Up 两半必须分别包含完整的块")
    blocks = np.arange(count).reshape(2, count // (2 * block_size), block_size)
    order = blocks.transpose(1, 0, 2).reshape(-1)
    return np.ascontiguousarray(np.take(data, order, axis=axis))


def finite_fp32(data: np.ndarray, name: str) -> np.ndarray:
    values = np.ascontiguousarray(data, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} 包含 NaN/Inf")
    return values


def round_bf16(data: np.ndarray) -> np.ndarray:
    """BF16 RNE 舍入后转回 FP32，便于 CPU 继续计算。"""
    with np.errstate(over="ignore", invalid="ignore"):
        values = finite_fp32(data, "BF16 input").astype(BF16).astype(np.float32)
    return finite_fp32(values, "BF16 rounded value")


def swiglu(z: np.ndarray, variant: int = 0) -> np.ndarray:
    """输入逻辑 [M,2H] FP32 MatMul1 结果，内部保留随路 BF16 舍入边界。"""
    if z.ndim != 2 or z.shape[1] == 0 or z.shape[1] % 64:
        raise ValueError("MatMul1 结果必须为 [M,N]，N 是 64 的正整数倍")
    if variant not in (0, 1, 2):
        raise ValueError("swigluVariant 必须为 0、1 或 2")
    gate, up = np.split(round_bf16(z), 2, axis=1)
    if variant == 1:
        gate = np.minimum(gate, np.float32(10.0))
        up = np.clip(up, np.float32(-10.0), np.float32(10.0))
    # 大负 gate 的 exp 可以溢出为 +Inf，此时 gate / Inf 为 -0，仍是有效结果。
    with np.errstate(over="ignore", under="ignore"):
        denominator = np.float32(1.0) + np.exp(-gate)
        if variant == 2:
            gate_tanh = np.float32(4.0) * np.tanh(gate / np.float32(4.0))
            up_tanh = np.float32(25.0) * np.tanh(up / np.float32(25.0))
            h = (gate_tanh * (np.float32(1.0) / denominator)) * up_tanh
        else:
            h = (gate / denominator) * up
    return finite_fp32(h, "SwiGLU output")


def quantize_h(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """H -> BF16 -> 动态 E8M0 -> BF16 乘倒数 -> E4M3；不做高低两路拆分。"""
    data = round_bf16(data)
    if data.ndim != 2 or data.shape[1] == 0 or data.shape[1] % MX_SCALE_GROUP:
        raise ValueError("H 必须为二维矩阵，列数是 32 的正整数倍")
    grouped = data.reshape(data.shape[0], data.shape[1] // MX_SCALE_GROUP, MX_SCALE_GROUP)
    amax = np.max(np.abs(grouped), axis=-1)

    # 448 = 1.75 * 2^8。直接比较 BF16 指数/尾数，避免 log2 在边界选错档。
    bits = np.ascontiguousarray(amax).view(np.uint32)
    exponent = ((bits >> 23) & np.uint32(255)).astype(np.int32)
    codes = exponent - 8 + ((bits & np.uint32(0x7FFFFF)) > np.uint32(0x600000))
    codes = np.maximum(codes, 1)  # 限制倒数在 BF16 可表示的有限范围内。
    codes = np.where(amax == 0, 127, codes)
    inverse = np.ldexp(np.ones_like(amax), 127 - codes)

    # 设备在 BF16 寄存器中做乘法，保留这一舍入，再进行 FP8 RNE/SAT 转换。
    scaled = round_bf16(grouped * inverse[..., None])
    scaled = np.clip(scaled, -E4M3FN_MAX, E4M3FN_MAX)
    h_fp8 = np.ascontiguousarray(scaled.reshape(data.shape).astype(FP8))
    # Q=0 has canonical byte 0, including negative zero and FP8 underflow.
    raw = h_fp8.view(np.uint8)
    raw[(raw & np.uint8(0x7F)) == 0] = 0
    return h_fp8, np.ascontiguousarray(codes.astype(np.uint8))


def dequantize_h(h: np.ndarray, scale: np.ndarray) -> np.ndarray:
    if h.ndim != 2 or h.shape[1] == 0 or h.shape[1] % MX_SCALE_GROUP:
        raise ValueError("H FP8 形状必须为 [M,H]，H 是 32 的正整数倍")
    expected = (h.shape[0], h.shape[1] // MX_SCALE_GROUP)
    if scale.shape != expected or scale.dtype != np.uint8:
        raise ValueError(f"H scale 必须为 {expected} uint8")
    if np.any(scale == 255):
        raise ValueError("E8M0 0xFF 表示 NaN，不能作为有效 scale")
    h_fp8 = h.view(FP8) if h.dtype == np.uint8 else h.astype(FP8, copy=False)
    values = finite_fp32(h_fp8, "H FP8")
    scale_values = np.ldexp(np.ones(expected, dtype=np.float32), scale.astype(np.int32) - 127)
    with np.errstate(over="ignore", invalid="ignore"):
        output = values.reshape(expected + (MX_SCALE_GROUP,)) * scale_values[..., None]
    return finite_fp32(output.reshape(h.shape), "H dequantized")


def read_exact(path: Path, dtype, shape: tuple[int, ...]) -> np.ndarray:
    expected_bytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(f"{path} 包含 {actual_bytes} 字节，预期 {expected_bytes} 字节")
    return np.fromfile(path, dtype=dtype).reshape(shape)


MX_SCALE_GROUP = 32
E4M3FN_MAX = np.float32(448.0)
E8M0_EXP_BIAS = 127
FP8 = ml_dtypes.float8_e4m3fn
BF16 = ml_dtypes.bfloat16
STAGE_GATE_W2 = 1 << 0
STAGE_GATE_W4 = 1 << 1
STAGE_DOWN_W2 = 1 << 2
STAGE_DOWN_W4 = 1 << 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate mixed 2+2, 2+4 and 4+4 expert inputs and final BF16 output golden"
    )
    parser.add_argument("G", type=int, help="expert count, >= 1")
    parser.add_argument("K", type=int, help="GateUp reduction K, multiple of 64")
    parser.add_argument("N", type=int, help="Gate+Up total width, multiple of 128")
    parser.add_argument("D", type=int, help="Down output width, multiple of 32")
    parser.add_argument("--group-list", required=True, help="comma-separated non-cumulative M_i")
    parser.add_argument(
        "--is-gate-up-weight-w4",
        dest="gate_up_weight_is_w4",
        required=True,
        help="comma-separated Gate/Up 0/1 routes",
    )
    parser.add_argument(
        "--is-down-weight-w4",
        dest="down_weight_is_w4",
        required=True,
        help="comma-separated Down 0/1 routes",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--swiglu-variant", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument(
        "--x-mode",
        choices=("normal", "zero"),
        default="normal",
        help="normal random activation or exact zero activation",
    )
    parser.add_argument("--inputs-only", action="store_true", help="skip golden computation and output files")
    return parser.parse_args()


def parse_int_list(text: str, count: int, name: str) -> np.ndarray:
    parts = [part.strip() for part in text.split(",")]
    if len(parts) != count or any(not part for part in parts):
        raise ValueError(f"{name} must contain exactly {count} comma-separated integers")
    try:
        return np.asarray([int(part) for part in parts], dtype=np.int64)
    except ValueError as error:
        raise ValueError(f"invalid {name}: {text!r}") from error


def validate_case(
    g: int,
    k: int,
    n: int,
    d: int,
    group_list: np.ndarray,
    gate_up_weight_is_w4: np.ndarray,
    down_weight_is_w4: np.ndarray,
) -> None:
    if g < 1:
        raise ValueError(f"G must be >= 1, got {g}")
    if k <= 0 or k % 64:
        raise ValueError(f"K must be a positive multiple of 64, got {k}")
    if n <= 0 or n % 128:
        raise ValueError(f"N must be a positive multiple of 128, got {n}")
    if d <= 0 or d % 32:
        raise ValueError(f"D must be a positive multiple of 32, got {d}")
    if np.any(group_list < 0) or int(group_list.sum()) == 0:
        raise ValueError("group_list must be non-negative and contain at least one token")
    if np.any((gate_up_weight_is_w4 != 0) & (gate_up_weight_is_w4 != 1)):
        raise ValueError("is_gate_up_weight_w4 entries must be 0 or 1")
    if np.any((down_weight_is_w4 != 0) & (down_weight_is_w4 != 1)):
        raise ValueError("is_down_weight_w4 entries must be 0 or 1")
    invalid = np.flatnonzero((gate_up_weight_is_w4 == 1) & (down_weight_is_w4 == 0))
    if invalid.size:
        raise ValueError(f"invalid 4+2 route at experts {invalid.tolist()}")


def pack_weight_w4_bitmap(values: np.ndarray) -> np.ndarray:
    words = np.zeros((values.size + 31) // 32, dtype=np.uint32)
    for index, value in enumerate(values):
        if int(value):
            words[index >> 5] |= np.uint32(1) << np.uint32(index & 31)
    return words


def compute_stage_mask(
    group_list: np.ndarray,
    gate_up_weight_is_w4: np.ndarray,
    down_weight_is_w4: np.ndarray,
) -> int:
    stage_mask = 0
    for group_m, gate_route, down_route in zip(group_list, gate_up_weight_is_w4, down_weight_is_w4):
        if int(group_m) == 0:
            continue
        stage_mask |= STAGE_GATE_W4 if int(gate_route) else STAGE_GATE_W2
        stage_mask |= STAGE_DOWN_W4 if int(down_route) else STAGE_DOWN_W2
    return stage_mask


def quantize_mxfp8(data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grouped = np.ascontiguousarray(data, dtype=np.float32).reshape(data.shape[0], -1, MX_SCALE_GROUP)
    amax = np.max(np.abs(grouped), axis=-1)
    ratio = np.maximum(amax / E4M3FN_MAX, np.finfo(np.float32).tiny)
    exponent = np.ceil(np.log2(ratio)).astype(np.int32)
    exponent = np.where(amax == 0.0, 0, exponent)
    exponent = np.clip(exponent, -126, 127)
    scale = np.exp2(exponent.astype(np.float32)).astype(np.float32)
    normalized = np.clip(grouped / scale[..., None], -E4M3FN_MAX, E4M3FN_MAX)
    fp8 = np.ascontiguousarray(normalized.reshape(data.shape).astype(FP8))
    codes = np.ascontiguousarray((exponent + E8M0_EXP_BIAS).astype(np.uint8))
    dequant = fp8.astype(np.float32).reshape(grouped.shape) * scale[..., None]
    return fp8, codes, np.ascontiguousarray(dequant.reshape(data.shape))


def random_e8m0_scale(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    exponent = rng.integers(-4, -1, size=shape, dtype=np.int16)
    return np.ascontiguousarray(exponent + E8M0_EXP_BIAS, dtype=np.uint8)


def make_w2_weight(
    rng: np.random.Generator, out_n: int, red_k: int, gate_up_interleave: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_groups = out_n // CODEBOOK_N
    k_groups = red_k // CODEBOOK_K
    scales = rng.uniform(0.0625, 0.25, size=(n_groups, k_groups, 1)).astype(np.float32)
    base = np.asarray([-1.5, -0.5, 0.5, 1.5], dtype=np.float32)
    levels = np.ascontiguousarray((scales * base).astype(FP8))
    codes = rng.integers(0, 4, size=(out_n, red_k), dtype=np.uint8)

    device_codes = interleave_gate_up(codes, axis=0) if gate_up_interleave else codes
    device_levels = interleave_gate_up(levels, axis=0, block_size=1) if gate_up_interleave else levels
    packed = pack_zn_2bit_codes(device_codes)
    table = build_pair_lut(device_levels).reshape(n_groups, k_groups, 32)

    grouped_codes = reshape_codes_by_codebook(codes)
    grouped_weight = np.take_along_axis(levels[..., None, None, :], grouped_codes[..., None], axis=-1)[..., 0]
    dequant = restore_codes_from_codebook_groups(grouped_weight).astype(np.float32)
    return (
        np.ascontiguousarray(packed),
        np.ascontiguousarray(table),
        np.ascontiguousarray(dequant),
    )


def make_w4_weight(
    rng: np.random.Generator, out_n: int, red_k: int, gate_up_interleave: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    codes = rng.integers(0, 16, size=(out_n, red_k), dtype=np.uint8)
    scale = random_e8m0_scale(rng, (out_n, red_k // MX_SCALE_GROUP))
    device_codes = interleave_gate_up(codes, axis=0) if gate_up_interleave else codes
    device_scale = interleave_gate_up(scale, axis=0) if gate_up_interleave else scale
    packed = pack_zn_fp4(device_codes)
    dequant = decode_e2m1(codes) * expand_mx_scale(scale)
    return (
        np.ascontiguousarray(packed),
        np.ascontiguousarray(device_scale),
        np.ascontiguousarray(dequant),
    )


def append_array(handle, value: np.ndarray) -> int:
    contiguous = np.ascontiguousarray(value)
    contiguous.tofile(handle)
    return int(contiguous.nbytes)


def generate(
    g: int,
    k: int,
    n: int,
    d: int,
    group_list: np.ndarray,
    gate_up_weight_is_w4: np.ndarray,
    down_weight_is_w4: np.ndarray,
    seed: int,
    x_mode: str = "normal",
    swiglu_variant: int = 0,
    inputs_only: bool = False,
    root: Path = Path("."),
) -> None:
    validate_case(g, k, n, d, group_list, gate_up_weight_is_w4, down_weight_is_w4)
    if swiglu_variant not in (0, 1, 2):
        raise ValueError("swiglu_variant must be 0, 1 or 2")
    validate_conversion()
    total_m = int(group_list.sum())
    hidden = n // 2
    input_dir = root / "input"
    output_dir = root / "output"
    input_dir.mkdir(parents=True, exist_ok=True)
    if not inputs_only:
        output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    if x_mode not in ("normal", "zero"):
        raise ValueError("x_mode must be normal or zero")
    x_source = (
        np.zeros((total_m, k), dtype=np.float32)
        if x_mode == "zero"
        else rng.standard_normal((total_m, k), dtype=np.float32)
    )
    x, x_scale, x_f32 = quantize_mxfp8(x_source)
    del x_source
    if inputs_only:
        del x_f32
    # uint64 stores a normalized FP32 coefficient in its low 32 bits.
    # W4 routes ignore the corresponding coefficient but keep their [G,N] row.
    supported_scales = np.asarray([0.5, 0.75, 1.0, 1.25, 1.5, 2.0], dtype=np.float32)
    gate_up_norm_scale_f32 = rng.choice(supported_scales, size=(g, n))
    down_norm_scale_f32 = rng.choice(supported_scales, size=(g, d))
    gate_up_norm_scale = gate_up_norm_scale_f32.view(np.uint32).astype(np.uint64)
    down_norm_scale = down_norm_scale_f32.view(np.uint32).astype(np.uint64)
    golden_gate_up = None if inputs_only else np.empty((total_m, n), dtype=np.float32)
    gate_up_weight_offsets, gate_up_weight_aux_offsets = [0], [0]

    with (
        (input_dir / "input_gate_up_weight.bin").open("wb") as weight_file,
        (input_dir / "input_gate_up_weight_aux.bin").open("wb") as table_file,
    ):
        row_begin = 0
        for expert_id, group_m_value in enumerate(group_list):
            print(
                f"GateUp expert {expert_id + 1}/{g}, M_i={int(group_m_value)}, "
                f"W{4 if int(gate_up_weight_is_w4[expert_id]) else 2}",
                flush=True,
            )
            if int(gate_up_weight_is_w4[expert_id]):
                packed, table, dequant_weight = make_w4_weight(rng, n, k, True)
            else:
                packed, table, dequant_weight = make_w2_weight(rng, n, k, True)
            gate_up_weight_offsets.append(gate_up_weight_offsets[-1] + append_array(weight_file, packed))
            gate_up_weight_aux_offsets.append(gate_up_weight_aux_offsets[-1] + append_array(table_file, table))

            group_m = int(group_m_value)
            row_end = row_begin + group_m
            if group_m and not inputs_only:
                golden_gate_up[row_begin:row_end] = x_f32[row_begin:row_end] @ dequant_weight.T
                if not int(gate_up_weight_is_w4[expert_id]):
                    golden_gate_up[row_begin:row_end] = (
                        (golden_gate_up[row_begin:row_end] * gate_up_norm_scale_f32[expert_id])
                        .astype(BF16)
                        .astype(np.float32)
                    )
            row_begin = row_end

    hidden_f32 = golden_down = None
    if not inputs_only:
        quantized_hidden, hidden_scale = quantize_h(swiglu(golden_gate_up, swiglu_variant))
        # Keep stage goldens outside the input ABI, for optional kernel debugging.
        np.ascontiguousarray(golden_gate_up.astype(BF16)).tofile(output_dir / "golden_gate_up_bf16.bin")
        quantized_hidden.tofile(output_dir / "golden_hidden_fp8.bin")
        hidden_scale.tofile(output_dir / "golden_hidden_scale.bin")
        hidden_f32 = dequantize_h(quantized_hidden, hidden_scale)
        golden_down = np.empty((total_m, d), dtype=np.float32)
    down_weight_offsets, down_weight_aux_offsets = [0], [0]

    with (
        (input_dir / "input_down_weight.bin").open("wb") as weight_file,
        (input_dir / "input_down_weight_aux.bin").open("wb") as table_file,
    ):
        row_begin = 0
        for expert_id, group_m_value in enumerate(group_list):
            print(
                f"Down expert {expert_id + 1}/{g}, M_i={int(group_m_value)}, "
                f"W{4 if int(down_weight_is_w4[expert_id]) else 2}",
                flush=True,
            )
            if int(down_weight_is_w4[expert_id]):
                packed, table, dequant_weight = make_w4_weight(rng, d, hidden, False)
            else:
                packed, table, dequant_weight = make_w2_weight(rng, d, hidden, False)
            down_weight_offsets.append(down_weight_offsets[-1] + append_array(weight_file, packed))
            down_weight_aux_offsets.append(down_weight_aux_offsets[-1] + append_array(table_file, table))

            group_m = int(group_m_value)
            row_end = row_begin + group_m
            if group_m and not inputs_only:
                golden_down[row_begin:row_end] = hidden_f32[row_begin:row_end] @ dequant_weight.T
                if not int(down_weight_is_w4[expert_id]):
                    golden_down[row_begin:row_end] *= down_norm_scale_f32[expert_id]
            row_begin = row_end

    is_gate_up_weight_w4 = pack_weight_w4_bitmap(gate_up_weight_is_w4)
    is_down_weight_w4 = pack_weight_w4_bitmap(down_weight_is_w4)
    stage_mask = compute_stage_mask(group_list, gate_up_weight_is_w4, down_weight_is_w4)
    group_list.astype(np.int64, copy=False).tofile(input_dir / "input_group_list.bin")
    x.tofile(input_dir / "input_x.bin")
    x_scale.tofile(input_dir / "input_x_scale.bin")
    gate_up_norm_scale.tofile(input_dir / "input_gate_up_norm_scale.bin")
    down_norm_scale.tofile(input_dir / "input_down_norm_scale.bin")
    is_gate_up_weight_w4.tofile(input_dir / "input_is_gate_up_weight_w4.bin")
    is_down_weight_w4.tofile(input_dir / "input_is_down_weight_w4.bin")
    if not inputs_only:
        golden_down.tofile(output_dir / "golden_output_fp32.bin")
        np.ascontiguousarray(golden_down.astype(BF16)).tofile(output_dir / "golden_output.bin")

    metadata = {
        "experts": g,
        "group_list": group_list.tolist(),
        "group_list_semantics": "non-cumulative M_i",
        "total_m": total_m,
        "k": k,
        "n": n,
        "hidden": hidden,
        "d": d,
        "is_gate_up_weight_w4": gate_up_weight_is_w4.tolist(),
        "is_down_weight_w4": down_weight_is_w4.tolist(),
        "valid_routes": {"00": "W2+W2", "01": "W2+W4", "11": "W4+W4"},
        "weight_w4_bitmap_layout": "uint32 little-endian words; expert i is bit (i&31) of word (i>>5)",
        "weight_w4_bitmap_words": int(is_gate_up_weight_w4.size),
        "active_stage_mask": stage_mask,
        "gate_up_weight_offsets": gate_up_weight_offsets,
        "gate_up_weight_aux_offsets": gate_up_weight_aux_offsets,
        "down_weight_offsets": down_weight_offsets,
        "down_weight_aux_offsets": down_weight_aux_offsets,
        "x_shape": [total_m, k],
        "x_dtype": "float8_e4m3fn",
        "x_scale_shape": [total_m, k // 64, 2],
        "x_scale_dtype": "float8_e8m0",
        "output_shape": [total_m, d],
        "output_dtype": "bfloat16",
        "seed": seed,
        "x_mode": x_mode,
        "swiglu_variant": swiglu_variant,
        "stage_golden_gate_up_layout": "logical [Gate, Up], BF16",
        "stage_golden_hidden_layout": "[M,N/2] E4M3FN; scale [M,N/64] E8M0",
    }
    (input_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    routes = [f"{int(gate_up_weight_is_w4[i])}{int(down_weight_is_w4[i])}" for i in range(g)]
    print(f"group_list: {group_list.tolist()} (T={total_m})")
    print(f"routes:     {routes}")
    print(f"swigluVariant: {swiglu_variant}")
    print(f"stage mask: 0x{stage_mask:x} (GateW2/W4,DownW2/W4 bits 0..3)")
    print(f"W4 bitmap bytes: {is_gate_up_weight_w4.nbytes} each")
    print(f"Gate W/table bytes: {gate_up_weight_offsets[-1]}/{gate_up_weight_aux_offsets[-1]}")
    print(f"Down W/table bytes: {down_weight_offsets[-1]}/{down_weight_aux_offsets[-1]}")
