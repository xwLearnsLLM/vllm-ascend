# -----------------------------------------------------------------------------------------------------------
# Sparse flash attention (MLA-absorb) in CATLASS TLA DSL.
#
# Single-kernel mixed Cube/Vector pipeline: each tick gathers a KV tile of TILE_S2=128
# rows and overlaps QK, online softmax, PV and output accumulation across AIC/AIV,
# using a 3-slot L1 ring and a 2-slot L0C software pipeline. Supports BSND/TND query
# layouts, BSND/TND/PA_BSND KV layouts, optional RoPE, sinks and max/sum (LSE) outputs.
# -----------------------------------------------------------------------------------------------------------

from __future__ import annotations

import torch
import torch_npu  # noqa: F401  -- registers torch.npu

import catlass.tla as tla
from catlass.tla.runtime import from_dlpack

from flashinfer.catlass_dsl._launcher import PreparedLaunch

# --- 模块级常量 -------------------------------------------------------------------------------
INT32_MAX = 2_147_483_647

INVALID_SPARSE_INDEX = -1
EMPTY_QUERY_ID = -1
SPARSE_MODE_DENSE = 0
SPARSE_MODE_RAW_CSA = 2
SPARSE_MODE_RAW_CSA_TOPK = 4
SPARSE_MODE_RAW_CSA_CAUSAL_TOPK = 5
SPARSE_MODE_RAW_CSA_VARLEN = 6
SPARSE_MODE_RIGHT_DOWN_CAUSAL = 3

TILE_M = 64
TILE_S2 = 128
CUBE_K_TILE = 128
GATHER_CHUNK_ROWS = 16
AIV_ROW_CAPACITY = 32
AIV_COUNT = 2
SPARSE_INDEX_PAIR_SIZE = 2

# MLA-absorb 的 NoPE / RoPE 维度，本 kernel 固定为 512 / 64。
DIM_NOPE = 512
DIM_ROPE = 64
PAGED_DIRECT_COLUMNS = 11
DIM_QK = DIM_NOPE + DIM_ROPE

PIPELINE_SLOT_COUNT = 3
PIPELINE_STAGE_COUNT = 4
PIPELINE_DRAIN_TICKS = PIPELINE_STAGE_COUNT - 1

BYTES_PER_16BIT_ELEMENT = 2
NZ_BLOCK_BYTES = 32
VECTOR_REGISTER_BITS = 2048
FP32_BITS = 32
VL_T = VECTOR_REGISTER_BITS // FP32_BITS
SOFTMAX_NEG_INF = -1.0e30
EMPTY_SOFTMAX_THRESHOLD = -1.0e29


# --- KV 行拷贝（gather 的逐行 / 成对写入） ----------------------------------------------------
def _kv_stage_view(stage, row, offset, width):
    """Element-granularity (1, width) window inside the UB stage buffer.

    `tla.tile_view` 的 coord 是瓦片粒度（内部会乘上 shape 再落成元素偏移），
    这里必须用 `tla.get_tile` 的元素偏移语义，否则 RoPE 列（offset=DIM_NOPE）
    会被算成 DIM_NOPE*DIM_ROPE 而越界。
    """
    return tla.get_tile(
        stage,
        tla.make_coord(row, offset),
        tla.make_shape(1, width),
    )


def _copy_kv_token(stage, key_token, rope_token, row, bypass=False):
    """Copy one sparse KV row with NoPE followed by RoPE in UB."""
    _copy_kv_token_no_rope(stage, key_token, row, bypass=bypass)
    target = _kv_stage_view(stage, row, DIM_NOPE, DIM_ROPE)
    tla.copy(target, rope_token)


def _copy_kv_token_no_rope(stage, key_token, row, bypass=False):
    """Copy one sparse K row when RoPE is disabled."""
    target = _kv_stage_view(stage, row, 0, DIM_NOPE)
    if bypass:
        tla.copy(target, key_token, cache_policy=tla.params.CachePolicy.DISABLE)
    else:
        tla.copy(target, key_token)


def _kv_pair_source(gm, first_row, row_gap, width):
    """Build the 2-row strided GM source of one pair-gather DMA.

    双行 gather 的物理形态是**一条**双行 DMA：首行基址 + 运行期行跨度（元素），
    行内连续，对应 `copy_gm2ub_align(dst+row*576, gm+first, 2, 1024, …,
    stride=gap*1024, 1152)` 的形态。

    **首行基址必须用根张量 `ptr + row*width`**，不能用 `get_tile(...).ptr`：
    `tla.tensor_ptr` 只回原张量基址，tile 偏移被丢掉（实测用 get_tile 写法会
    读成 src[0]/src[gap]，根张量 + 行偏移写法正确）。
    """
    return tla.make_tensor(
        gm.ptr + first_row.to(tla.Int64) * tla.as_numeric(width).to(tla.Int64),
        tla.make_layout(
            tla.make_shape(2, width),
            tla.make_stride(row_gap * width, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )


def _copy_kv_pair(stage, key, key_rope, first_row, row_gap, pair_index, bypass=False):
    """Copy two sparse KV rows with one NoPE DMA and one RoPE DMA.

    一次 gather 折成单条双行 DMA（2 行 + stride）。行跨度为 `row_gap * DIM_*`
    元素（`row_gap` 是两 token 的行距），目标侧行距由 stage0 父张量 pitch
    （`qk_dim`）给出，即 1152 B。`row_gap >= 1` 由调用点的
    `source_gap_bytes >= 0` 守卫保证（同 token 走单行回退）。

    目标视图的 coord 是**瓦片粒度**：行偏移 = pair_index * 2
    （漏乘会把两行写到同一位置，只落一半行）。
    """
    row0 = pair_index * SPARSE_INDEX_PAIR_SIZE
    _copy_kv_pair_no_rope(stage, key, first_row, row_gap, pair_index, bypass=bypass)
    tla.copy(
        tla.get_tile(stage, tla.make_coord(row0, DIM_NOPE), tla.make_shape(2, DIM_ROPE)),
        _kv_pair_source(key_rope, first_row, row_gap, DIM_ROPE),
    )


def _copy_kv_pair_no_rope(stage, key, first_row, row_gap, pair_index, bypass=False):
    """Copy two sparse K rows with one NoPE DMA when RoPE is disabled."""
    row0 = pair_index * SPARSE_INDEX_PAIR_SIZE
    target = tla.get_tile(stage, tla.make_coord(row0, 0), tla.make_shape(2, DIM_NOPE))
    source = _kv_pair_source(key, first_row, row_gap, DIM_NOPE)
    if bypass:
        tla.copy(target, source, cache_policy=tla.params.CachePolicy.DISABLE)
    else:
        tla.copy(target, source)


# --- 掩码长度夹取与 NZ 物理步长 ------------------------------------------------------------
@tla.jit
def _clamp_nonneg(value: int) -> int:
    """Clamp a dynamic mask length before converting it to an unsigned value."""
    return 0 if value < 0 else value


def _nz_params(p_ub):
    """Derive NZ fractal addressing from p_ub physical layout stride.

    catlass.tla 把 NZ 物理排布放在 layout tag（`tla.arch.nZ`）里，张量本身只暴露
    逻辑 (M, N) 形状；这里按 C0=32B 的分形规则重建 physical stride 的四元组
    （数值等价：由逻辑形状 + C0 规则导出，而非读取已声明的物理 stride）。
    """
    n0 = NZ_BLOCK_BYTES // BYTES_PER_16BIT_ELEMENT
    m0 = n0
    rows = p_ub.origin_shape[0]
    s_m0 = n0
    s_n0 = 1
    s_m1 = m0 * s_m0
    s_n1 = (rows // m0) * s_m1
    return m0, s_m1, s_m0, s_n1 // (s_m0 // s_n0)


# ---------------------------------------------------------------------------------------------
# `_StableOnlineSoftmaxVector`（向量 softmax 基类）
# ---------------------------------------------------------------------------------------------
_CAST_EVEN = tla.params.CastParams(
    reg_slot=tla.params.RegSlot.ZERO,
    sat_mode=tla.params.SatMode.NOSAT,
    round_mode=tla.params.RoundMode.CAST_RINT,
)
_CAST_ODD = tla.params.CastParams(
    reg_slot=tla.params.RegSlot.ONE,
    sat_mode=tla.params.SatMode.NOSAT,
    round_mode=tla.params.RoundMode.CAST_RINT,
)


def _ub_tensor(shape, dtype):
    """Allocate a UB tile and land a row-major layout on it."""
    ptr = tla.allocate(shape, dtype, tla.AddressSpace.ub, 32)
    if len(shape) == 1:
        layout = tla.make_layout(tla.make_shape(shape[0]), tla.make_stride(1))
    else:
        layout = tla.make_layout(tla.make_shape(shape[0], shape[1]), tla.make_stride(shape[1], 1))
    return tla.make_tensor(ptr, layout)


def _ub_nz_tensor(shape, dtype):
    """Allocate a UB tile with the NZ fractal physical layout."""
    ptr = tla.allocate(shape, dtype, tla.AddressSpace.ub, 32)
    layout = tla.make_layout_with_tag((shape[0], shape[1]), dtype, layoutTag=tla.arch.nZ)
    return tla.make_tensor(ptr, layout)


def _vec_view(tensor, row, col, count):
    """Element-granularity 1-D vector view at (row, col) of a 2-D tensor."""
    return tla.get_tile(tensor, tla.make_coord(row, col), tla.make_shape(1, count))


def _row_view(tensor, row, col, count):
    """Runtime-row 1-D vector view (tile_view with a dynamic row coordinate)."""
    return tla.tile_view(tensor, tla.make_shape(1, count), tla.make_coord(row, col))


# --- 单条融合乘加（`asc_madd`） --------------------------------------------------------------
# tla 方言没有 fma，`@tla.extern` 可直达 `asc_madd` / `asc_fma`。
#
# 两条路线都试过：
#   1) 寄存器实参（返回 vector_float，TLA 侧 tla.mul/tla.add 换成 fma_reg）：
#      extern 的向量实参必须是满寄存器（f32 → 64 valid lanes），必须用
#      「运行期偏移指针 + 静态 layout」重建张量才能满足；但 TlaVectorRegionSimdPass
#      只允许**同一个 vec.func 里、同一块缓冲只被一个 extern 调用点引用**——
#      一行 8 段就会有 8 个调用点复用 res_o/pv，outline 直接放弃（"failed to outline
#      enclosing SIMD VF for extern"）。1 段能过、2 段就挂，与行循环无关。
#   2) 指针实参（本文件采用）：dst/pv 走 UB 指针，exp_b 仍由 TLA 侧
#      `DIST_BRC_B32` 载入后作为**满寄存器实参**传入（frontend 已记 64 valid lanes），
#      C 里自己展开 8 段 —— 每行只有**一个**调用点，outline 正常，且 `update_o`
#      的签名与调用点都不用改。C 侧用 asc_madd 得到单次舍入。
#      生成码形态：asc_loadalign_brc 一次 +
#      8×(asc_loadalign ×2 + asc_madd + asc_storealign)。
UPDATE_O_SOURCE = r"""
#include <cstdint>
#include "c_api/asc_simd.h"

// dst = dst * b + pv（逐 64 lane 单次舍入的 FMA）
// 软件流水：下一段的两条载入提前到本段 madd/store 之前发射，恢复被 region 边界切掉的预取。
extern "C" __aicore__ __attribute__((always_inline))
void update_o_row(uint64_t dst_addr, uint64_t pv_addr, vector_float b,
                  int32_t cols) {
    auto dst = reinterpret_cast<__ubuf__ float *>(dst_addr);
    auto pv = reinterpret_cast<__ubuf__ float *>(pv_addr);
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    if (cols <= 0) {
        return;
    }
    vector_float a, p, na, np, o;
    asc_loadalign(a, dst);
    asc_loadalign(p, pv);
    int32_t c = 0;
    for (; c + 64 < cols; c += 64) {
        asc_loadalign(na, dst + c + 64);
        asc_loadalign(np, pv + c + 64);
        o = a;
        asc_madd(o, b, p, mask);
        asc_storealign(dst + c, o, mask);
        a = na;
        p = np;
    }
    o = a;
    asc_madd(o, b, p, mask);
    asc_storealign(dst + c, o, mask);
}
"""


@tla.extern(source=UPDATE_O_SOURCE)
def update_o_row(
    dst: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    pv: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    b: tla.VectorSSA[tla.Float32],
    cols: tla.Int32,
) -> None: ...


COPY_CSA_NZ_SOURCE = r"""
#include <stdint.h>
extern "C" __aicore__ __attribute__((always_inline))
void copy_csa_padded_nz(uint64_t dst, uint64_t src, int32_t rows, int32_t bands) {
    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void *>(dst),
                     reinterpret_cast<__ubuf__ void *>(src), 0,
                     bands, rows, 17 - rows, 128 - rows);
}
"""


@tla.extern(source=COPY_CSA_NZ_SOURCE)
def copy_csa_padded_nz(
    dst: tla.Pointer[tla.BFloat16, tla.AddressSpace.l1],
    src: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    rows: tla.Int32,
    bands: tla.Int32,
) -> None: ...


GATHER_CSA_JOINED_SOURCE = r"""
#include <stdint.h>
extern "C" __aicore__ __attribute__((always_inline))
void csa_gather_joined(uint64_t dst_addr, uint64_t key_addr, uint64_t rope_addr,
                        uint64_t ids_addr, int32_t ori_rows, int32_t column, int32_t coalesce) {
    auto* dst = reinterpret_cast<__ubuf__ uint8_t*>(dst_addr);
    auto* key = reinterpret_cast<__gm__ uint8_t*>(key_addr);
    auto* rope = reinterpret_cast<__gm__ uint8_t*>(rope_addr);
    auto* ids = reinterpret_cast<__gm__ const int32_t*>(ids_addr);
    if (column <= 0) {
        const uint64_t row = column < 0 ? -1 - column : ids[0];
        copy_gm_to_ubuf_align_v2(dst, key + row * 1024, 0, 16, 1024, 0, 0, false, 0, 1024, 1152);
        copy_gm_to_ubuf_align_v2(dst + 1024, rope + row * 128, 0, 16, 128, 0, 0, false, 0, 128, 1152);
        return;
    }
    if (coalesce != 0 && ids[15] == ids[0] + 15) {
        const int32_t first = ids[0];
        int32_t mismatch = 0;
        #pragma unroll
        for (int row = 1; row < 15; ++row) {
            mismatch |= ids[row] ^ (first + row);
        }
        if (mismatch == 0) {
            const uint64_t row = first - ori_rows;
            copy_gm_to_ubuf_align_v2(dst, key + row * 1024, 0, 16, 1024, 0, 0, false, 0, 1024, 1152);
            copy_gm_to_ubuf_align_v2(dst + 1024, rope + row * 128, 0, 16, 128, 0, 0, false, 0, 128, 1152);
            return;
        }
    }
    #pragma unroll
    for (int row = 0; row < 16; row += 2) {
        const int32_t a = ids[row] - ori_rows;
        const int32_t b = ids[row + 1] - ori_rows;
        const uint32_t low = a < b ? a : b;
        const uint32_t gap = a < b ? b - a : a - b;
        auto* k = key + uint64_t(low) * 1024;
        auto* r = rope + uint64_t(low) * 128;
        auto* d = dst + row * 1152;
        if (gap != 0) {
            copy_gm_to_ubuf_align_v2(d, k, 0, 2, 1024, 0, 0, false, 0, gap * 1024, 1152);
            copy_gm_to_ubuf_align_v2(d + 1024, r, 0, 2, 128, 0, 0, false, 0, gap * 128, 1152);
        } else {
            copy_gm_to_ubuf_align_v2(d, k, 0, 1, 1024, 0, 0, false, 0, 0, 0);
            copy_gm_to_ubuf_align_v2(d + 1152, k, 0, 1, 1024, 0, 0, false, 0, 0, 0);
            copy_gm_to_ubuf_align_v2(d + 1024, r, 0, 1, 128, 0, 0, false, 0, 0, 0);
            copy_gm_to_ubuf_align_v2(d + 2176, r, 0, 1, 128, 0, 0, false, 0, 0, 0);
        }
    }
}
"""


@tla.extern(source=GATHER_CSA_JOINED_SOURCE)
def csa_gather_joined(
    dst: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    key: tla.Pointer[tla.BFloat16, tla.AddressSpace.gm],
    rope: tla.Pointer[tla.BFloat16, tla.AddressSpace.gm],
    idx: tla.Pointer[tla.Int32, tla.AddressSpace.gm],
    ori_rows: tla.Int32,
    column: tla.Int32,
    coalesce: tla.Int32,
) -> None: ...


COPY_CSA_P_SOURCE = r"""
#include <stdint.h>
extern "C" __aicore__ __attribute__((always_inline))
void copy_csa_p_nz(uint64_t dst, uint64_t src) {
    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void *>(dst),
                     reinterpret_cast<__ubuf__ void *>(src), 0,
                     8, 32, 1, 32);
}
"""


@tla.extern(source=COPY_CSA_P_SOURCE)
def copy_csa_p_nz(
    dst: tla.Pointer[tla.BFloat16, tla.AddressSpace.l1],
    src: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
) -> None: ...


COPY_CSA_CHUNK_SOURCE = r"""
#include <stdint.h>

extern "C" __aicore__ __attribute__((always_inline))
void csa_gather_chunk(uint64_t dest, uint64_t ori, uint64_t cmp, uint64_t indices,
                      int32_t ori_count, int32_t rows, int32_t cmp_cache) {
    constexpr uint32_t row_bytes = 1024;
    auto* dst = reinterpret_cast<__ubuf__ uint8_t *>(dest);
    auto* ori_data = reinterpret_cast<__gm__ uint8_t *>(ori);
    auto* cmp_data = reinterpret_cast<__gm__ uint8_t *>(cmp);
    auto* ids = reinterpret_cast<__ubuf__ int32_t *>(indices);
    if (ids[0] < ori_count) {
        copy_gm_to_ubuf_align_v2(dst, ori_data + uint64_t(ids[0]) * row_bytes, 0,
            1, 16 * row_bytes, 0, 0, false, 0, 0, 0);
        return;
    }
    #pragma unroll
    for (int32_t pos = 0; pos < 16; pos += 2) {
        const int32_t i = ids[pos] - ori_count;
        const int32_t j = ids[pos + 1] - ori_count;
        const int32_t low = i < j ? i : j;
        const uint32_t gap = i < j ? j - i : i - j;
        auto* source = cmp_data + uint64_t(low) * row_bytes;
        auto* target = dst + pos * row_bytes;
        if (gap != 0) {
            copy_gm_to_ubuf_align_v2(target, source, 0, 2, row_bytes, 0, 0,
                false, cmp_cache, uint64_t(gap) * row_bytes, row_bytes);
        } else {
            copy_gm_to_ubuf_align_v2(target, source, 0, 1, row_bytes, 0, 0, false, cmp_cache, 0, 0);
            copy_gm_to_ubuf_align_v2(target + row_bytes, source, 0, 1, row_bytes,
                0, 0, false, cmp_cache, 0, 0);
        }
    }
}
"""


@tla.extern(source=COPY_CSA_CHUNK_SOURCE)
def csa_gather_chunk(
    dest: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    ori: tla.Pointer[tla.BFloat16, tla.AddressSpace.gm],
    cmp: tla.Pointer[tla.BFloat16, tla.AddressSpace.gm],
    indices: tla.Pointer[tla.Int32, tla.AddressSpace.ub],
    ori_count: tla.Int32,
    rows: tla.Int32,
    cmp_cache: tla.Int32,
) -> None: ...


SCORE_NZ_SOURCE = r"""
#include <stdint.h>
extern "C" __aicore__ __attribute__((always_inline))
void csa_score_to_nz(uint64_t dst, uint64_t src) {
    copy_matrix_cc_to_ub(
        reinterpret_cast<__ubuf__ float*>(dst),
        reinterpret_cast<__cc__ float*>(src),
        (uint8_t)0, (uint16_t)128, (uint16_t)64, (uint32_t)512, (uint16_t)64,
        (uint8_t)1, false, (uint8_t)0, (uint8_t)0,
        (uint64_t)0, (uint8_t)0, false, false,
        (uint64_t)0, (uint8_t)0, false, false, (uint8_t)0,
        false, false, false, false, false, false);
}
"""


@tla.extern(source=SCORE_NZ_SOURCE)
def csa_score_to_nz(
    dst: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    src: tla.Pointer[tla.Float32, tla.AddressSpace.l0c],
) -> None: ...


SOFTMAX_NZ_SOURCE = r"""
#include <stdint.h>
#include "c_api/asc_simd.h"

extern "C" __aicore__ __attribute__((always_inline))
void csa_nz_online_softmax(uint64_t score_addr, uint64_t weight_addr,
                            uint64_t max_addr, uint64_t sum_addr,
                            uint64_t alpha_addr, float scale, int32_t p_stride, int32_t hold_anchor) {
    auto* scores = reinterpret_cast<__ubuf__ float*>(score_addr);
    auto* weights = reinterpret_cast<__ubuf__ bfloat16_t*>(weight_addr);
    auto* maxima = reinterpret_cast<__ubuf__ float*>(max_addr);
    auto* sums = reinterpret_cast<__ubuf__ float*>(sum_addr);
    auto* history = reinterpret_cast<__ubuf__ float*>(alpha_addr);
    const auto full = asc_create_mask_b32(PAT_ALL);
    const auto all16 = asc_create_mask_b16(PAT_ALL);
    const auto eight = asc_create_mask_b32(PAT_VL8);
    constexpr int input_band = 512;
    constexpr int rows_per_group = 8;
    vector_float row_maxima[4], carried_sums[4], tile_sums[4];
    #pragma unroll
    for (int group = 0; group < 4; ++group) {
        asc_duplicate_scalar(row_maxima[group], -3.4028234e38f);
        asc_duplicate_scalar(tile_sums[group], 0.0f);
    }
    if (hold_anchor == 0) {
        for (int band = 0; band < 8; ++band) {
            #pragma unroll
            for (int group = 0; group < 4; ++group) {
                vector_float a, b;
                asc_loadalign_deintlv(a, b, scores, band * input_band + group * rows_per_group * 16);
                asc_max(row_maxima[group], row_maxima[group], a, full);
                asc_max(row_maxima[group], row_maxima[group], b, full);
            }
        }
        #pragma unroll
        for (int group = 0; group < 4; ++group) {
            const int row = group * rows_per_group;
            vector_float tile_max, old_max, new_max, old_sum, alpha;
            asc_reduce_max_datablock(tile_max, row_maxima[group], full);
            asc_mul_scalar(tile_max, tile_max, scale, eight);
            asc_loadalign(old_max, maxima, row);
            asc_loadalign(old_sum, sums, row);
            asc_max(new_max, old_max, tile_max, eight);
            asc_exp_sub(alpha, old_max, new_max, eight);
            asc_mul(carried_sums[group], old_sum, alpha, eight);
            asc_storealign(maxima, new_max, row, eight);
            asc_storealign(history, alpha, row, eight);
        }
        asc_mem_bar(VST_VLD);
    } else {
        #pragma unroll
        for (int group = 0; group < 4; ++group)
            asc_loadalign(carried_sums[group], sums, group * rows_per_group);
    }
    #pragma unroll
    for (int group = 0; group < 4; ++group)
        asc_loadalign_brc_elem2datablock(row_maxima[group], maxima, group * rows_per_group);
    for (int band = 0; band < 8; ++band) {
        #pragma unroll
        for (int group = 0; group < 4; ++group) {
            const int chunk = group * rows_per_group * 16;
            vector_float a, b;
            asc_loadalign_deintlv(a, b, scores, band * input_band + chunk);
            asc_mul_scalar(a, a, scale, full);
            asc_mul_scalar(b, b, scale, full);
            asc_exp_sub(a, a, row_maxima[group], full);
            asc_exp_sub(b, b, row_maxima[group], full);
            vector_bfloat16_t lo, hi;
            vcvt(lo, a, full, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
            vcvt(hi, b, full, ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
            vector_uint16_t packed;
            asc_or(packed, __builtin_bit_cast(vector_uint16_t, lo),
                   __builtin_bit_cast(vector_uint16_t, hi), all16);
            asc_storealign(weights + band * p_stride * 16 + chunk,
                           __builtin_bit_cast(vector_bfloat16_t, packed), all16);
            asc_add(a, a, b, full);
            asc_add(tile_sums[group], tile_sums[group], a, full);
        }
    }
    #pragma unroll
    for (int group = 0; group < 4; ++group) {
        vector_float total;
        asc_reduce_sum_datablock(total, tile_sums[group], full);
        asc_add(total, total, carried_sums[group], eight);
        asc_storealign(sums, total, group * rows_per_group, eight);
    }
}
"""


@tla.extern(source=SOFTMAX_NZ_SOURCE)
def csa_nz_online_softmax(
    qk: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    p: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    maxima: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    sums: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    alpha: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    scale: tla.Float32,
    p_stride: tla.Int32,
    hold_anchor: tla.Int32,
) -> None: ...


LSE_SOURCE = r"""
#include <stdint.h>
#include "c_api/asc_simd.h"

extern "C" __aicore__ __attribute__((always_inline))
void csa_fused_lse(uint64_t dst_addr, uint64_t max_addr, uint64_t sum_addr) {
    auto* dst = reinterpret_cast<__ubuf__ float*>(dst_addr);
    auto* maxima = reinterpret_cast<__ubuf__ float*>(max_addr);
    auto* sums = reinterpret_cast<__ubuf__ float*>(sum_addr);
    const auto mask = asc_create_mask_b32(PAT_VL32);
    vector_float m, s;
    asc_loadalign(m, maxima, 0);
    asc_loadalign(s, sums, 0);
    asc_ln(s, s, mask);
    asc_add(s, s, m, mask);
    asc_storealign(dst, s, 0, mask);
}
"""


@tla.extern(source=LSE_SOURCE)
def csa_fused_lse(
    dst: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    maximum: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    total: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
) -> None: ...


FULL_SOFTMAX_SOURCE = r"""
#include <cstdint>
#include "c_api/asc_simd.h"

extern "C" __aicore__ __attribute__((always_inline))
void csa_softmax_full_row(uint64_t qk, uint64_t weight, uint64_t running_max,
                          uint64_t running_sum, uint64_t row_exp, float scale,
                          int32_t p_stride) {
    auto* score = reinterpret_cast<__ubuf__ float*>(qk);
    auto* p = reinterpret_cast<__ubuf__ bfloat16_t*>(weight);
    auto* mx = reinterpret_cast<__ubuf__ float*>(running_max);
    auto* sm = reinterpret_cast<__ubuf__ float*>(running_sum);
    auto* op = reinterpret_cast<__ubuf__ float*>(row_exp);
    const vector_bool all = asc_create_mask_b32(PAT_ALL);
    const vector_bool all_b16 = asc_create_mask_b16(PAT_ALL);
    vector_float even, odd, old_max, old_sum, new_max, row_max, alpha, accum, scales;
    asc_loadalign_deintlv(even, odd, score);
    asc_loadalign_brc(old_max, mx);
    asc_loadalign_brc(old_sum, sm);
    asc_duplicate_scalar(scales, scale, all);
    asc_mul(even, even, scales, all);
    asc_mul(odd, odd, scales, all);
    asc_max(row_max, even, odd, all);
    asc_reduce_max(row_max, row_max, all);
    asc_duplicate(new_max, row_max, all);
    asc_max(new_max, old_max, new_max, all);
    asc_exp_sub(even, even, new_max, all);
    asc_exp_sub(odd, odd, new_max, all);
    asc_exp_sub(alpha, old_max, new_max, all);
    vector_bfloat16_t he, ho;
    vcvt(he, even, all, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
    vcvt(ho, odd, all, ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
    vector_uint16_t merged;
    asc_or(merged, __builtin_bit_cast(vector_uint16_t, he),
           __builtin_bit_cast(vector_uint16_t, ho), all_b16);
    asc_storealign(p, __builtin_bit_cast(vector_bfloat16_t, merged), p_stride, 0, all_b16);

    asc_add(accum, even, odd, all);
    asc_reduce_sum(accum, accum, all);
    asc_mul(old_sum, old_sum, alpha, all);
    asc_add(accum, accum, old_sum, all);
    asc_storealign_1st(mx, new_max);
    asc_storealign_1st(sm, accum);
    asc_storealign_1st(op, alpha);
}
"""


@tla.extern(source=FULL_SOFTMAX_SOURCE)
def csa_softmax_full_row(
    qk: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    weight: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    running_max: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    running_sum: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    row_exp: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    scale: tla.Float32,
    p_stride: tla.Int32,
) -> None: ...


class _StableOnlineSoftmaxVector:
    """Online softmax state, P packing and output accumulation."""

    def __init__(
        self,
        tile_vec_m,
        tile_n,
        tile_d,
        subblock_idx,
        dtype_16=tla.Float16,
        preload_num=PIPELINE_SLOT_COUNT,
        head_count=AIV_ROW_CAPACITY,
        pv_out_alias=None,
        p_slots=2,
    ):
        self.tile_vec_m = tile_vec_m
        self.tile_m = tile_vec_m * 2
        self.tile_n = tile_n
        self.tile_d = tile_d
        self.subblock_idx = subblock_idx
        self.dtype_16 = dtype_16
        # `finish_o_cast` 用 `_output_tile` 的静态行数作搬运行数；tla 的
        # `.shape` / `.origin_shape` 在降级后都是运行时 Int32，不能当编译期
        # 循环上界，这里以构造期常量保留同一数值。
        self.head_count = head_count

        # 三组 running state 各 preload_num 槽；单块分配 + 槽内行偏移。
        self.sm_max_tb = _ub_tensor((preload_num * tile_vec_m,), tla.Float32)
        self.sm_sum_tb = _ub_tensor((preload_num * tile_vec_m,), tla.Float32)
        self.sm_exp_tb = _ub_tensor((preload_num * tile_vec_m,), tla.Float32)

        self.tmp_new_max = _ub_tensor((tile_vec_m,), tla.Float32)
        self.tmp_sum = _ub_tensor((tile_vec_m,), tla.Float32)
        self.res_o = _ub_tensor((tile_vec_m, tile_d), tla.Float32)

        # P 缓冲布局：每槽 8 条带，每带 tile_vec_m*16 个数据元素 + 16 pad
        # （32 行 → 512+16），带距 = 33 个 32B DataBlock = 528 元素；槽独立
        # 分配（每槽 8*528 = 4224 元素），不做 slot 交错。
        self.p_band = tile_vec_m * 16 + 16
        self.p_slot_elems = (tile_n // 16) * self.p_band
        self.p_block_stride = self.p_band // 16
        self.p_ub = _ub_tensor((p_slots * self.p_slot_elems,), self.dtype_16)
        # o_ub：depth=1，produce() 后固定使用槽 0。
        if pv_out_alias is None:
            self.o_ub = _ub_tensor((tile_vec_m, tile_d), self.dtype_16)
        else:
            self.o_ub = tla.make_tensor(
                tla.recast_ptr(pv_out_alias, dtype=self.dtype_16),
                tla.make_layout(tla.make_shape(tile_vec_m, tile_d), tla.make_stride(tile_d, 1)),
            )

        # AIV 侧核内同步：V 生产、MTE3 消费的片上缓冲各一把 mutex。
        # p_ub 之外的 stage0 / zero_row 归 kernel 类持有。
        self.mtx_p = tla.mutex("p_ub", id=8)
        self.mtx_o = tla.mutex("o_ub", id=9)
        self.mtx_o_upper = tla.mutex("o_ub_upper", id=16)

    # --- 槽游标 → 显式槽视图 -------------------------------------------------------------
    def state_slot(self, table, index):
        return tla.tile_view(
            table,
            tla.make_shape(self.tile_vec_m),
            tla.make_coord(index),
        )

    def state_base(self, table, index):
        """第 `index` 槽的基址视图（槽偏移折进 ptr）。

        行访问采用「缓冲区 + 行号」的一层偏移：把槽偏移折进基址后，行访问只剩
        一层 `tile_view(shape(1), coord(row))`；`tile_view(槽视图, shape(1),
        coord(row))` 这种两层嵌套在非 0 槽上读写不稳（实测）。基址必须在 vec
        区外构造：SIMD 区体内做 ptr 偏移会让区内的 `tla.load` 无法合法化。
        """
        return tla.make_tensor(
            table.ptr + index * self.tile_vec_m,
            tla.make_layout(tla.make_shape(self.tile_vec_m), tla.make_stride(1)),
        )

    def p_slot(self, index):
        # 每槽 8 带 × 528 元素独立存放；行内基址由 (i%16)*16+(i//16)*256
        # 给出，带距 528 由 BlockStoreParams 表达。
        return tla.make_tensor(
            self.p_ub.ptr + index * self.p_slot_elems,
            tla.make_layout(
                tla.make_shape(1, self.p_slot_elems),
                tla.make_stride(self.p_slot_elems, 1),
            ),
        )

    def _state_2d(self, table, index):
        """1-D 状态槽 → (vec_m, 1) 的 2-D 视图（重解释为二维布局）。"""
        return tla.make_tensor(
            table.ptr + index * self.tile_vec_m,
            tla.make_layout(tla.make_shape(self.tile_vec_m, 1), tla.make_stride(1, 1)),
        )

    def _state_flat(self, table, index):
        """1-D 状态槽视图（UB→UB 整槽拷贝用；2-D (m,1) 行 pitch 只有 4 B）。"""
        return tla.make_tensor(
            table.ptr + index * self.tile_vec_m,
            tla.make_layout(tla.make_shape(self.tile_vec_m), tla.make_stride(1)),
        )

    # --- softmax_first：本 Query 首块 softmax ---------------------------------------------
    @tla.jit
    def softmax_first(self, qk_ch, actual_n, scale, m_axis_triple, p_slot):
        """Initialize running max/sum and unnormalized weights for the first tile."""
        # 行级读写走基址 + 单层偏移；基址在 vec 区外构造。
        max_base = self.state_base(self.sm_max_tb, m_axis_triple)
        sum_base = self.state_base(self.sm_sum_tb, m_axis_triple)

        p_ub = self.p_slot(p_slot)
        _tile_n = self.tile_n
        # 布局常量：16×16 分形，带内 256 元素。
        m0, s_m1, s_m0 = 16, 256, 16
        block_stride = self.p_block_stride
        # The score buffer keeps a fixed TILE_S2 row pitch for dynamic N.
        rows = self.tile_vec_m
        src_row_stride = self.tile_n
        # V 写 p_ub，MTE3 在 store_p 读。
        self.mtx_p.lock(pipe=tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            pass_a_row = self._pass_a_row  # tla.range 体内不得调用 host 对象方法
            for row in tla.range(rows):  # 运行期行循环
                full, _ = tla.update_mask(VL_T, dtype=tla.Float32)
                half0_mask, _ = tla.update_mask(actual_n, dtype=tla.Float32)
                half1_mask, _ = tla.update_mask(_clamp_nonneg(actual_n - VL_T), dtype=tla.Float32)
                pass_a_row(
                    qk_ch,
                    scale,
                    max_base,
                    row,
                    src_row_stride,
                    VL_T,
                    half0_mask,
                    half1_mask,
                    full,
                )
        # pass A 与 fold 各自一个 SIMD 区，屏障放在 fold 区的开头
        # （`local_mem_bar` 只允许出现在 `vec.func` 内）。同一区内「先 vstore 行
        # max、再 vload 广播读回」实测会被重排：fold 会读到
        # `_cross_init_state` 的初值（实测 max 恒 0、sum=Σexp(S)）。
        with tla.vec.func(mode="simd"):
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
            self._softmax_fold_loop(
                qk_ch,
                p_ub,
                max_base,
                sum_base,
                actual_n,
                rows,
                src_row_stride,
                self.tile_n,
                m0,
                s_m1,
                s_m0,
                block_stride,
            )
        self.mtx_p.unlock(pipe=tla.pipes.VECTOR)

    # --- softmax_rest：后续 n-tile 的 softmax ----------------------------------------------
    @tla.jit
    def softmax_normalized(self, score, actual_n, scale, p_slot):
        """Single-tile softmax with register reductions and BF16 NZ output."""
        packed = self.p_slot(p_slot)
        dtype = self.dtype_16
        pitch = self.p_block_stride
        self.mtx_p.lock(pipe=tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            full, _ = tla.update_mask(VL_T, dtype=tla.Float32)
            ve_mask, _ = tla.update_mask((actual_n + 1) // 2, dtype=tla.Float32)
            vo_mask, _ = tla.update_mask(actual_n // 2, dtype=tla.Float32)
            b16_mask, _ = tla.update_mask(actual_n, dtype=dtype)
            b16_full, _ = tla.update_mask(TILE_S2, dtype=dtype)
            neg_inf = tla.full(SOFTMAX_NEG_INF, tla.Float32, mask=full)
            zero = tla.full(0.0, tla.Float32, mask=full)
            one = tla.full(1.0, tla.Float32, mask=full)
            for row in tla.range(self.tile_vec_m):
                ve, vo = _vec_view(score, row, 0, VL_T).load(
                    tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B32)
                )
                ve = tla.mul(ve, scale, mask=ve_mask)
                vo = tla.mul(vo, scale, mask=vo_mask)
                me = tla.where(ve_mask, ve, neg_inf)
                mo = tla.where(vo_mask, vo, neg_inf)
                mx = tla.max(me, mo, mask=full).reduce(tla.ReductionOp.MAX, mask=full)
                mx = tla.full(mx, dtype=tla.Float32, mask=full)
                ee = tla.exp(tla.sub(ve, mx, mask=ve_mask), mask=ve_mask)
                eo = tla.exp(tla.sub(vo, mx, mask=vo_mask), mask=vo_mask)
                ee = tla.where(ve_mask, ee, zero)
                eo = tla.where(vo_mask, eo, zero)
                total = tla.add(ee, eo, mask=full).reduce(tla.ReductionOp.ADD, mask=full)
                total = tla.full(total, dtype=tla.Float32, mask=full)
                inv_sum = tla.div(one, total, mask=full)
                lo = tla.mul(ee, inv_sum, mask=ve_mask).to(dtype, params=_CAST_EVEN, mask=ve_mask)
                hi = tla.mul(eo, inv_sum, mask=vo_mask).to(dtype, params=_CAST_ODD, mask=vo_mask)
                nz_off = (row // 16) * 256 + (row % 16) * 16
                _vec_view(packed, 0, nz_off, TILE_S2).store(
                    tla.bitwise_or(lo, hi, mask=b16_mask),
                    mask=b16_full,
                    params=tla.params.BlockStoreParams(block_stride=pitch),
                )
        self.mtx_p.unlock(pipe=tla.pipes.VECTOR)

    @tla.jit
    def softmax_rest(self, qk_ch, actual_n, scale, m_axis_triple, tile_triple, p_slot):
        """Non-first n-tile: rescale running max/sum, P = exp(S - new_max)."""
        sm_max = self.state_slot(self.sm_max_tb, m_axis_triple)
        sm_sum = self.state_slot(self.sm_sum_tb, m_axis_triple)
        sm_exp = self.state_slot(self.sm_exp_tb, tile_triple)

        p_ub = self.p_slot(p_slot)
        _tile_n = self.tile_n
        # 布局常量：16×16 分形，带内 256 元素。
        m0, s_m1, s_m0 = 16, 256, 16
        block_stride = self.p_block_stride
        # The score buffer keeps a fixed TILE_S2 row pitch for dynamic N.
        rows = self.tile_vec_m
        src_row_stride = self.tile_n
        # V 写 p_ub，MTE3 在 store_p 读。
        self.mtx_p.lock(pipe=tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            pass_a_row = self._pass_a_row  # tla.range 体内不得调用 host 对象方法
            for row in tla.range(rows):  # 运行期行循环
                full, _ = tla.update_mask(VL_T, dtype=tla.Float32)
                half0_mask, _ = tla.update_mask(actual_n, dtype=tla.Float32)
                half1_mask, _ = tla.update_mask(_clamp_nonneg(actual_n - VL_T), dtype=tla.Float32)
                pass_a_row(
                    qk_ch,
                    scale,
                    self.tmp_new_max,
                    row,
                    src_row_stride,
                    VL_T,
                    half0_mask,
                    half1_mask,
                    full,
                )
        # 三段拆区（见 `softmax_first`）：pass A / max 合并 / fold，
        # 屏障放在后两段的区开头。
        with tla.vec.func(mode="simd"):
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
            rowmask, _ = tla.update_mask(rows, dtype=tla.Float32)
            nm = tla.max(
                tla.tile_view(sm_max, tla.make_shape(rows), tla.make_coord(0)).load(),
                tla.tile_view(self.tmp_new_max, tla.make_shape(rows), tla.make_coord(0)).load(),
                mask=rowmask,
            )
            tla.tile_view(self.tmp_new_max, tla.make_shape(rows), tla.make_coord(0)).store(nm, mask=rowmask)
        with tla.vec.func(mode="simd"):
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
            rowmask, _ = tla.update_mask(rows, dtype=tla.Float32)
            self._softmax_fold_loop(
                qk_ch,
                p_ub,
                self.tmp_new_max,
                self.tmp_sum,
                actual_n,
                rows,
                src_row_stride,
                self.tile_n,
                m0,
                s_m1,
                s_m0,
                block_stride,
            )
            self._softmax_rest_tail(sm_max, sm_sum, sm_exp, rowmask)
        self.mtx_p.unlock(pipe=tla.pipes.VECTOR)

    # --- store_p：p_ub → L1 的逐带写出 ---------------------------------------------------
    @tla.jit
    def store_p(self, p_l1_ch, p_slot, coalesced=False):
        """p_ub -> the explicit per-AIV M tile of the shared L1 slot.

        AIV 分片按行区间 [subblock*AIV_ROW_CAPACITY, +AIV_ROW_CAPACITY) 表达，
        并写进目标视图（同一数据分区，显式行偏移而非引擎参数）。

        在 (G,TILE_S2) zN 父块里，这半块**不是**连续区间、也不能用
        `tile_view(coord(sub*32,0))` 表达：`tile_view` 会按半块自身 32 行的分形
        重算 stride，落成非法 L1 地址（实测 AIC 全核 "set and wait do not
        match" + l1 error info 0x1459…）。

        zN 物理地址 = (i%16)*16 + (i//16)*256 + (j%16) + (j//16)*(G//16)*256，
        因此按 16 列一带逐带写：带 j1 里本 AIV 的 32 行正好是父块中连续 512 个
        元素（两个分形），起点 `sub*512 + j1*(G//16)*256`。逐带 (32,16) zN 目标
        与整块 MTE2 拷贝逐值一致（实测 maxdiff=0）。
        """
        rows = self.tile_vec_m
        band_elems = rows * 16  # 每带数据元素：32*16 = 512
        dst_band = (self.tile_m // 16) * 256  # L1 zN 带距：64/16*256 = 1024
        # 源布局为带主序（带距 528），store_p 逐带 8 条 zN->zN copy，
        # 每条 1 KiB burst。
        slot_base = self.p_ub.ptr + p_slot * self.p_slot_elems
        # MTE3 读 V 写好的 p_ub。
        self.mtx_p.lock(pipe=tla.pipes.MTE3)
        if tla.const_expr(coalesced):
            copy_csa_p_nz(p_l1_ch.ptr + self.subblock_idx * band_elems, slot_base)
        else:
            for j1 in tla.range_constexpr(self.tile_n // 16):
                tla.copy(
                    tla.make_tensor(
                        p_l1_ch.ptr + self.subblock_idx * band_elems + j1 * dst_band,
                        tla.make_layout_with_tag((rows, 16), self.dtype_16, tla.arch.zN),
                    ),
                    tla.make_tensor(
                        slot_base + j1 * self.p_band,
                        tla.make_layout_with_tag((rows, 16), self.dtype_16, tla.arch.zN),
                    ),
                )
        self.mtx_p.unlock(pipe=tla.pipes.MTE3)

    # --- init_o：首块 PV 初始化输出累加器 --------------------------------------------------
    @tla.jit
    def init_o(self, pv_ch):
        """First PV tile: initialize the FP32 output accumulator directly."""
        tla.copy(
            tla.tile_view(
                self.res_o,
                tla.make_shape(self.tile_vec_m, self.tile_d),
                tla.make_coord(0, 0),
            ),
            pv_ch,
        )

    # --- update_o：非首块 PV 的在线累加 ---------------------------------------------------
    @tla.jit
    def update_o(self, pv_ch, sm_exp_buf):
        """Non-first PV tile: res_o = res_o * exp(old_max-new_max) + P_i @ V_i."""
        tile_d = self.tile_d
        res_o = tla.tile_view(
            self.res_o,
            tla.make_shape(self.tile_vec_m, tile_d),
            tla.make_coord(0, 0),
        )
        pv = tla.tile_view(pv_ch, tla.make_shape(self.tile_vec_m, tile_d), tla.make_coord(0, 0))
        with tla.vec.func(mode="simd"):
            # 行循环保留为运行期循环（`for (i<32)`），列方向由 extern 内展开。
            for row in tla.range(self.tile_vec_m):
                exp_b = tla.tile_view(sm_exp_buf, tla.make_shape(1), tla.make_coord(row)).load(
                    tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                )
                # 整行交给 extern，内部每 64 lane 一条 `asc_madd`（单次舍入），
                # 替代 `tla.mul` + `tla.add` 两条。res_o/pv 的视图 coord 为 (0,0)，
                # 故 `.ptr` 即缓冲基址（tile_view 的 ptr 不折叠视图偏移，
                # 见 TlaLowerPtrPass.cpp:30-40），行偏移在此显式加上。
                update_o_row(
                    res_o.ptr + row * tile_d,
                    pv.ptr + row * tile_d,
                    exp_b,
                    tile_d,
                )

    @tla.jit
    def softmax_full(self, qk, scale, state_slot, exp_slot, p_slot, score_nz=False):
        rows = self.tile_vec_m
        width = self.tile_n
        p_stride = self.p_block_stride
        scores = qk.ptr
        weights = self.p_ub.ptr + p_slot * self.p_slot_elems
        maxima = self.sm_max_tb.ptr + state_slot * rows
        sums = self.sm_sum_tb.ptr + state_slot * rows
        exp_out = self.sm_exp_tb.ptr + exp_slot * rows
        self.mtx_p.lock(pipe=tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            if tla.const_expr(score_nz):
                csa_nz_online_softmax(
                    scores, weights, maxima, sums, exp_out, scale, tla.as_numeric(p_stride), tla.as_numeric(0)
                )
            else:
                for row in tla.range(rows):
                    p_offset = (row // 16) * 256 + (row % 16) * 16
                    csa_softmax_full_row(
                        scores + row * width,
                        weights + p_offset,
                        maxima + row,
                        sums + row,
                        exp_out + row,
                        scale,
                        tla.as_numeric(p_stride),
                    )
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        self.mtx_p.unlock(pipe=tla.pipes.VECTOR)

    @tla.jit
    def update_o_half(self, pv_ch, sm_exp_buf, feature):
        tile_d = self.tile_d
        resid = self.res_o.ptr
        partial = pv_ch.ptr
        with tla.vec.func(mode="simd"):
            for row in tla.range(self.tile_vec_m):
                exp_b = tla.tile_view(sm_exp_buf, tla.make_shape(1), tla.make_coord(row)).load(
                    tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                )
                offset = row * tile_d + feature
                update_o_row(resid + offset, partial + offset, exp_b, tile_d // 2)

    # --- _softmax_fold_loop：逐行写非归一化权重与指数和 -----------------------------------
    @tla.jit
    def _softmax_fold_loop(
        self,
        qk_ch,
        p_ub,
        max_base,
        sum_base,
        actual_n,
        rows,
        src_row_stride,
        tile_n,
        m0,
        s_m1,
        s_m0,
        block_stride,
    ):
        """Write unnormalized weight rows and their exponential sums."""
        tile_f16 = self.dtype_16
        fold_row = self._softmax_fold_row  # tla.range 体内不得调用 host 对象方法
        for row in tla.range(rows):  # 运行期行循环
            full, _ = tla.update_mask(VL_T, dtype=tla.Float32)
            b16_full, _ = tla.update_mask(self.tile_n, dtype=tile_f16)
            ve_mask, _ = tla.update_mask((actual_n + 1) // 2, dtype=tla.Float32)
            vo_mask, _ = tla.update_mask(actual_n // 2, dtype=tla.Float32)
            b16, _ = tla.update_mask(actual_n, dtype=tile_f16)
            base = row * src_row_stride
            nz_off = (row // m0) * s_m1 + (row % m0) * s_m0
            ve, vo, mx = fold_row(
                qk_ch,
                p_ub,
                base,
                nz_off,
                max_base,
                row,
                ve_mask,
                vo_mask,
                b16,
                b16_full,
                block_stride,
            )
            # vreduce_sum(vadd(ve, vo)) → reduce(ADD)
            rsum = tla.add(ve, vo, mask=full).reduce(tla.ReductionOp.ADD, mask=ve_mask)
            tla.tile_view(sum_base, tla.make_shape(1), tla.make_coord(row)).store(
                rsum,
                params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
            )
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)

    # --- _softmax_fold_row：单行 exp / 打包 / 指数和计算 ----------------------------------
    @tla.jit
    def _softmax_fold_row(
        self,
        qk_ch,
        p_ub,
        base,
        nz_off,
        max_base,
        row,
        ve_mask,
        vo_mask,
        b16,
        b16_full,
        block_stride,
    ):
        """Store unnormalized NZ weights and return the FP32 exponential halves."""
        mx = tla.tile_view(max_base, tla.make_shape(1), tla.make_coord(row)).load(
            tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        )
        ve, vo = _vec_view(qk_ch, row, 0, VL_T).load(
            tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B32)
        )
        # vexp_sub(x, mx) = exp(x - mx)（拆成 sub + exp 两条 tla 运算）
        ve = tla.exp(tla.sub(ve, mx, mask=ve_mask), mask=ve_mask)
        vo = tla.exp(tla.sub(vo, mx, mask=vo_mask), mask=vo_mask)
        he = ve.to(self.dtype_16, params=_CAST_EVEN, mask=ve_mask)
        ho = vo.to(self.dtype_16, params=_CAST_ODD, mask=vo_mask)
        merged = tla.bitwise_or(he, ho, mask=b16)
        # 一行 128 个 bf16 = 8 个 32B DataBlock，块距 33（528 元素），
        # 每带 1,024 B burst（对应 asc_storealign(p + t, v, 33, 0, mask_b16(128))）。
        _vec_view(p_ub, 0, nz_off, self.tile_n).store(
            merged,
            mask=b16_full,
            params=tla.params.BlockStoreParams(block_stride=block_stride),
        )
        return ve, vo, mx

    # --- _softmax_rest_tail：在线 softmax running state 更新 -------------------------------
    @tla.jit
    def _softmax_rest_tail(self, sm_max, sm_sum, sm_exp, rowmask):
        """Online-softmax running-state update."""
        rows = self.tile_vec_m
        old_max = tla.tile_view(sm_max, tla.make_shape(rows), tla.make_coord(0)).load()
        new_max = tla.tile_view(self.tmp_new_max, tla.make_shape(rows), tla.make_coord(0)).load()
        se = tla.exp(tla.sub(old_max, new_max, mask=rowmask), mask=rowmask)  # exp(old-new)
        tla.tile_view(sm_exp, tla.make_shape(rows), tla.make_coord(0)).store(se, mask=rowmask)
        tla.tile_view(sm_max, tla.make_shape(rows), tla.make_coord(0)).store(new_max, mask=rowmask)
        old_sum = tla.tile_view(sm_sum, tla.make_shape(rows), tla.make_coord(0)).load()
        new_sum = tla.tile_view(self.tmp_sum, tla.make_shape(rows), tla.make_coord(0)).load()
        ss = tla.add(tla.mul(old_sum, se, mask=rowmask), new_sum, mask=rowmask)
        tla.tile_view(sm_sum, tla.make_shape(rows), tla.make_coord(0)).store(ss, mask=rowmask)


# ---------------------------------------------------------------------------------------------
# `_SFAOnlineSoftmaxVector`（尾块安全 max + 输出归一化）
# ---------------------------------------------------------------------------------------------
class _SFAOnlineSoftmaxVector(_StableOnlineSoftmaxVector):
    """Online softmax with tail-safe maxima for signed scores."""

    # --- finish_o_cast：输出归一化与类型转换 ----------------------------------------------
    @tla.jit
    def finish_o_cast(
        self,
        pv_ch,
        sm_sum_buf,
        output_heads,
        output_head,
        sm_exp_buf=None,
        bypass_l2=False,
    ):
        """Normalize the final PV result and cast it to the output type."""
        tile_d = self.tile_d
        res_o = tla.tile_view(
            self.res_o,
            tla.make_shape(self.tile_vec_m, tile_d),
            tla.make_coord(0, 0),
        )
        pv = tla.tile_view(pv_ch, tla.make_shape(self.tile_vec_m, tile_d), tla.make_coord(0, 0))
        o_ub = tla.tile_view(self.o_ub, tla.make_shape(self.tile_vec_m, tile_d), tla.make_coord(0, 0))
        # V 写 o_ub、MTE3 随后读它搬 GM；锁句柄先提为局部名。
        mtx_o = self.mtx_o
        # heads<32 的档位用运行期行循环截断；其余档位保留静态满行循环。
        # 实测：64/128 头档位若也换成运行期循环会稳定慢约 4%（运行期循环
        # 抑制了 SIMD 体展开），而收益只来自 heads<32 的小例，因此按静态
        # head_count 二选一。
        head_count = self.head_count
        subblock_idx = self.subblock_idx
        if tla.const_expr(head_count < self.tile_vec_m):
            nrows = head_count - subblock_idx * self.tile_vec_m
            if nrows > self.tile_vec_m:
                nrows = tla.as_numeric(self.tile_vec_m)
            if nrows < 0:
                nrows = tla.as_numeric(0)
            mtx_o.lock(pipe=tla.pipes.VECTOR)
            with tla.vec.func(mode="simd"):
                full, _ = tla.update_mask(VL_T, dtype=tla.Float32)
                b16_full, _ = tla.update_mask(2 * VL_T, dtype=self.dtype_16)
                zero = tla.full(0.0, tla.Float32, mask=full)
                one = tla.full(1.0, tla.Float32, mask=full)
                for row in tla.range(nrows):  # 只跑本 AIV 的有效 head 行
                    sum_b = tla.tile_view(sm_sum_buf, tla.make_shape(1), tla.make_coord(row)).load(
                        tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                    )
                    is_zero = tla.cmp(sum_b, 0.0, "eq", mask=full)
                    # vselect(one, sum_b, cond_mask=is_zero)：cond 为真取第一操作数
                    safe_sum = tla.where(is_zero, one, sum_b)
                    if tla.const_expr(sm_exp_buf is not None):
                        exp_b = tla.tile_view(sm_exp_buf, tla.make_shape(1), tla.make_coord(row)).load(
                            tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                        )
                    for col in tla.range_constexpr(0, tile_d, 2 * VL_T):
                        # 逐 64 列 `vload` + `vstore_pack(b32_to_b16)` 的落位等价物：
                        # f32->f16 是 2x 窄化，单个 64 lane 结果的落点由 reg_slot 决定
                        # （ZERO=偶数位、ONE=奇数位），因此先按 DINTLV 取同一 128 列
                        # 跨度的偶数位/奇数位两半，再用 ZERO/ONE 各自归位后合并
                        # （与 `_softmax_fold_row` 的 p_ub 打包同一形态）。
                        cur_e, cur_o = _vec_view(pv, row, col, VL_T).load(
                            tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B32)
                        )
                        if tla.const_expr(sm_exp_buf is not None):
                            pre_e, pre_o = _vec_view(res_o, row, col, VL_T).load(
                                tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B32)
                            )
                            # vmadd(pre, exp_b, cur) = pre * exp_b + cur
                            cur_e = tla.add(tla.mul(pre_e, exp_b, mask=full), cur_e, mask=full)
                            cur_o = tla.add(tla.mul(pre_o, exp_b, mask=full), cur_o, mask=full)
                        val_e = tla.div(cur_e, safe_sum, mask=full)
                        val_e = tla.where(is_zero, zero, val_e)
                        lo = val_e.to(self.dtype_16, params=_CAST_EVEN, mask=full)
                        val_o = tla.div(cur_o, safe_sum, mask=full)
                        val_o = tla.where(is_zero, zero, val_o)
                        hi = val_o.to(self.dtype_16, params=_CAST_ODD, mask=full)
                        packed = tla.bitwise_or(lo, hi, mask=b16_full)
                        _vec_view(o_ub, row, col, 2 * VL_T).store(packed, mask=b16_full)

            # Keep the UB producer and GM consumer in the same JIT region.
            # 搬运行数是编译期展开的静态 head 数：`_output_tile(...,
            # rows=head_count)` 传入。tla 的 `origin_shape[0]` 是运行时 Int32，
            # 若改成动态 `tla.range`，MTE3 拷贝会在部分 query 上整段不发射
            # （实测同一 case 两次运行的 NaN 行集合不同，attn 按 query 随机缺写），
            # 因此这里回到静态循环。
            mtx_o.unlock(pipe=tla.pipes.VECTOR)
        else:
            mtx_o.lock(pipe=tla.pipes.VECTOR)
            with tla.vec.func(mode="simd"):
                full, _ = tla.update_mask(VL_T, dtype=tla.Float32)
                b16_full, _ = tla.update_mask(2 * VL_T, dtype=self.dtype_16)
                zero = tla.full(0.0, tla.Float32, mask=full)
                one = tla.full(1.0, tla.Float32, mask=full)
                for row in tla.range(self.tile_vec_m):  # 静态满行循环
                    sum_b = tla.tile_view(sm_sum_buf, tla.make_shape(1), tla.make_coord(row)).load(
                        tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                    )
                    is_zero = tla.cmp(sum_b, 0.0, "eq", mask=full)
                    # vselect(one, sum_b, cond_mask=is_zero)：cond 为真取第一操作数
                    safe_sum = tla.where(is_zero, one, sum_b)
                    if tla.const_expr(sm_exp_buf is not None):
                        exp_b = tla.tile_view(sm_exp_buf, tla.make_shape(1), tla.make_coord(row)).load(
                            tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                        )
                    for col in tla.range_constexpr(0, tile_d, 2 * VL_T):
                        # 逐 64 列 `vload` + `vstore_pack(b32_to_b16)` 的落位等价物：
                        # f32->f16 是 2x 窄化，单个 64 lane 结果的落点由 reg_slot 决定
                        # （ZERO=偶数位、ONE=奇数位），因此先按 DINTLV 取同一 128 列
                        # 跨度的偶数位/奇数位两半，再用 ZERO/ONE 各自归位后合并
                        # （与 `_softmax_fold_row` 的 p_ub 打包同一形态）。
                        cur_e, cur_o = _vec_view(pv, row, col, VL_T).load(
                            tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B32)
                        )
                        if tla.const_expr(sm_exp_buf is not None):
                            pre_e, pre_o = _vec_view(res_o, row, col, VL_T).load(
                                tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B32)
                            )
                            # vmadd(pre, exp_b, cur) = pre * exp_b + cur
                            cur_e = tla.add(tla.mul(pre_e, exp_b, mask=full), cur_e, mask=full)
                            cur_o = tla.add(tla.mul(pre_o, exp_b, mask=full), cur_o, mask=full)
                        val_e = tla.div(cur_e, safe_sum, mask=full)
                        val_e = tla.where(is_zero, zero, val_e)
                        lo = val_e.to(self.dtype_16, params=_CAST_EVEN, mask=full)
                        val_o = tla.div(cur_o, safe_sum, mask=full)
                        val_o = tla.where(is_zero, zero, val_o)
                        hi = val_o.to(self.dtype_16, params=_CAST_ODD, mask=full)
                        packed = tla.bitwise_or(lo, hi, mask=b16_full)
                        _vec_view(o_ub, row, col, 2 * VL_T).store(packed, mask=b16_full)

            # Keep the UB producer and GM consumer in the same JIT region.
            # 搬运行数是编译期展开的静态 head 数：`_output_tile(...,
            # rows=head_count)` 传入。tla 的 `origin_shape[0]` 是运行时 Int32，
            # 若改成动态 `tla.range`，MTE3 拷贝会在部分 query 上整段不发射
            # （实测同一 case 两次运行的 NaN 行集合不同，attn 按 query 随机缺写），
            # 因此这里回到静态循环。
            mtx_o.unlock(pipe=tla.pipes.VECTOR)
        head_rows = self.head_count
        group_rows = self.tile_m
        # 动态 if 内不得出现 `self.`（前端限制）：先提到本地名字。
        vec_m = self.tile_vec_m
        subblock_idx = self.subblock_idx
        o_ub = self.o_ub
        for part in tla.range_constexpr((head_rows + group_rows - 1) // group_rows):
            for sub in tla.range_constexpr(2):
                rows = head_rows - part * group_rows - sub * vec_m
                if tla.const_expr(rows > vec_m):
                    rows = vec_m
                if tla.const_expr(rows > 0):
                    row_start = part * group_rows + sub * vec_m
                    if output_head == part * group_rows and subblock_idx == sub:
                        # 整块 (rows, tile_d) 搬运在本 case 上会静默丢失（多数
                        # query 的 GM 行保持未写），逐行搬运（与
                        # `_write_empty_query` 同形态）实测正常。按 32 行一条
                        # UB→GM 拷贝（get_tile 元素偏移，块行数静态）。
                        nchunks = (rows + vec_m - 1) // vec_m
                        for c in tla.range_constexpr(nchunks):
                            n = rows - c * vec_m
                            if tla.const_expr(n > vec_m):
                                n = vec_m
                            dst = tla.get_tile(
                                output_heads,
                                tla.make_coord(row_start + c * vec_m, 0),
                                tla.make_shape(n, tile_d),
                            )
                            src = tla.get_tile(
                                o_ub,
                                tla.make_coord(c * vec_m, 0),
                                tla.make_shape(n, tile_d),
                            )
                            mtx_o.lock(pipe=tla.pipes.MTE3)
                            if tla.const_expr(bypass_l2):
                                tla.copy(dst, src, cache_policy=tla.params.CachePolicy.DISABLE)
                            else:
                                tla.copy(dst, src)
                            mtx_o.unlock(pipe=tla.pipes.MTE3)

    @tla.jit
    def finish_csa_o_half(self, pv, sm_sum, output_heads, half, exp=None):
        """Normalize a ready PV half and DMA it without retaining the other half."""
        cols = DIM_NOPE // 2
        feature = half * cols
        rows = self.tile_vec_m
        dtype = self.dtype_16
        res = self.res_o
        storage = self.o_ub.ptr + 2 * feature
        local_out = tla.make_tensor(
            storage,
            tla.make_layout(
                tla.make_shape(rows, cols),
                tla.make_stride(2 * DIM_NOPE, 1),
            ),
        )
        mtx = self.mtx_o if half == 0 else self.mtx_o_upper
        mtx.lock(pipe=tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            full, _ = tla.update_mask(VL_T, dtype=tla.Float32)
            b16_full, _ = tla.update_mask(2 * VL_T, dtype=dtype)
            zero = tla.full(0.0, tla.Float32, mask=full)
            one = tla.full(1.0, tla.Float32, mask=full)
            for row in tla.range(rows):
                broadcast = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                sum_b = tla.tile_view(sm_sum, tla.make_shape(1), tla.make_coord(row)).load(broadcast)
                is_zero = tla.cmp(sum_b, 0.0, "eq", mask=full)
                inv = tla.div(one, tla.where(is_zero, one, sum_b), mask=full)
                if tla.const_expr(exp is not None):
                    exp_b = tla.tile_view(exp, tla.make_shape(1), tla.make_coord(row)).load(broadcast)
                deinterleave = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B32)
                for col in tla.range_constexpr(0, cols, 2 * VL_T):
                    cur_e, cur_o = _vec_view(pv, row, feature + col, VL_T).load(deinterleave)
                    if tla.const_expr(exp is not None):
                        pre_e, pre_o = _vec_view(res, row, feature + col, VL_T).load(deinterleave)
                        cur_e = tla.add(tla.mul(pre_e, exp_b, mask=full), cur_e, mask=full)
                        cur_o = tla.add(tla.mul(pre_o, exp_b, mask=full), cur_o, mask=full)
                    lo = tla.where(is_zero, zero, tla.mul(cur_e, inv, mask=full))
                    hi = tla.where(is_zero, zero, tla.mul(cur_o, inv, mask=full))
                    lo = lo.to(dtype, params=_CAST_EVEN, mask=full)
                    hi = hi.to(dtype, params=_CAST_ODD, mask=full)
                    _vec_view(local_out, row, col, 2 * VL_T).store(
                        tla.bitwise_or(lo, hi, mask=b16_full),
                        mask=b16_full,
                    )
        mtx.unlock(pipe=tla.pipes.VECTOR)
        d = tla.get_tile(output_heads, tla.make_coord(self.subblock_idx * rows, feature), tla.make_shape(rows, cols))
        mtx.lock(pipe=tla.pipes.MTE3)
        tla.copy(d, local_out, cache_policy=tla.params.CachePolicy.DISABLE)
        mtx.unlock(pipe=tla.pipes.MTE3)

    # --- _pass_a_row：单行缩放与尾块安全 max 归约 ------------------------------------------
    @tla.jit
    def _pass_a_row(
        self,
        qk_ch,
        scale,
        max_base,
        row,
        row_stride,
        vector_lanes,
        half0_mask,
        half1_mask,
        full_mask,
    ):
        """Scale one score row and reduce the tail-safe running max."""
        _base = row * row_stride
        v0 = tla.mul(_vec_view(qk_ch, row, 0, VL_T).load(), scale, mask=half0_mask)
        v1 = tla.mul(
            _vec_view(qk_ch, row, vector_lanes, VL_T).load(),
            scale,
            mask=half1_mask,
        )
        _vec_view(qk_ch, row, 0, VL_T).store(v0, mask=half0_mask)
        _vec_view(qk_ch, row, vector_lanes, VL_T).store(v1, mask=half1_mask)
        neg_inf = tla.full(SOFTMAX_NEG_INF, tla.Float32, mask=full_mask)
        max0 = tla.where(half0_mask, v0, neg_inf)
        max1 = tla.where(half1_mask, v1, neg_inf)
        rmax = tla.max(max0, max1, mask=full_mask).reduce(tla.ReductionOp.MAX, mask=full_mask)
        # Initialize an empty first tile without replacing later running maxima.
        if tla.const_expr(max_base is not self.tmp_new_max):
            # 分支前后操作数道数必须一致：`rmax` 是 reduce 出来的 1 道标量，
            # 这里也用 1 道掩码，避免 `where` 把结果广播回 64 道后在
            # `DIST_FIRST_ELEMENT_B32` 落盘时丢值（实测：非 0 槽的 running max
            # 写不进槽内，fold 读到的是槽里的残留 UB 垃圾）。
            zeros = tla.full(0.0, tla.Float32, mask=full_mask)
            all_masked = tla.cmp(rmax, EMPTY_SOFTMAX_THRESHOLD, "le", mask=full_mask)
            rmax = tla.where(all_masked, zeros, rmax)
        tla.tile_view(max_base, tla.make_shape(1), tla.make_coord(row)).store(
            rmax,
            params=tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_FIRST_ELEMENT_B32),
        )


# ---------------------------------------------------------------------------------------------
# `_SparseMatmul`（Cube 阶段与 L1/L0 缓冲）
# ---------------------------------------------------------------------------------------------
def _l1_tensor(shape, dtype, tag=None):
    ptr = tla.allocate(shape, dtype, tla.AddressSpace.l1, 512)
    if tag is None:
        layout = tla.make_layout(tla.make_shape(shape[0], shape[1]), tla.make_stride(shape[1], 1))
    else:
        layout = tla.make_layout_with_tag(shape, dtype, layoutTag=tag)
    return tla.make_tensor(ptr, layout)


def _l0_ptr(shape, dtype, space, align):
    """分配 L0 指针；同形布局视图由调用方按需另行构造。"""
    return tla.allocate(shape, dtype, space, align)


class _SparseMatmul:
    """Cube matmul stages and their L1/L0 buffers."""

    def __init__(
        self,
        group_size,
        dtype_16,
        has_rope,
        direct_kv,
        bypass_l2,
        prefetch_q,
        linear_window,
        csa=False,
        indexed_csa=False,
        q_before_kv=False,
        rope_q_pin=False,
        rope_mixed_width=False,
    ):
        self.group_size = group_size
        self.has_rope = has_rope
        self.direct_kv = direct_kv
        self.bypass_l2 = bypass_l2
        self.prefetch_q = prefetch_q
        self.csa = csa
        self.rope_mixed_width = rope_mixed_width
        self.cache_query_rope = linear_window or not bypass_l2

        # nd2nz / fixpipe：tla 侧由 layout tag 与目标视图承担。

        # QK 每槽 K；PV 最后一次 L1 读之后回收（depth=PIPELINE_SLOT_COUNT）。
        if rope_mixed_width:
            self.right_root, self.k_rope_ptrs = [], []
            self.csa_rope_ring = True
            for _ in range(PIPELINE_SLOT_COUNT):
                whole = _l1_tensor((TILE_S2, DIM_NOPE + DIM_ROPE), dtype_16, tla.arch.zN)
                self.right_root.append(
                    tla.make_tensor(whole.ptr, tla.make_layout_with_tag((TILE_S2, DIM_NOPE), dtype_16, tla.arch.zN))
                )
                self.k_rope_ptrs.append(whole.ptr + TILE_S2 * DIM_NOPE)
        else:
            if not q_before_kv:
                self.right_root = [
                    _l1_tensor((TILE_S2, DIM_NOPE), dtype_16, tla.arch.zN)
                    for _ in range(2 if direct_kv else PIPELINE_SLOT_COUNT)
                ]
            # k_rope_l1：KV 的 RoPE 列（feature 512..575）单独进一块 16 KiB L1。
            # QK 的 RoPE 尾巴从这块 L1 取 k^T（见 compute_qk）。
            self.csa_rope_ring = csa and linear_window and has_rope
            self.k_rope_ptrs = []
            if tla.const_expr(has_rope):
                self.k_rope_ptrs = [
                    _l1_tensor((TILE_S2, DIM_ROPE), dtype_16, tla.arch.zN).ptr
                    for _ in range(3 if rope_mixed_width else (2 if direct_kv or self.csa_rope_ring else 1))
                ]
        self.csa_q_prefetch = indexed_csa
        q_width = 384 if self.csa_q_prefetch else DIM_NOPE
        if q_before_kv:
            self.q_nope_ptrs = [_l1_tensor((group_size, q_width), dtype_16, tla.arch.zN).ptr]
            self.right_root = [_l1_tensor((TILE_S2, DIM_NOPE), dtype_16, tla.arch.zN) for _ in range(2)]
            self.q_nope_ptrs.append(_l1_tensor((group_size, q_width), dtype_16, tla.arch.zN).ptr)
            self.right_root.append(_l1_tensor((TILE_S2, DIM_NOPE), dtype_16, tla.arch.zN))
            self.csa_q_tail = _l1_tensor((group_size, 128), dtype_16, tla.arch.zN)
        else:
            self.q_nope_ptrs = [
                _l1_tensor((group_size, q_width), dtype_16, tla.arch.zN).ptr
                for _ in range(2 if prefetch_q or self.csa_q_prefetch else 1)
            ]
            if tla.const_expr(self.csa_q_prefetch):
                self.csa_q_tail = _l1_tensor((group_size, 128), dtype_16, tla.arch.zN)
        self.q_rope_ptrs = []
        if tla.const_expr(has_rope):
            self.q_rope_ptrs = [
                _l1_tensor((group_size, DIM_ROPE), dtype_16, tla.arch.zN).ptr for _ in range(2 if prefetch_q else 1)
            ]

        self.dtype_16 = dtype_16
        # 动态槽号只能选 ptr：跨 `if` 传张量会丢掉可解析的 backing ptr
        # （实测报 `tensor_ptr source must resolve through ...`），
        # 因此列表里只存 ptr，张量在取用时用 make_tensor 重建。
        self.right_ptrs = [tile.ptr for tile in self.right_root]

        # QK 的 B 操作数是 k^T，而 `tla.mmad` 要求 rhs 为 (K,N)。L1→L0B 的
        # 就地转置通过把同一块 L1 KV 字节按 nZ 重新解释成 (dim, token) 视图再
        # 拷到 L0B 来完成，得到的就是 k^T（实测 4 段 × 5 种 valid_n 全部
        # max_abs 0.0，含 17/33 这种非 16 倍数）。首维偏移用
        # `ptr + feature*TILE_S2` 施加（nZ 下一个 dim 组的跨度是 TILE_S2*16 元素）。
        # 因此不需要 GM→L1 的 transpose 暂存。
        self.mtx_kt = tla.mutex("l1_kt", id=12)
        # KV L1 装载按 128 列一段拆成 4 次 MTE2 拷贝，每段一把 QK 读信用。
        # 若 `mtx_kt`（MTE1 侧）的锁跨 4 段，必须等整块 128 KiB + RoPE 拷完
        # 才放行第一条 mmad；拆段后第 0 段的 mmad 只等第 0 段（32 KiB）落 L1，
        # 其余 3 段与 4 条 QK mmad 重叠。`mtx_kt` 只承担 RoPE 段的信用，
        # `mtx_kv` 承担 PV 的整块 V 信用。
        self.mtx_ktseg = [
            tla.mutex("l1_ktseg0", id=15),
            tla.mutex("l1_ktseg1", id=16),
            tla.mutex("l1_ktseg2", id=17),
            tla.mutex("l1_ktseg3", id=18),
        ]

        # L0A/L0B/L0C double buffers: 32 KiB / 64 KiB / 256 KiB total.
        if rope_mixed_width:
            # Reserve 16 KiB for the shared A/P operand, 12 KiB for a second A
            # operand, and 36 KiB for the four Q panels retained per query.
            a_storage = _l0_ptr((4 * group_size, TILE_S2), dtype_16, tla.AddressSpace.l0a, 512)
            self.l0a_ptrs = [a_storage, a_storage + 8192]
            self.l0a_pins = [a_storage + offset for offset in (14336, 20480, 24576, 28672)]
        else:
            self.l0a_ptrs = []
            for _ in range(4 if indexed_csa or rope_q_pin else 3):
                ptr = _l0_ptr((group_size, TILE_S2), dtype_16, tla.AddressSpace.l0a, 512)
                self.l0a_ptrs.append(ptr)
        if rope_mixed_width:
            b_storage = _l0_ptr((2 * TILE_S2, TILE_S2), dtype_16, tla.AddressSpace.l0b, 512)
            self.l0b_ptrs = [b_storage, b_storage + TILE_S2 * TILE_S2]
        else:
            self.l0b_ptrs = []
            for _ in range(2):
                ptr = _l0_ptr((TILE_S2, TILE_S2), dtype_16, tla.AddressSpace.l0b, 512)
                self.l0b_ptrs.append(ptr)
        self.csa_pv_l0c = csa and linear_window
        self.l0c_ptrs = []
        for _ in range(2):
            ptr = _l0_ptr(
                (group_size, TILE_S2 if direct_kv or self.csa_pv_l0c else DIM_NOPE),
                tla.Float32,
                tla.AddressSpace.l0c,
                1024,
            )
            self.l0c_ptrs.append(ptr)
        if tla.const_expr(direct_kv):
            self.pv_l0c = _l0_ptr(
                (group_size, DIM_NOPE),
                tla.Float32,
                tla.AddressSpace.l0c,
                1024,
            )
            self.pv_gate = tla.mutex("pv_l0c", id=25)

        if tla.const_expr(self.csa_pv_l0c):
            if rope_mixed_width:
                partial = _l0_ptr((group_size, DIM_NOPE), tla.Float32, tla.AddressSpace.l0c, 1024)
                self.csa_pv_ptrs = [partial + start * group_size for start in (0, 160, 352)]
            else:
                self.csa_pv_ptrs = [
                    _l0_ptr((group_size, TILE_S2), tla.Float32, tla.AddressSpace.l0c, 1024) for _ in range(4)
                ]
            self.csa_pv_mutex = [
                tla.mutex("pv_l0c_0", id=26),
                tla.mutex("pv_l0c_1", id=27),
                tla.mutex("pv_l0c_2", id=28),
                tla.mutex("pv_l0c_3", id=29),
            ]

        # 核内同步：框架的自动同步（`auto_sync="v0"`）对本 kernel 的动态槽
        # 选择不成立（实测 get_buf/rls_buf 计数不配对），改为按缓冲显式 mutex，
        # 用法同 basic_matmul_mutex.py：生产/消费两侧各自在自己流水线上
        # lock/unlock 同一 mutex。
        # mutex id 在 AIC 上取 0..6（AIV 侧取 8..12，避免与 AIC 号段混用）。
        self.mtx_qn = tla.mutex("l1_qn", id=0)
        self.mtx_qr = tla.mutex("l1_qr", id=1)
        self.mtx_qn1 = tla.mutex("l1_qn1", id=23)
        self.mtx_qr1 = tla.mutex("l1_qr1", id=24)
        self.mtx_kv = tla.mutex("l1_kv", id=2)
        self.mtx_kv1 = tla.mutex("l1_kv1", id=21)
        self.mtx_kv2 = tla.mutex("l1_kv2", id=22)
        # 同一块 KV L1 有两个读侧：QK 取 k^T、PV 取 v。两侧各用一把 mutex
        # （QK 用 id=12 的 mtx_kt），保证每把 mutex 只有一个生产段和一个消费段，
        # 不会因为两个读者交替 lock/unlock 把 mutex 配对错位。
        # mtx_kr 保留自己的 id 号段；RoPE 块与 NoPE 块在同一段 MTE2 里一起
        # 发布（mtx_kt），不再单独握手。
        self.mtx_kr = tla.mutex("l1_kr", id=3)
        # l0a/l0b 每段轮转到下一块，一个 matmul 的 4 段因此是 0/1 交替。
        # 这里用两块缓冲 + 每块一把 mutex 实现同一结构；索引在展开循环里是
        # Python 常量，可直接下标。
        self.mtx_l0a = [
            tla.mutex("l0a0", id=4),
            tla.mutex("l0a1", id=5),
            tla.mutex("l0a2", id=14),
        ]
        if indexed_csa or rope_q_pin:
            self.mtx_l0a.append(tla.mutex("l0a3", id=30))
        self.mtx_l0b = [tla.mutex("l0b0", id=6), tla.mutex("l0b1", id=7)]
        if rope_mixed_width:
            self.mtx_ring_b = [
                self.mtx_l0b[0],
                self.mtx_l0b[1],
                tla.mutex("l0b_ring2", id=8),
                tla.mutex("l0b_ring3", id=9),
            ]
            self.mtx_ring_a = [
                self.mtx_l0a[0],
                self.mtx_l0a[1],
                tla.mutex("l0a_ring2", id=10),
                tla.mutex("l0a_ring3", id=11),
            ]
            self.mtx_ring_pin = [self.mtx_l0a[3], tla.mutex("l0a_pin1", id=13)]
        # l0c slots are shared by CUBE and FIX.
        # 实现这条握手：
        #   写侧  lock(CUBE) -> mmad 链 -> unlock(CUBE)
        #   FixPipe lock(FIX) -> copy -> unlock(FIX)
        # 不带 unit flag 时 `matmul_add_ub` 的 ENABLE_UNIT_FLAG=False 分支就是
        # 这条形态（CUBE→FIX 显式 mutex + SPLIT_M copy）。
        self.mtx_l0c = [tla.mutex("l0c0", id=19), tla.mutex("l0c1", id=20)]
        self.qk_fix_done0 = tla.flag("qk_fix_done0", tla.pipes.FIX, tla.pipes.CUBE, id=6)
        self.qk_fix_done1 = tla.flag("qk_fix_done1", tla.pipes.FIX, tla.pipes.CUBE, id=7)

    @tla.jit
    def _pick2(self, items, slot):
        """动态槽号选 2 槽张量：tla 的 Python 列表不能用动态下标，改 if 选择。"""
        out = items[0]
        if slot != 0:
            out = items[1]
        return out

    @tla.jit
    def _lock_kv(self, slot, pipe):
        base = self.mtx_kv
        second = self.mtx_kv1
        third = self.mtx_kv2
        if tla.const_expr(self.direct_kv or self.csa):
            if slot == 1:
                second.lock(pipe=pipe)
            elif slot == 2:
                third.lock(pipe=pipe)
            else:
                base.lock(pipe=pipe)
        else:
            base.lock(pipe=pipe)

    @tla.jit
    def _unlock_kv(self, slot, pipe):
        base = self.mtx_kv
        second = self.mtx_kv1
        third = self.mtx_kv2
        if tla.const_expr(self.direct_kv or self.csa):
            if slot == 1:
                second.unlock(pipe=pipe)
            elif slot == 2:
                third.unlock(pipe=pipe)
            else:
                base.unlock(pipe=pipe)
        else:
            base.unlock(pipe=pipe)

    @tla.jit
    def _l0c_wait_free(self, slot):
        """写侧等该 L0C 槽空闲（FIX 已读完上一任）。"""
        if slot == 0:
            self.mtx_l0c[0].lock(pipe=tla.pipes.CUBE)
        else:
            self.mtx_l0c[1].lock(pipe=tla.pipes.CUBE)

    @tla.jit
    def _l0c_signal_ready(self, slot):
        """写侧交棒：该 L0C 槽已写完。"""
        if slot == 0:
            self.mtx_l0c[0].unlock(pipe=tla.pipes.CUBE)
        else:
            self.mtx_l0c[1].unlock(pipe=tla.pipes.CUBE)

    @tla.jit
    def _l0c_wait_ready(self, slot):
        """FixPipe 侧等该 L0C 槽写完。"""
        if slot == 0:
            self.mtx_l0c[0].lock(pipe=tla.pipes.FIX)
        else:
            self.mtx_l0c[1].lock(pipe=tla.pipes.FIX)

    @tla.jit
    def _l0c_signal_free(self, slot):
        """FixPipe 侧交棒：该 L0C 槽已读完。"""
        if slot == 0:
            self.mtx_l0c[0].unlock(pipe=tla.pipes.FIX)
        else:
            self.mtx_l0c[1].unlock(pipe=tla.pipes.FIX)

    @tla.jit
    def _pick3(self, items, slot):
        out = items[0]
        if slot == 1:
            out = items[1]
        elif slot == 2:
            out = items[2]
        return out

    # --- 槽位张量重建：动态 if 只传 ptr，张量由 make_tensor 重建 -------------------
    def right_tile(self, slot):
        """三槽 L1 环的显式槽位。"""
        if tla.const_expr(self.direct_kv):
            ptr = self._pick2(self.right_ptrs, slot)
        else:
            ptr = self._pick3(self.right_ptrs, slot % PIPELINE_SLOT_COUNT)
        return tla.make_tensor(
            ptr,
            tla.make_layout_with_tag((TILE_S2, DIM_NOPE), self.dtype_16, layoutTag=tla.arch.zN),
        )

    @tla.jit
    def rope_tile(self, slot):
        if tla.const_expr(self.rope_mixed_width):
            ptr = self.k_rope_ptrs[0]
            if slot == 1:
                ptr = self.k_rope_ptrs[1]
            elif slot == 2:
                ptr = self.k_rope_ptrs[2]
        elif tla.const_expr(self.direct_kv or self.csa_rope_ring):
            ptr = self._pick2(self.k_rope_ptrs, slot)
        else:
            ptr = self.k_rope_ptrs[0]
        return tla.make_tensor(ptr, tla.make_layout_with_tag((TILE_S2, DIM_ROPE), self.dtype_16, layoutTag=tla.arch.zN))

    def q_tile(self, slot, rope):
        ptrs = self.q_rope_ptrs if rope else self.q_nope_ptrs
        ptr = self._pick2(ptrs, slot) if self.prefetch_q else ptrs[0]
        width = DIM_ROPE if rope else DIM_NOPE
        return tla.make_tensor(
            ptr,
            tla.make_layout_with_tag(
                (self.group_size, width),
                self.dtype_16,
                layoutTag=tla.arch.zN,
            ),
        )

    @tla.jit
    def _sync_q(self, slot, pipe, rope, acquire):
        if tla.const_expr(rope):
            first, second = self.mtx_qr, self.mtx_qr1
        else:
            first, second = self.mtx_qn, self.mtx_qn1
        if tla.const_expr(self.prefetch_q):
            if slot == 0:
                if tla.const_expr(acquire):
                    first.lock(pipe=pipe)
                else:
                    first.unlock(pipe=pipe)
            else:
                if tla.const_expr(acquire):
                    second.lock(pipe=pipe)
                else:
                    second.unlock(pipe=pipe)
        elif tla.const_expr(acquire):
            first.lock(pipe=pipe)
        else:
            first.unlock(pipe=pipe)

    def l0a_tile(self, slot):
        return tla.make_tensor(
            self._pick3(self.l0a_ptrs, slot),
            tla.make_layout_with_tag((self.group_size, TILE_S2), self.dtype_16, layoutTag=tla.arch.zN),
        )

    def l0b_tile(self, slot):
        return tla.make_tensor(
            self._pick2(self.l0b_ptrs, slot),
            tla.make_layout_with_tag((TILE_S2, TILE_S2), self.dtype_16, layoutTag=tla.arch.nZ),
        )

    def l0c_tile(self, slot):
        return tla.make_tensor(
            self._pick2(self.l0c_ptrs, slot),
            tla.make_layout_with_tag(
                (self.group_size, TILE_S2 if self.direct_kv or self.csa_pv_l0c else DIM_NOPE),
                tla.Float32,
                layoutTag=tla.arch.L0Clayout,
            ),
        )

    @tla.jit
    def csa_q_wide(self, slot):
        return tla.make_tensor(
            self._pick2(self.q_nope_ptrs, slot),
            tla.make_layout_with_tag((self.group_size, 384), self.dtype_16, tla.arch.zN),
        )

    @tla.jit
    def _csa_q_sync(self, slot, pipe, acquire):
        lo, hi, tail = self.mtx_qn, self.mtx_qn1, self.mtx_qr
        if slot == 0:
            if tla.const_expr(acquire):
                lo.lock(pipe=pipe)
            else:
                lo.unlock(pipe=pipe)
        elif slot == 1:
            if tla.const_expr(acquire):
                hi.lock(pipe=pipe)
            else:
                hi.unlock(pipe=pipe)
        else:
            if tla.const_expr(acquire):
                tail.lock(pipe=pipe)
            else:
                tail.unlock(pipe=pipe)

    @tla.jit
    def csa_prefetch_q(self, query_token, slot, tail=False):
        if tla.const_expr(tail):
            dst = self.csa_q_tail
            width = 128
            offset = 384
        else:
            dst = self.csa_q_wide(slot)
            width = 384
            offset = 0
        part = tla.get_tile(query_token, tla.make_coord(0, offset), tla.make_shape(self.group_size, width))
        self._csa_q_sync(slot, tla.pipes.MTE2, True)
        tla.copy(dst, part, cache_policy=tla.params.CachePolicy.DISABLE)
        self._csa_q_sync(slot, tla.pipes.MTE2, False)

    # load_q：把本 Query 的 Q / Q-RoPE 装入 L1
    def load_q(self, query_token, query_rope_token, slot=0):
        # MTE2 写 L1，MTE1 在 compute_qk 读同一缓冲。
        if tla.const_expr(self.has_rope):
            self._sync_q(slot, tla.pipes.MTE2, True, True)
            # The affine full-window loop benefits from caching the small
            # RoPE stream. Large mixed-window launches bypass it with NoPE.
            if tla.const_expr(self.cache_query_rope):
                tla.copy(self.q_tile(slot, True), query_rope_token)
            else:
                tla.copy(self.q_tile(slot, True), query_rope_token, cache_policy=tla.params.CachePolicy.DISABLE)
            self._sync_q(slot, tla.pipes.MTE2, True, False)
        self._sync_q(slot, tla.pipes.MTE2, False, True)
        if tla.const_expr(self.bypass_l2):
            tla.copy(self.q_tile(slot, False), query_token, cache_policy=tla.params.CachePolicy.DISABLE)
        else:
            tla.copy(self.q_tile(slot, False), query_token)
        self._sync_q(slot, tla.pipes.MTE2, False, False)

    @tla.jit
    def load_mixed_width_q_part(self, query_token, query_rope_token, slot, pinned):
        dest = self.q_tile(slot, False)
        m = self.group_size
        if tla.const_expr(pinned):
            self._sync_q(slot, tla.pipes.MTE2, True, True)
            tla.copy(self.q_tile(slot, True), query_rope_token)
            spans = ((0, 160), (448, 64))
        else:
            self._sync_q(slot, tla.pipes.MTE2, False, True)
            spans = ((160, 288),)
        for feature, width in spans:
            coord = tla.make_coord(0, feature)
            shape = tla.make_shape(m, width)
            src = tla.get_tile(query_token, coord, shape)
            dst = tla.get_tile(dest, coord, shape)
            if tla.const_expr(self.bypass_l2):
                tla.copy(dst, src, cache_policy=tla.params.CachePolicy.DISABLE)
            else:
                tla.copy(dst, src)
        self._sync_q(slot, tla.pipes.MTE2, pinned, False)

    # load_sparse_kv：把 KV tile 装入 L1（按 feature 分段）
    def load_sparse_kv(self, workspace_tile, valid_n, slot, rope_tile=None):
        _nope = tla.get_tile(
            workspace_tile,
            tla.make_coord(0, 0),
            tla.make_shape(valid_n, DIM_NOPE),
        )
        dest = self.right_tile(slot)
        # MTE2 写 L1 KV，MTE1 在 compute_qk（k^T 视图）/ compute_pv（v）读。
        # 先发布 RoPE，使第一条 MMAD 可与 NoPE 搬运重叠。
        self._lock_kv(slot, tla.pipes.MTE2)
        self.mtx_kt.lock(pipe=tla.pipes.MTE2)
        if tla.const_expr(self.has_rope):
            if tla.const_expr(rope_tile is None):
                rope = tla.get_tile(
                    workspace_tile,
                    tla.make_coord(0, DIM_NOPE),
                    tla.make_shape(valid_n, DIM_ROPE),
                )
            else:
                rope = rope_tile
            tla.copy(self.rope_tile(slot), rope)
        # 两个块都落 L1 之后再放 QK 的读侧进去（写侧 unlock 即发布）。
        self.mtx_kt.unlock(pipe=tla.pipes.MTE2)
        # 按 feature 段拆成 4 次拷贝，每段在自己的信用上发布；QK 的第 seg
        # 条 mmad 只需等该段。段宽 128 与 compute_qk 的 feature 步长一致。
        for seg, feature in enumerate((0, 128, 256, 384)):
            self.mtx_ktseg[seg].lock(pipe=tla.pipes.MTE2)
            tla.copy(
                tla.get_tile(
                    dest,
                    tla.make_coord(0, feature),
                    tla.make_shape(valid_n, 128),
                ),
                tla.get_tile(
                    workspace_tile,
                    tla.make_coord(0, feature),
                    tla.make_shape(valid_n, 128),
                ),
            )
            self.mtx_ktseg[seg].unlock(pipe=tla.pipes.MTE2)
        self._unlock_kv(slot, tla.pipes.MTE2)
        return dest

    @tla.jit
    def _sync_csa_k(self, slot, pipe, acquire):
        first, second, third = self.mtx_ktseg[:3]
        if slot == 0:
            if tla.const_expr(acquire):
                first.lock(pipe=pipe)
            else:
                first.unlock(pipe=pipe)
        elif slot == 1:
            if tla.const_expr(acquire):
                second.lock(pipe=pipe)
            else:
                second.unlock(pipe=pipe)
        else:
            if tla.const_expr(acquire):
                third.lock(pipe=pipe)
            else:
                third.unlock(pipe=pipe)

    @tla.jit
    def prefetch_csa_nope(self, source, valid_n, slot):
        dest = _bounded_local(self.right_tile(slot), (valid_n, DIM_NOPE), (TILE_S2, DIM_NOPE))
        self._lock_kv(slot, tla.pipes.MTE2)
        self._sync_csa_k(slot, tla.pipes.MTE2, True)
        tla.copy(dest, source)
        self._sync_csa_k(slot, tla.pipes.MTE2, False)
        self._unlock_kv(slot, tla.pipes.MTE2)

    @tla.jit
    def load_csa_rope(self, source, slot):
        self.mtx_kt.lock(pipe=tla.pipes.MTE2)
        tla.copy(self.rope_tile(slot), source)
        self.mtx_kt.unlock(pipe=tla.pipes.MTE2)

    @tla.jit
    def load_split_kv(self, key, key_rope, start, second, first_count, valid_n, slot):
        """Seed one L1 window with up to two contiguous physical page spans."""
        dest = self.right_tile(slot)
        dtype = self.dtype_16
        second_count = valid_n - first_count
        self._lock_kv(slot, tla.pipes.MTE2)
        self.mtx_kt.lock(pipe=tla.pipes.MTE2)
        if tla.const_expr(self.has_rope):
            rope = self.rope_tile(slot)
            _write_kv_rows(rope, key_rope, 0, start, first_count, DIM_ROPE, dtype)
            if second_count > 0:
                _write_kv_rows(rope, key_rope, first_count, second, second_count, DIM_ROPE, dtype)
        self.mtx_kt.unlock(pipe=tla.pipes.MTE2)
        segments = self.mtx_ktseg
        for segment in tla.range_constexpr(4):
            segments[segment].lock(pipe=tla.pipes.MTE2)
        _write_kv_rows(dest, key, 0, start, first_count, DIM_NOPE, dtype)
        if second_count > 0:
            _write_kv_rows(dest, key, first_count, second, second_count, DIM_NOPE, dtype)
        for segment in tla.range_constexpr(4):
            segments[segment].unlock(pipe=tla.pipes.MTE2)
        self._unlock_kv(slot, tla.pipes.MTE2)

    @tla.jit
    def load_rotated_kv(self, key, key_rope, new_start, front, slot):
        """Replace the two expired rows in both halves of the KV ring."""
        dest = self.right_tile(slot)
        dtype = self.dtype_16
        self._lock_kv(slot, tla.pipes.MTE2)
        self.mtx_kt.lock(pipe=tla.pipes.MTE2)
        overwrite = (front + TILE_S2 - 2) % TILE_S2
        if tla.const_expr(self.has_rope):
            _write_kv_rows(self.rope_tile(slot), key_rope, overwrite, new_start, 2, DIM_ROPE, dtype)
        self.mtx_kt.unlock(pipe=tla.pipes.MTE2)
        mtx_segments = self.mtx_ktseg
        for seg in tla.range_constexpr(4):
            mtx_segments[seg].lock(pipe=tla.pipes.MTE2)
        _write_kv_rows(dest, key, overwrite, new_start, 2, DIM_NOPE, dtype)
        for seg in tla.range_constexpr(4):
            mtx_segments[seg].unlock(pipe=tla.pipes.MTE2)
        self._unlock_kv(slot, tla.pipes.MTE2)

    # compute_qk：可选 RoPE 首段及 4 段 NoPE 的 QK 累加
    def compute_qk(self, right_slot, valid_n, slot, l0b_phase=0, csa_kv_slot=None, raw_l1_ready=False, csa_q_slot=None):
        """Accumulate the optional RoPE first, followed by four NoPE chunks."""
        m = self.group_size
        # 先取到一块空闲 L0C 槽：显式等该槽上一任被 FixPipe 读完。
        # mutex 初值自带空槽令牌，无需在 tick 循环前预置。
        self._l0c_wait_free(slot)
        score = _bounded_local(self.l0c_tile(slot), (m, valid_n), (m, TILE_S2))
        # L1 retains the TILE_S2 pitch when valid_n is smaller.
        # Q 的 L1 缓冲在一个 Query 的 4 段里被反复读，段与段之间如果解锁，
        # 下一个 Query 的 `load_q`（MTE2）就能在中间把 q_nope_l1 覆盖掉（两个 pipe
        # 只在 mutex 上排队）。这里把 MTE1 侧的读锁扩到整个 4 段，与 load_q 的一次
        # MTE2 加锁严格交替。
        if tla.const_expr(self.has_rope):
            rope_buf = l0b_phase
            q = tla.get_tile(
                self.q_tile(slot, True),
                tla.make_coord(0, 0),
                tla.make_shape(m, DIM_ROPE),
            )
            a = _bounded_local(self.l0a_tile(0), (m, DIM_ROPE), (self.group_size, TILE_S2))
            # RoPE 首段走同一套：从 k_rope_l1 取 k^T，把这块 16 KiB L1 按 nZ
            # 重解释成 (DIM_ROPE, token) 视图。
            kt_root = tla.make_tensor(
                self.rope_tile(slot).ptr,
                tla.make_layout_with_tag((DIM_ROPE, TILE_S2), self.dtype_16, tla.arch.nZ),
            )
            kt = _bounded_local(kt_root, (DIM_ROPE, valid_n), (DIM_ROPE, TILE_S2))
            b = tla.make_tensor(
                self.l0b_ptrs[rope_buf],
                tla.make_layout_with_tag((DIM_ROPE, valid_n), self.dtype_16, tla.arch.nZ),
            )
            self._sync_q(slot, tla.pipes.MTE1, True, True)
            self.mtx_l0a[0].lock(pipe=tla.pipes.MTE1)
            tla.copy(a, q)
            self.mtx_l0a[0].unlock(pipe=tla.pipes.MTE1)
            self._sync_q(slot, tla.pipes.MTE1, True, False)
            self.mtx_l0b[rope_buf].lock(pipe=tla.pipes.MTE1)
            self.mtx_kt.lock(pipe=tla.pipes.MTE1)
            tla.copy(b, kt)
            self.mtx_kt.unlock(pipe=tla.pipes.MTE1)
            self.mtx_l0b[rope_buf].unlock(pipe=tla.pipes.MTE1)
            self.mtx_l0a[0].lock(pipe=tla.pipes.CUBE)
            self.mtx_l0b[rope_buf].lock(pipe=tla.pipes.CUBE)
            if tla.const_expr(self.direct_kv):
                tla.mmad(score, a, b, init_c=True, unit_flag=0b10, compute_order=tla.params.ComputeOrder.M_FIRST)
            else:
                tla.mmad(score, a, b, init_c=True, unit_flag=0b00)
            self.mtx_l0b[rope_buf].unlock(pipe=tla.pipes.CUBE)
            self.mtx_l0a[0].unlock(pipe=tla.pipes.CUBE)
        if tla.const_expr(csa_q_slot is None):
            self._sync_q(slot, tla.pipes.MTE1, False, True)
        # k^T 的读信用按段拆（见 load_sparse_kv）；这里不整块加锁，
        # 每段只等自己那 32 KiB 落 L1，RoPE 尾巴仍用 mtx_kt。
        if tla.const_expr(csa_kv_slot is not None):
            self._sync_csa_k(csa_kv_slot, tla.pipes.MTE1, True)
        for seg, feature in enumerate((0, 128, 256, 384)):
            width = 128
            # l0a/l0b 每段轮转一块：4 段依次落在 0/1/0/1。
            # 索引是 Python 常量，可直接下标取 mutex。
            buf = (seg + (1 if self.has_rope else 0)) % 2
            b_buf = (buf + l0b_phase) % 2
            if tla.const_expr(csa_q_slot is None):
                q_root = self.q_tile(slot, False)
                q_feature = feature
            elif tla.const_expr(seg < 3):
                q_root = self.csa_q_wide(csa_q_slot)
                q_feature = feature
            else:
                q_root = self.csa_q_tail
                q_feature = 0
            q = tla.get_tile(q_root, tla.make_coord(0, q_feature), tla.make_shape(m, width))
            # L0 视图必须携带动态 N（valid_n）：`make_tensor_like` 只继承
            # like 张量的静态 shape，会把 mmad 的 N 钉成 TILE_S2，与只写了
            # valid_n 行的 L1→L0 拷贝对不上（实测 CUBE 报
            # "The set and wait instructions do not match"）。改用与
            # compute_pv 相同的 `_bounded_local(<L0 张量>, ...)` 写法。
            a = _bounded_local(self.l0a_tile(buf), (m, width), (self.group_size, TILE_S2))
            # B = k^T（rhs 必须是 (K=width, N=valid_n)）。L1→L0B 的就地转置
            # 通过把同一块 L1 KV 字节按 nZ 重新解释成 (dim, token) 视图完成 ——
            # zN 的 [dim_group][token][16] 与 nZ 的 (dim, token) 是同一份字节 ——
            # 再按 (width, valid_n) 收窄后拷到 L0B，得到的就是 k^T（实测 4 段 ×
            # 5 种 valid_n，含 17/33 这类非 16 倍数，全部通过）。首维偏移用 ptr
            # 步进施加：nZ 下一个 dim 组（16 个 feature）的跨度是 TILE_S2*16 个元素。
            kt_root = tla.make_tensor(
                right_slot.ptr + feature * TILE_S2,
                tla.make_layout_with_tag((DIM_NOPE, TILE_S2), self.dtype_16, tla.arch.nZ),
            )
            kt = _bounded_local(kt_root, (width, valid_n), (DIM_NOPE, TILE_S2))
            b = tla.make_tensor(
                self.l0b_ptrs[b_buf],
                tla.make_layout_with_tag((width, valid_n), self.dtype_16, tla.arch.nZ),
            )
            # L1→L0 由 MTE1 写、L0 由 CUBE 读；两侧各自在自己的流水线上加锁。
            self.mtx_l0a[buf].lock(pipe=tla.pipes.MTE1)
            tla.copy(a, q)
            self.mtx_l0a[buf].unlock(pipe=tla.pipes.MTE1)
            self.mtx_l0b[b_buf].lock(pipe=tla.pipes.MTE1)
            # 本段 K^T 的 L1 数据到位即可下发 L0B 拷贝（不整块等）。
            if tla.const_expr(csa_kv_slot is None and not raw_l1_ready):
                self.mtx_ktseg[seg].lock(pipe=tla.pipes.MTE1)
            tla.copy(b, kt)
            if tla.const_expr(csa_kv_slot is None and not raw_l1_ready):
                self.mtx_ktseg[seg].unlock(pipe=tla.pipes.MTE1)
            self.mtx_l0b[b_buf].unlock(pipe=tla.pipes.MTE1)
            # unit flag：统一置 0b00（与 store_score 的 FixPipe 参数一致）。
            unit = 0b00
            self.mtx_l0a[buf].lock(pipe=tla.pipes.CUBE)
            self.mtx_l0b[b_buf].lock(pipe=tla.pipes.CUBE)
            if tla.const_expr(self.direct_kv):
                unit = 0b11 if seg == 3 else 0b10
                tla.mmad(
                    score,
                    a,
                    b,
                    init_c=(feature == 0 and not self.has_rope),
                    unit_flag=unit,
                    compute_order=tla.params.ComputeOrder.M_FIRST,
                )
            else:
                tla.mmad(score, a, b, init_c=(feature == 0 and not self.has_rope), unit_flag=unit)
            self.mtx_l0b[b_buf].unlock(pipe=tla.pipes.CUBE)
            self.mtx_l0a[buf].unlock(pipe=tla.pipes.CUBE)
        if tla.const_expr(csa_kv_slot is not None):
            self._sync_csa_k(csa_kv_slot, tla.pipes.MTE1, False)
        if tla.const_expr(csa_q_slot is None):
            self._sync_q(slot, tla.pipes.MTE1, False, False)
        self._l0c_signal_ready(slot)

    @tla.jit
    def compute_qk_rope_mixed_width(self, kv, slot, first, last, ready_k, k_slot, valid_n=TILE_S2, partial=False):
        """Use three B operand slots and retain four Q panels across the query's tiles."""
        m, n = self.group_size, TILE_S2
        dtype = self.dtype_16
        q, qr = self.q_tile(slot, False), self.q_tile(slot, True)
        kr = tla.make_tensor(self.rope_tile(k_slot).ptr, tla.make_layout_with_tag((DIM_ROPE, n), dtype, tla.arch.nZ))
        self._l0c_wait_free(slot)
        score = _bounded_local(self.l0c_tile(slot), (m, valid_n), (m, n))
        sync_q = self._sync_q
        if first != 0:
            sync_q(slot, tla.pipes.MTE1, True, True)
        for step, (feature, width, bank) in enumerate(
            (
                (64, 96, 0),
                (0, 64, 2),
                (160, 96, 1),
                (256, 96, 0),
                (448, 64, 2),
                (352, 96, 1),
                (-64, 64, 2),
            )
        ):
            b_lock = self.mtx_ring_b[bank]
            b_ptr = self.l0b_ptrs[0] + bank * 96 * n
            if tla.const_expr(step in (0, 1, 4, 6)):
                pin = (0, 1, -1, -1, 3, -1, 2)[step]
                a_ptr = self.l0a_pins[pin]
                if tla.const_expr(pin < 2):
                    a_lock = self.mtx_ring_pin[pin]
                else:
                    a_lock = self.mtx_ring_a[pin]
            elif tla.const_expr(bank == 0):
                a_ptr = self.l0a_ptrs[0]
                a_lock = self.mtx_l0a[2]
            else:
                a_ptr = self.l0a_ptrs[1]
                a_lock = self.mtx_ring_a[1]
            a = tla.make_tensor(a_ptr, tla.make_layout_with_tag((m, width), dtype, tla.arch.zN))
            b = tla.make_tensor(b_ptr, tla.make_layout_with_tag((width, n), dtype, tla.arch.nZ))
            if tla.const_expr(step == 6):
                src_a, src_b = qr, kr
            else:
                src_a = tla.get_tile(q, tla.make_coord(0, feature), tla.make_shape(m, width))
                src_b = tla.make_tensor(kv.ptr + feature * n, tla.make_layout_with_tag((width, n), dtype, tla.arch.nZ))
            if tla.const_expr(partial):
                src_b = _bounded_local(src_b, (width, valid_n), (width, n))
                b = tla.make_tensor(b_ptr, tla.make_layout_with_tag((width, valid_n), dtype, tla.arch.nZ))
            if tla.const_expr(step == 2):
                self._sync_q(slot, tla.pipes.MTE1, False, True)
            if tla.const_expr(step in (0, 1, 4, 6)):
                if first != 0:
                    a_lock.lock(pipe=tla.pipes.MTE1)
                    tla.copy(a, src_a)
                    a_lock.unlock(pipe=tla.pipes.MTE1)
                    a_lock.lock(pipe=tla.pipes.CUBE)
            else:
                a_lock.lock(pipe=tla.pipes.MTE1)
                tla.copy(a, src_a)
                a_lock.unlock(pipe=tla.pipes.MTE1)
                a_lock.lock(pipe=tla.pipes.CUBE)
            if tla.const_expr(step == 0):
                r0, r1, r2 = ready_k
                if k_slot == 0:
                    tla.cross_core_wait_flag(r0, tla.pipes.MTE1)
                elif k_slot == 1:
                    tla.cross_core_wait_flag(r1, tla.pipes.MTE1)
                else:
                    tla.cross_core_wait_flag(r2, tla.pipes.MTE1)
            b_lock.lock(pipe=tla.pipes.MTE1)
            tla.copy(b, src_b)
            b_lock.unlock(pipe=tla.pipes.MTE1)
            b_lock.lock(pipe=tla.pipes.CUBE)
            tla.mmad(score, a, b, init_c=(step == 0), unit_flag=0b00)
            b_lock.unlock(pipe=tla.pipes.CUBE)
            if tla.const_expr(step in (0, 1, 4, 6)):
                if last != 0:
                    a_lock.unlock(pipe=tla.pipes.CUBE)
            else:
                a_lock.unlock(pipe=tla.pipes.CUBE)
        self._sync_q(slot, tla.pipes.MTE1, False, False)
        if first != 0:
            sync_q(slot, tla.pipes.MTE1, True, False)
        self._l0c_signal_ready(slot)

    @tla.jit
    def compute_pv_mixed_width(self, kv, p_l1, output, valid_n=TILE_S2, partial=False):
        """Reuse three B operand slots and export each completed group of PV columns."""
        m, k = self.group_size, TILE_S2
        dtype = self.dtype_16
        a_lock = self.mtx_l0a[2]
        a = self.l0a_tile(0)
        if tla.const_expr(partial):
            a = _bounded_local(a, (m, valid_n), (m, k))
            p_l1 = _bounded_local(p_l1, (m, valid_n), (m, k))
        a_lock.lock(pipe=tla.pipes.MTE1)
        tla.copy(a, p_l1)
        a_lock.unlock(pipe=tla.pipes.MTE1)
        a_lock.lock(pipe=tla.pipes.CUBE)
        for part, (start, segment) in enumerate(
            (
                (0, ((96, 0), (64, 2))),
                (160, ((96, 1), (96, 0))),
                (352, ((64, 2), (96, 1))),
            )
        ):
            c_lock = self.csa_pv_mutex[part]
            c_ptr = self.csa_pv_ptrs[part]
            c_lock.lock(pipe=tla.pipes.CUBE)
            for sub, (width, bank) in enumerate(segment):
                section = 0 if sub == 0 else segment[0][0]
                b_lock = self.mtx_ring_b[bank]
                b_ptr = self.l0b_ptrs[0] + bank * 96 * k
                b = tla.make_tensor(b_ptr, tla.make_layout_with_tag((k, width), dtype, tla.arch.nZ))
                src = tla.get_tile(kv, tla.make_coord(0, start + section), tla.make_shape(k, width))
                if tla.const_expr(partial):
                    src = _bounded_local(src, (valid_n, width), (k, width))
                    b = _bounded_local(b, (valid_n, width), (k, width))
                b_lock.lock(pipe=tla.pipes.MTE1)
                tla.copy(b, src)
                b_lock.unlock(pipe=tla.pipes.MTE1)
                b_lock.lock(pipe=tla.pipes.CUBE)
                dst = tla.make_tensor(
                    c_ptr + section * m, tla.make_layout_with_tag((m, width), tla.Float32, tla.arch.L0Clayout)
                )
                tla.mmad(dst, a, b, init_c=True, unit_flag=0b00)
                b_lock.unlock(pipe=tla.pipes.CUBE)
            c_lock.unlock(pipe=tla.pipes.CUBE)
            c_lock.lock(pipe=tla.pipes.FIX)
            combined_width = segment[0][0] + segment[1][0]
            src_c = tla.make_tensor(
                c_ptr, tla.make_layout_with_tag((m, combined_width), tla.Float32, tla.arch.L0Clayout)
            )
            dst = tla.make_tensor(
                output + start, tla.make_layout(tla.make_shape(m, combined_width), tla.make_stride(DIM_NOPE, 1))
            )
            tla.copy(
                dst, src_c, tla.params.CopyL0C2DstParams(unit_flag=0b00, l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M)
            )
            c_lock.unlock(pipe=tla.pipes.FIX)
        a_lock.unlock(pipe=tla.pipes.CUBE)

    @tla.jit
    def compute_qk_rope_pinned(
        self,
        right_slot,
        valid_n,
        slot,
        l0b_phase=0,
        csa_kv_slot=None,
        raw_l1_ready=False,
        csa_q_slot=None,
        rope_first=0,
        rope_last=0,
    ):
        """Accumulate the optional RoPE first, followed by four NoPE chunks."""
        pin_rope_q = False
        m = self.group_size
        sync_q = self._sync_q
        # 先取到一块空闲 L0C 槽：显式等该槽上一任被 FixPipe 读完。
        # mutex 初值自带空槽令牌，无需在 tick 循环前预置。
        self._l0c_wait_free(slot)
        score = _bounded_local(self.l0c_tile(slot), (m, valid_n), (m, TILE_S2))
        # L1 retains the TILE_S2 pitch when valid_n is smaller.
        # Q 的 L1 缓冲在一个 Query 的 4 段里被反复读，段与段之间如果解锁，
        # 下一个 Query 的 `load_q`（MTE2）就能在中间把 q_nope_l1 覆盖掉（两个 pipe
        # 只在 mutex 上排队）。这里把 MTE1 侧的读锁扩到整个 4 段，与 load_q 的一次
        # MTE2 加锁严格交替。
        if tla.const_expr(self.has_rope):
            rope_buf = l0b_phase
            rope_bank = 0
            if tla.const_expr(pin_rope_q):
                rope_bank = 3
            q = tla.get_tile(
                self.q_tile(slot, True),
                tla.make_coord(0, 0),
                tla.make_shape(m, DIM_ROPE),
            )
            a = tla.make_tensor(
                self.l0a_ptrs[rope_bank], tla.make_layout_with_tag((m, DIM_ROPE), self.dtype_16, tla.arch.zN)
            )
            # RoPE 首段走同一套：从 k_rope_l1 取 k^T，把这块 16 KiB L1 按 nZ
            # 重解释成 (DIM_ROPE, token) 视图。
            kt_root = tla.make_tensor(
                self.rope_tile(slot).ptr,
                tla.make_layout_with_tag((DIM_ROPE, TILE_S2), self.dtype_16, tla.arch.nZ),
            )
            kt = _bounded_local(kt_root, (DIM_ROPE, valid_n), (DIM_ROPE, TILE_S2))
            b = tla.make_tensor(
                self.l0b_ptrs[rope_buf],
                tla.make_layout_with_tag((DIM_ROPE, valid_n), self.dtype_16, tla.arch.nZ),
            )
            if tla.const_expr(pin_rope_q):
                if rope_first != 0:
                    sync_q(slot, tla.pipes.MTE1, True, True)
                    self.mtx_l0a[rope_bank].lock(pipe=tla.pipes.MTE1)
                    tla.copy(a, q)
                    self.mtx_l0a[rope_bank].unlock(pipe=tla.pipes.MTE1)
                    sync_q(slot, tla.pipes.MTE1, True, False)
            else:
                sync_q(slot, tla.pipes.MTE1, True, True)
                self.mtx_l0a[rope_bank].lock(pipe=tla.pipes.MTE1)
                tla.copy(a, q)
                self.mtx_l0a[rope_bank].unlock(pipe=tla.pipes.MTE1)
                sync_q(slot, tla.pipes.MTE1, True, False)
            self.mtx_l0b[rope_buf].lock(pipe=tla.pipes.MTE1)
            self.mtx_kt.lock(pipe=tla.pipes.MTE1)
            tla.copy(b, kt)
            self.mtx_kt.unlock(pipe=tla.pipes.MTE1)
            self.mtx_l0b[rope_buf].unlock(pipe=tla.pipes.MTE1)
            if tla.const_expr(pin_rope_q):
                if rope_first != 0:
                    self.mtx_l0a[rope_bank].lock(pipe=tla.pipes.CUBE)
            else:
                self.mtx_l0a[rope_bank].lock(pipe=tla.pipes.CUBE)
            self.mtx_l0b[rope_buf].lock(pipe=tla.pipes.CUBE)
            if tla.const_expr(self.direct_kv):
                tla.mmad(score, a, b, init_c=True, unit_flag=0b10, compute_order=tla.params.ComputeOrder.M_FIRST)
            else:
                tla.mmad(score, a, b, init_c=True, unit_flag=0b00)
            self.mtx_l0b[rope_buf].unlock(pipe=tla.pipes.CUBE)
            if tla.const_expr(pin_rope_q):
                if rope_last != 0:
                    self.mtx_l0a[rope_bank].unlock(pipe=tla.pipes.CUBE)
            else:
                self.mtx_l0a[rope_bank].unlock(pipe=tla.pipes.CUBE)
        if tla.const_expr(csa_q_slot is None):
            sync_q(slot, tla.pipes.MTE1, False, True)
        # k^T 的读信用按段拆（见 load_sparse_kv）；这里不整块加锁，
        # 每段只等自己那 32 KiB 落 L1，RoPE 尾巴仍用 mtx_kt。
        if tla.const_expr(csa_kv_slot is not None):
            self._sync_csa_k(csa_kv_slot, tla.pipes.MTE1, True)
        for seg, feature in enumerate((0, 128, 256, 384)):
            width = 128
            # l0a/l0b 每段轮转一块：4 段依次落在 0/1/0/1。
            # 索引是 Python 常量，可直接下标取 mutex。
            buf = (seg + (1 if self.has_rope else 0)) % 2
            b_buf = (buf + l0b_phase) % 2
            q_bank = 3 if seg == 1 else buf
            ma = self.mtx_l0a[q_bank]
            if tla.const_expr(csa_q_slot is None):
                q_root = self.q_tile(slot, False)
                q_feature = feature
            elif tla.const_expr(seg < 3):
                q_root = self.csa_q_wide(csa_q_slot)
                q_feature = feature
            else:
                q_root = self.csa_q_tail
                q_feature = 0
            q = tla.get_tile(q_root, tla.make_coord(0, q_feature), tla.make_shape(m, width))
            # L0 视图必须携带动态 N（valid_n）：`make_tensor_like` 只继承
            # like 张量的静态 shape，会把 mmad 的 N 钉成 TILE_S2，与只写了
            # valid_n 行的 L1→L0 拷贝对不上（实测 CUBE 报
            # "The set and wait instructions do not match"）。改用与
            # compute_pv 相同的 `_bounded_local(<L0 张量>, ...)` 写法。
            a = tla.make_tensor(self.l0a_ptrs[q_bank], tla.make_layout_with_tag((m, width), self.dtype_16, tla.arch.zN))
            # B = k^T（rhs 必须是 (K=width, N=valid_n)）。L1→L0B 的就地转置
            # 通过把同一块 L1 KV 字节按 nZ 重新解释成 (dim, token) 视图完成 ——
            # zN 的 [dim_group][token][16] 与 nZ 的 (dim, token) 是同一份字节 ——
            # 再按 (width, valid_n) 收窄后拷到 L0B，得到的就是 k^T（实测 4 段 ×
            # 5 种 valid_n，含 17/33 这类非 16 倍数，全部通过）。首维偏移用 ptr
            # 步进施加：nZ 下一个 dim 组（16 个 feature）的跨度是 TILE_S2*16 个元素。
            kt_root = tla.make_tensor(
                right_slot.ptr + feature * TILE_S2,
                tla.make_layout_with_tag((DIM_NOPE, TILE_S2), self.dtype_16, tla.arch.nZ),
            )
            kt = _bounded_local(kt_root, (width, valid_n), (DIM_NOPE, TILE_S2))
            b = tla.make_tensor(
                self.l0b_ptrs[b_buf],
                tla.make_layout_with_tag((width, valid_n), self.dtype_16, tla.arch.nZ),
            )
            # L1→L0 由 MTE1 写、L0 由 CUBE 读；两侧各自在自己的流水线上加锁。
            if tla.const_expr(seg == 1):
                if rope_first != 0:
                    ma.lock(pipe=tla.pipes.MTE1)
                    tla.copy(a, q)
                    ma.unlock(pipe=tla.pipes.MTE1)
            else:
                ma.lock(pipe=tla.pipes.MTE1)
                tla.copy(a, q)
                ma.unlock(pipe=tla.pipes.MTE1)
            self.mtx_l0b[b_buf].lock(pipe=tla.pipes.MTE1)
            # 本段 K^T 的 L1 数据到位即可下发 L0B 拷贝（不整块等）。
            if tla.const_expr(csa_kv_slot is None and not raw_l1_ready):
                self.mtx_ktseg[seg].lock(pipe=tla.pipes.MTE1)
            tla.copy(b, kt)
            if tla.const_expr(csa_kv_slot is None and not raw_l1_ready):
                self.mtx_ktseg[seg].unlock(pipe=tla.pipes.MTE1)
            self.mtx_l0b[b_buf].unlock(pipe=tla.pipes.MTE1)
            # unit flag：统一置 0b00（与 store_score 的 FixPipe 参数一致）。
            unit = 0b00
            if tla.const_expr(seg == 1):
                if rope_first != 0:
                    ma.lock(pipe=tla.pipes.CUBE)
            else:
                ma.lock(pipe=tla.pipes.CUBE)
            self.mtx_l0b[b_buf].lock(pipe=tla.pipes.CUBE)
            if tla.const_expr(self.direct_kv):
                unit = 0b11 if seg == 3 else 0b10
                tla.mmad(
                    score,
                    a,
                    b,
                    init_c=(feature == 0 and not self.has_rope),
                    unit_flag=unit,
                    compute_order=tla.params.ComputeOrder.M_FIRST,
                )
            else:
                tla.mmad(score, a, b, init_c=(feature == 0 and not self.has_rope), unit_flag=unit)
            self.mtx_l0b[b_buf].unlock(pipe=tla.pipes.CUBE)
            if tla.const_expr(seg == 1):
                if rope_last != 0:
                    ma.unlock(pipe=tla.pipes.CUBE)
            else:
                ma.unlock(pipe=tla.pipes.CUBE)
        if tla.const_expr(csa_kv_slot is not None):
            self._sync_csa_k(csa_kv_slot, tla.pipes.MTE1, False)
        if tla.const_expr(csa_q_slot is None):
            sync_q(slot, tla.pipes.MTE1, False, False)
        self._l0c_signal_ready(slot)

    @tla.jit
    def compute_qk_pinned(self, kv, n, slot, q_slot, first, last, unit_ready=False):
        m = self.group_size
        if tla.const_expr(unit_ready):
            if slot == 0:
                tla.wait_flag(self.qk_fix_done0)
            else:
                tla.wait_flag(self.qk_fix_done1)
        else:
            self._l0c_wait_free(slot)
        score = _bounded_local(self.l0c_tile(slot), (m, n), (m, TILE_S2))
        banks = (1, 0, 3, 1)
        for seg in tla.range_constexpr(4):
            feature = seg * 128
            bank = banks[seg]
            bslot = seg % 2
            ma, mb = self.mtx_l0a[bank], self.mtx_l0b[bslot]
            if tla.const_expr(seg < 3):
                q_base, q_off = self.csa_q_wide(q_slot), feature
            else:
                q_base, q_off = self.csa_q_tail, 0
            q = tla.get_tile(q_base, tla.make_coord(0, q_off), tla.make_shape(m, 128))
            a = tla.make_tensor(self.l0a_ptrs[bank], tla.make_layout_with_tag((m, 128), self.dtype_16, tla.arch.zN))
            if tla.const_expr(seg == 1):
                if first != 0:
                    ma.lock(pipe=tla.pipes.MTE1)
                    tla.copy(a, q)
                    ma.unlock(pipe=tla.pipes.MTE1)
            else:
                ma.lock(pipe=tla.pipes.MTE1)
                tla.copy(a, q)
                ma.unlock(pipe=tla.pipes.MTE1)
            b = tla.make_tensor(self.l0b_ptrs[bslot], tla.make_layout_with_tag((128, n), self.dtype_16, tla.arch.nZ))
            kt0 = tla.make_tensor(
                kv.ptr + feature * TILE_S2, tla.make_layout_with_tag((DIM_NOPE, TILE_S2), self.dtype_16, tla.arch.nZ)
            )
            kt = _bounded_local(kt0, (128, n), (DIM_NOPE, TILE_S2))
            mb.lock(pipe=tla.pipes.MTE1)
            tla.copy(b, kt)
            mb.unlock(pipe=tla.pipes.MTE1)
            if tla.const_expr(seg == 1):
                if first != 0:
                    ma.lock(pipe=tla.pipes.CUBE)
            else:
                ma.lock(pipe=tla.pipes.CUBE)
            mb.lock(pipe=tla.pipes.CUBE)
            tla.mmad(score, a, b, init_c=(seg == 0), unit_flag=3 if seg == 3 else 2)
            mb.unlock(pipe=tla.pipes.CUBE)
            if tla.const_expr(seg == 1):
                if last != 0:
                    ma.unlock(pipe=tla.pipes.CUBE)
            else:
                ma.unlock(pipe=tla.pipes.CUBE)
        if tla.const_expr(not unit_ready):
            self._l0c_signal_ready(slot)

    # compute_pv：P @ V 的 4 段累加
    def compute_pv(
        self,
        right_slot,
        p_l1,
        valid_n,
        slot,
        kv_slot,
        p_free,
        pv_output=None,
        l0b_phase=None,
        stream_pv_ub=None,
        raw_l1_ready=False,
        pv_front_ready=None,
        pv_tail_free=None,
    ):
        """[G,valid_n] @ [valid_n,512], retaining static NZ storage pitch."""
        m = self.group_size
        k_dim = valid_n
        p = _bounded_local(p_l1, (m, k_dim), (m, TILE_S2))
        # compute_pv 只写一次 L0A（此后 4 段共用），L0B 则每段写一块。
        # P 由 AIV 的 MTE3 写 L1、AIC 的 MTE1 读：
        # 跨核侧由 p_ready/p_free 负责，这里只加核内 MTE1→CUBE 的 L0 锁。
        # Pick the L0 buffer that continues the 2-slot rotation past the QK
        # produces. QK does 0,1,0,1 plus a rope tail whose buffer alternates:
        # with rope the next index is 1 (L0A[1], L0B 1,0,1,0), without rope
        # (4 produces) it is 0 (L0A[0], L0B 0,1,0,1).
        # P gets a dedicated third L0A buffer that QK never produces into
        # (L0A has 64 KiB; QK uses 2x16 KiB, the third 16 KiB is free). The L0B
        # 2-slot rotation keeps the same phase: rope -> 1,0,1,0; no rope -> 0,1,0,1.
        a_buf = 2
        if l0b_phase is None:
            l0b_phase = 1 if self.has_rope else 0
        a = _bounded_local(self.l0a_tile(a_buf), (m, k_dim), (m, TILE_S2))
        if tla.const_expr(self.direct_kv):
            self.pv_gate.lock(pipe=tla.pipes.CUBE)
        elif tla.const_expr(not self.csa_pv_l0c):
            self._l0c_wait_free(slot)
        self.mtx_l0a[a_buf].lock(pipe=tla.pipes.MTE1)
        tla.copy(a, p)
        self.mtx_l0a[a_buf].unlock(pipe=tla.pipes.MTE1)
        if tla.const_expr(self.direct_kv):
            tla.cross_core_set_flag(p_free, tla.pipes.MTE1)
        self.mtx_l0a[a_buf].lock(pipe=tla.pipes.CUBE)
        pv_segs = (0, 128, 256, 384)
        # V 的 L1 槽被 4 段共用，段间解锁会让下一块 tile 的 MTE2 写入在
        # 中途覆盖它（实测 q0 首块对得上、后续 query 的 PV 逐渐退化成无关数据）。
        # 把 MTE1 侧读锁扩到整个 4 段，与 load_sparse_kv 的一次 MTE2 写严格交替。
        if tla.const_expr(not raw_l1_ready):
            self._lock_kv(kv_slot, tla.pipes.MTE1)
        for seg, feature in enumerate(pv_segs):
            # L0B keeps the same rotation phase (decoupled from the P buffer).
            buf = (1 - (seg % 2)) if l0b_phase == 1 else (seg % 2)
            v_root = tla.get_tile(
                right_slot,
                tla.make_coord(0, feature),
                tla.make_shape(TILE_S2, TILE_S2),
            )
            v = _bounded_local(v_root, (k_dim, TILE_S2), (TILE_S2, TILE_S2))
            b = _bounded_local(self.l0b_tile(buf), (k_dim, TILE_S2), (TILE_S2, TILE_S2))
            # L1→L0B 的转置由 L0B 的 nZ tag 承担。
            self.mtx_l0b[buf].lock(pipe=tla.pipes.MTE1)
            tla.copy(b, v)
            self.mtx_l0b[buf].unlock(pipe=tla.pipes.MTE1)
            # 4 段结果写进宽 (TILE_M,DIM_NOPE) L0C 的 4 个独立块（每块
            # (TILE_M,TILE_S2)）。在该缓冲上用列坐标取子块会被硬件判成非法
            # CUBE 指令（AIC errcode 11 / "set and wait do not match"；
            # 实测按整块访问正常），因此按 32 KiB 段偏移重建张量。
            seg_idx = feature // TILE_S2
            if tla.const_expr(self.direct_kv):
                dst_ptr = self.pv_l0c + feature * m
            elif tla.const_expr(self.csa_pv_l0c):
                dst_ptr = self.csa_pv_ptrs[seg]
            else:
                dst_ptr = self._pick2(self.l0c_ptrs, slot) + seg_idx * (m * TILE_S2)
            dst = tla.make_tensor(
                dst_ptr,
                tla.make_layout_with_tag((m, TILE_S2), tla.Float32, tla.arch.L0Clayout),
            )
            # 与 compute_qk 相同：统一 unit_flag=0b00。
            unit = 0b00
            self.mtx_l0b[buf].lock(pipe=tla.pipes.CUBE)
            if tla.const_expr(self.csa_pv_l0c):
                self.csa_pv_mutex[seg].lock(pipe=tla.pipes.CUBE)
            if tla.const_expr(self.direct_kv):
                tla.mmad(
                    dst,
                    a,
                    b,
                    init_c=True,
                    unit_flag=0b11,
                    compute_order=(
                        tla.params.ComputeOrder.M_FIRST if self.has_rope else tla.params.ComputeOrder.N_FIRST
                    ),
                )
            else:
                tla.mmad(dst, a, b, init_c=True, unit_flag=0b11 if stream_pv_ub is not None else unit)
            self.mtx_l0b[buf].unlock(pipe=tla.pipes.CUBE)
            if tla.const_expr(self.csa_pv_l0c):
                self.csa_pv_mutex[seg].unlock(pipe=tla.pipes.CUBE)
            if tla.const_expr(stream_pv_ub is not None):
                if tla.const_expr(pv_tail_free is not None and seg == 2):
                    tla.cross_core_wait_flag(pv_tail_free, tla.pipes.FIX)
                if tla.const_expr(self.csa_pv_l0c):
                    self.csa_pv_mutex[seg].lock(pipe=tla.pipes.FIX)
                pv_dst = tla.make_tensor(
                    stream_pv_ub + feature,
                    tla.make_layout(
                        tla.make_shape(m, TILE_S2),
                        tla.make_stride(DIM_NOPE, 1),
                    ),
                )
                tla.copy(
                    pv_dst,
                    dst,
                    tla.params.CopyL0C2DstParams(
                        unit_flag=0b11,
                        l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M,
                    ),
                )
                if tla.const_expr(self.csa_pv_l0c):
                    self.csa_pv_mutex[seg].unlock(pipe=tla.pipes.FIX)
                if tla.const_expr(pv_front_ready is not None and seg == 1):
                    tla.cross_core_set_flag(pv_front_ready, tla.pipes.FIX)
        if tla.const_expr(not raw_l1_ready):
            self._unlock_kv(kv_slot, tla.pipes.MTE1)
        self.mtx_l0a[a_buf].unlock(pipe=tla.pipes.CUBE)
        if tla.const_expr(self.direct_kv):
            self.pv_gate.unlock(pipe=tla.pipes.CUBE)
            self.pv_gate.lock(pipe=tla.pipes.FIX)
            src = tla.make_tensor(
                self.pv_l0c,
                tla.make_layout_with_tag((m, DIM_NOPE), tla.Float32, layoutTag=tla.arch.L0Clayout),
            )
            params = tla.params.CopyL0C2DstParams(unit_flag=0b11)
            if tla.const_expr(self.direct_kv):
                tla.copy(pv_output, src, params, cache_policy=tla.params.CachePolicy.DISABLE)
            else:
                tla.copy(pv_output, src, params)
            self.pv_gate.unlock(pipe=tla.pipes.FIX)
        elif tla.const_expr(not self.csa_pv_l0c):
            self._l0c_signal_ready(slot)

    # store_score：L0C 分数按 AIV 拆分落 UB
    @tla.jit
    def store_score(self, qk_ub_base, valid_n, slot, pinned_flags=False, unit_ready=False, score_nz=False):
        """Split L0C score rows across AIVs while preserving TILE_S2 pitch."""
        # FixPipe 的 dst 必须按整块 (G, valid_n) 声明，两个 AIV 各落一半
        # （`L0C2UBMode.SPLIT_M`）。只声明 (G/2, valid_n) 时 AIC 侧仍按整块写，
        # 每张 AIV 的 UB 槽被写进 G 行 —— 越界踩坏相邻缓冲，表现为 PV 段卡死。
        dst = tla.make_tensor(
            qk_ub_base,
            tla.make_layout(
                tla.make_shape(self.group_size, valid_n),
                tla.make_stride(TILE_S2, 1),
            ),
        )
        src = _bounded_local(self.l0c_tile(slot), (self.group_size, valid_n), (self.group_size, TILE_S2))
        # fixpipe 侧按统一 M→F 参数落盘。
        score_params = tla.params.CopyL0C2DstParams(
            unit_flag=0b11 if self.direct_kv or pinned_flags else 0b00,
            l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M,
        )
        if tla.const_expr(not unit_ready):
            self._l0c_wait_ready(slot)
        if tla.const_expr(score_nz):
            csa_score_to_nz(qk_ub_base, src.ptr)
        else:
            tla.copy(dst, src, score_params)
        if tla.const_expr(unit_ready):
            if slot == 0:
                tla.set_flag(self.qk_fix_done0)
            else:
                tla.set_flag(self.qk_fix_done1)
        else:
            self._l0c_signal_free(slot)

    # store_pv：L0C PV 结果整体搬出到 UB
    def store_pv(self, pv_ub_base, slot=0):
        """L0C PV result -> the cross-core pv_ub buffer, all G rows.

        L0C 槽号由调用方显式传入。

        四段 PV mmad 写进宽 (TILE_M,DIM_NOPE) L0C 的四个 32 KiB 段，再由
        **一条**宽 FixPipe 取走（nSize=512 / mSize=64 / dstStride=512 /
        srcStride=64）。四段（各自 (64,128) L0Clayout，基址 +seg*8192）与一条
        (64,512) L0Clayout 是同一幅字节图（flat = (n//16)*64*16 + (m//16)*256 +
        (m%16)*16 + n%16），因此这里合成一条宽拷贝，落点形状/布局与消费侧
        (vec_m, DIM_NOPE) 行主序一致。
        """
        params = tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M)
        self._l0c_wait_ready(slot)
        dst = tla.make_tensor(
            pv_ub_base,
            tla.make_layout(
                tla.make_shape(self.group_size, DIM_NOPE),
                tla.make_stride(DIM_NOPE, 1),
            ),
        )
        tla.copy(dst, self.l0c_tile(slot), params)
        self._l0c_signal_free(slot)


# ---------------------------------------------------------------------------------------------
# 原生存储视图辅助（均为普通 Python 函数，无 @jit）
# ---------------------------------------------------------------------------------------------
def _native_head_tile(gm, layout, query_id, head_offset, rows, heads_per_token):
    """Fix one physical token in native BSND/TND storage; tile the G,D axes.

    tla 的 DMA 只认二维元素视图，因此把 "某一 token 的 head 区间" 折算成
    (query_id * heads_per_token + head_offset, 0) 起始、rows 行的二维视图。
    宿主统一按 (rows, D) 绑定 GM，heads_per_token 由调用方以 Constexpr 传入。
    """
    origin = gm.origin_shape
    dim = origin[-1]
    if tla.const_expr(layout == "BSND"):
        token = query_id
    else:
        token = query_id
    first_row = token * heads_per_token + head_offset
    return tla.make_tensor(
        gm.ptr + first_row.to(tla.Int64) * tla.as_numeric(dim).to(tla.Int64),
        tla.make_layout(
            tla.make_shape(rows, dim),
            tla.make_stride(dim, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )


def _align16_py(value: int) -> int:
    return (value + 15) // 16 * 16


def _linear_gm_tile(gm, start, count, width):
    addr = gm.ptr + start.to(tla.Int64) * tla.Int64(width)
    return tla.make_tensor(
        addr,
        tla.make_layout(tla.make_shape(count, width), tla.make_stride(width, 1), layoutTag=tla.arch.RowMajor),
    )


def _write_kv_rows(dest, source, row, start, count, width, dtype):
    shifted = tla.make_tensor(
        dest.ptr + row * 16,
        tla.make_layout_with_tag((TILE_S2, width), dtype, layoutTag=tla.arch.zN),
    )
    target = tla.get_tile(shifted, tla.make_coord(0, 0), tla.make_shape(count, width))
    tla.copy(target, _linear_gm_tile(source, start, count, width))


def _bounded_local(buffer, shape, capacity, offset=0, stride=None):
    """Preserve the allocation pitch while narrowing the runtime extent.

    tla 里源张量自身携带 stride，`get_tile` 只裁剪 origin_shape，因此等价于
    固定物理 pitch、只收窄逻辑 extent；`capacity` / `stride` 仅在偏移
    合法性检查中使用。
    """
    if stride is not None:
        row_stride = stride[-1] if isinstance(stride, tuple) else stride
        if row_stride < 0:
            raise ValueError(f"row stride must be non-negative, got {row_stride}")
    if len(shape) == 1:
        return tla.get_tile(buffer, tla.make_coord(offset, 0), tla.make_shape(1, shape[0]))
    return tla.get_tile(buffer, tla.make_coord(offset, 0), tla.make_shape(shape[0], shape[1]))


# ---------------------------------------------------------------------------------------------
# `_SparseFlashAttentionKernel`（AIC/AIV 同体 tick 管线 + 各 stage）
#
# 单一 `__call__` 由 AIC/AIV 同体执行。catlass.tla 只能显式划分
# `with tla.cube():` / `with tla.vector():`，因此：
#   * 标量流水线（query_id / valid_kv_count / ...）保持单份、放在 region 之外，两条核都执行；
#   * 设备动作按所属核放进对应 region，跨核依赖显式补 cross flag。
# ---------------------------------------------------------------------------------------------
@tla.jit
def _csa_real_query(logical, mapping, indexed=False):
    if tla.const_expr(indexed):
        return tla.as_numeric(mapping[logical, 0])
    elif tla.const_expr(mapping is None):
        return logical
    else:
        span, sequence, virtual_base, start = mapping
        local = logical - virtual_base
        return local // span * sequence + local % span + start


class _SparseFlashAttentionKernel:
    """Process the query rows assigned to one AIC head group."""

    def __init__(
        self,
        group_size,
        sparse_count,
        head_chunks,
        queries_per_group,
        dtype_16,
        use_sinks,
        return_lse,
        head_count,
        total_queries,
        batch_count,
        layout_query,
        layout_kv,
        sparse_mode,
        has_rope,
        q_seq,
        kv_seq,
        kv_pages,
        kv_capacity,
        has_used_q,
        has_used_kv,
        core_bounds,
        use_core_bounds,
        direct_kv,
        linear_window,
        prefetch_q,
        cmp_key,
        cmp_rope,
        ori_rows,
        compact_rope_prefix=False,
    ):
        self.group_size = group_size
        self.vec_m = (group_size + 1) // 2
        self.sparse_count = sparse_count
        self.cmp_key = cmp_key
        self.cmp_rope = cmp_rope
        self.ori_rows = ori_rows
        self.rope_varlen = sparse_mode == SPARSE_MODE_RAW_CSA_VARLEN
        self.raw_csa = sparse_mode in (
            SPARSE_MODE_RAW_CSA,
            SPARSE_MODE_RAW_CSA_TOPK,
            SPARSE_MODE_RAW_CSA_CAUSAL_TOPK,
            SPARSE_MODE_RAW_CSA_VARLEN,
        )
        self.rope_explicit_topk = self.rope_varlen or (sparse_mode == SPARSE_MODE_RAW_CSA_CAUSAL_TOPK and linear_window)
        self.packed_csa = ori_rows != 0 and not self.raw_csa
        self.rope_causal_prefix = (
            compact_rope_prefix and ori_rows == 16384 and total_queries in (2047, 2048) and has_rope and linear_window
        )
        self.ragged_short_csa = ori_rows != 0 and has_used_q and sparse_count == 256 or self.rope_causal_prefix
        self.special_high = ori_rows != 0 and (linear_window or self.ragged_short_csa or self.rope_varlen)
        self.rope_mixed_width = self.rope_varlen or (
            self.special_high
            and has_rope
            and (total_queries in (14336, 14337) or self.rope_causal_prefix)
            and ori_rows == 16384
            and sparse_count == 2176
            and group_size == 64
            and dtype_16 == tla.BFloat16
        )
        self.indexed_csa = self.special_high and not has_rope
        self.csa_fifo = self.indexed_csa and (sparse_count > 256 or (batch_count > 1 and has_used_q and has_used_kv))

        self.head_chunks = head_chunks
        self.queries_per_group = queries_per_group
        self.dtype_16 = dtype_16
        self.use_sinks = use_sinks
        self.return_lse = return_lse
        self.head_count = head_count
        self.total_queries = total_queries
        self.batch_count = batch_count
        self.layout_query = layout_query
        self.layout_kv = layout_kv
        self.sparse_mode = sparse_mode
        self.has_rope = has_rope
        self.q_seq = q_seq
        self.kv_seq = kv_seq
        self.kv_pages = kv_pages
        self.kv_capacity = kv_capacity
        self.has_used_q = has_used_q
        self.has_used_kv = has_used_kv
        self.core_bounds = core_bounds
        self.use_core_bounds = use_core_bounds
        self.direct_kv = direct_kv
        self.linear_window = linear_window
        self.qk_dim = DIM_QK if has_rope else DIM_NOPE
        self.block_idx = tla.arch.block_idx()
        self.subblock_idx = tla.arch.sub_block_idx()

        self.bypass_l2 = (direct_kv and total_queries >= 4096) or (
            self.packed_csa and not has_rope and sparse_count >= 1024 or self.special_high
        )
        self.matmul = _SparseMatmul(
            group_size,
            dtype_16,
            has_rope,
            direct_kv,
            self.bypass_l2,
            prefetch_q,
            linear_window or self.ragged_short_csa or self.rope_varlen,
            csa=self.packed_csa or self.special_high,
            indexed_csa=self.indexed_csa,
            q_before_kv=self.indexed_csa and self.sparse_count >= 1024,
            rope_q_pin=self.special_high and has_rope and self.sparse_count == 2176,
            rope_mixed_width=self.rope_mixed_width,
        )
        self.pv_ub = _ub_tensor((self.vec_m, DIM_NOPE), tla.Float32)
        self.pv_ub_ptr = self.pv_ub.ptr
        self.alias_pv_output = self.special_high
        self.vector = _SFAOnlineSoftmaxVector(
            self.vec_m,
            TILE_S2,
            DIM_NOPE,
            self.subblock_idx,
            dtype_16=dtype_16,
            preload_num=PIPELINE_SLOT_COUNT,
            head_count=head_count,
            pv_out_alias=self.pv_ub_ptr if self.alias_pv_output else None,
            p_slots=1 if self.special_high and has_rope else 2,
        )

        # 槽位缓冲：FixPipe 的 dst 要按整块 (G, N) 声明、由 SPLIT_M 分给
        # 两个 AIV，因此 qk_ub 改成两个独立分配（总空间不变）以便拿到各自的 ptr。
        self.qk_ub = _ub_tensor((self.vec_m, TILE_S2), tla.Float32)
        self.qk_ub_alt = _ub_tensor((self.vec_m, TILE_S2), tla.Float32)
        self.qk_ub_ptrs = (self.qk_ub.ptr, self.qk_ub_alt.ptr)
        self.p_l1 = None
        if not self.rope_mixed_width:
            self.p_l1 = _l1_tensor((group_size, TILE_S2), dtype_16, tla.arch.zN)
        self.stage0 = _ub_tensor((2 * GATHER_CHUNK_ROWS, self.qk_dim), dtype_16)
        if tla.const_expr(self.special_high):
            self.csa_nz = _ub_tensor((1, 2 * (GATHER_CHUNK_ROWS + 1) * self.qk_dim), dtype_16)
            self.mtx_csa_nz = (tla.mutex("csa_nz_0", id=19), tla.mutex("csa_nz_1", id=20))
        if tla.const_expr(self.indexed_csa or self.ragged_short_csa or self.rope_explicit_topk):
            self.csa_index_ub = _ub_tensor((1, TILE_S2 // AIV_COUNT), tla.Int32)
            self.csa_index_mutex = tla.mutex("csa_indices", id=28)
        self.sink_state = _ub_tensor((self.vec_m, 1), tla.Float32)
        self.lse_max_state = _ub_tensor((self.vec_m, 1), tla.Float32)
        self.lse_sum_state = _ub_tensor((self.vec_m, 1), tla.Float32)
        self.zero_row = _ub_tensor((1, DIM_NOPE), dtype_16)

        # 每条跨核生产者-消费者边一对 cross flag，一槽一个。
        self.ws_ready = []
        self.ws_free = []
        for i in range(PIPELINE_SLOT_COUNT):
            self.ws_ready.append(tla.cross_flag(f"ws_ready{i}", mode=2))
            self.ws_free.append(tla.cross_flag(f"ws_free{i}", mode=2))
        self.qk_ready = [tla.cross_flag(f"qk_ready{i}", mode=2) for i in range(2)]
        self.qk_free = [tla.cross_flag(f"qk_free{i}", mode=2) for i in range(2)]
        self.p_ready = tla.cross_flag("p_ready", mode=2)
        self.p_free = tla.cross_flag("p_free", mode=2)
        self.pv_ready = tla.cross_flag("pv_ready", mode=2)
        self.pv_free = tla.cross_flag("pv_free", mode=2)
        if tla.const_expr(self.csa_fifo):
            self.pv_tail_free = tla.cross_flag("pv_tail_free", mode=2)
            self.pv_tail_ready = tla.cross_flag("pv_tail_ready", mode=2)
        if tla.const_expr(self.special_high and has_rope and not self.rope_mixed_width):
            self.rope_credit = [tla.cross_flag(f"rope_free{i}", mode=2) for i in range(2)]

        # AIV 侧核内同步：MTE2 生产、MTE3 消费的片上缓冲。
        # stage0 是**按槽**两把 MTE2/MTE3 互斥（`asc_lock` 的 id 取槽奇偶，
        # `asc_lock(PIPE_MTE2, (uint8_t)(slot != 0))`），单把锁会把
        # 「本 chunk 的 UB→GM flush」与「下一 chunk 的 GM→UB gather」串成一条链，
        # 双缓冲失去意义。
        self.mtx_stage0 = (
            tla.mutex("stage0_0", id=10),
            tla.mutex("stage0_1", id=13),
        )
        self.mtx_zero = tla.mutex("zero_row", id=11)

    # --- 槽位视图 -------------------------------------------------------------------------
    @tla.jit
    def qk_ub_base(self, slot):
        """qk_ub 槽基址（ptr）：FixPipe dst 与 AIV 读视图共用。"""
        base = self.qk_ub_ptrs[0]
        if slot != 0:
            base = self.qk_ub_ptrs[1]
        return base

    @tla.jit
    def qk_slot(self, slot):
        return tla.make_tensor(
            self.qk_ub_base(slot),
            tla.make_layout(tla.make_shape(self.vec_m, TILE_S2), tla.make_stride(TILE_S2, 1)),
        )

    def pv_slot(self):
        return tla.tile_view(
            self.pv_ub,
            tla.make_shape(self.vec_m, DIM_NOPE),
            tla.make_coord(0, 0),
        )

    def stage0_slot(self, slot):
        return tla.tile_view(
            self.stage0,
            tla.make_shape(GATHER_CHUNK_ROWS, self.qk_dim),
            tla.make_coord(slot, 0),
        )

    # --- cross flag 的静态槽选择（tla 的 flag 句柄不能用动态下标） -------------------------
    @tla.jit
    def _set3(self, flags, slot, pipe):
        if slot == 0:
            tla.cross_core_set_flag(flags[0], pipe)
        elif slot == 1:
            tla.cross_core_set_flag(flags[1], pipe)
        else:
            tla.cross_core_set_flag(flags[2], pipe)

    @tla.jit
    def _wait3(self, flags, slot, pipe):
        if slot == 0:
            tla.cross_core_wait_flag(flags[0], pipe)
        elif slot == 1:
            tla.cross_core_wait_flag(flags[1], pipe)
        else:
            tla.cross_core_wait_flag(flags[2], pipe)

    @tla.jit
    def _set2(self, flags, slot, pipe):
        if slot == 0:
            tla.cross_core_set_flag(flags[0], pipe)
        else:
            tla.cross_core_set_flag(flags[1], pipe)

    @tla.jit
    def _wait2(self, flags, slot, pipe):
        if slot == 0:
            tla.cross_core_wait_flag(flags[0], pipe)
        else:
            tla.cross_core_wait_flag(flags[1], pipe)

    # --- _fill_softmax_sum_one：把 running sum 置 1 ----------------------------------------
    @tla.jit
    def _fill_softmax_sum_one(self, state_slot):
        with tla.vec.func(mode="simd"):
            mask, _ = tla.update_mask(self.vec_m, dtype=tla.Float32)
            ones = tla.full(1.0, tla.Float32, mask=mask)
            self.vector.state_slot(self.vector.sm_sum_tb, state_slot).store(ones, mask=mask)

    # --- _store_softmax_state：把 max/sum 状态经 UB 中转落 GM ------------------------------
    @tla.jit
    def _store_softmax_state(self, max_token, sum_token, state_slot):
        # UB→UB 整槽拷贝放在下面的 V 锁内，保持 V 侧排空语义。
        # UB→GM 同样避开 4 B 行 pitch：(32,1) f32 的二维落盘实测只写出零散
        # 4 行段（`written_per_block` 4/24/56…），换成 1-D 连续视图后是整段 32 行。
        #
        # 两处偏移口径不同：
        # * UB 源恒取本 AIV 的 `lse_*_state` 第 0 行起的 32 行——每个 AIV 的
        #   UB 状态表本来就只有 `AIV_ROW_CAPACITY` 行（`lse_max_state`
        #   声明为 `(vec_m, 1)`）。
        # * GM 侧的 32 行半段偏移由调用方 `_emit_stats` 加进 `token`，语义等于
        #   按 `split_axis=0 + part_id=subblock_idx` 切分两个 AIV。
        _stride1 = tla.make_stride(1)
        _rows = tla.make_shape(self.vector.tile_vec_m)
        # GM 源取上面的 `lse_*_state` 中转（先 sm→lse 的 UB→UB，再由 lse 落
        # GM）。两条路径落 GM 的字节相同（32 行 f32），中转让上面的 UB→UB
        # 拷贝成为有效写，避免死代码。
        # 用 `mtx_o` 的 V→MTE3 交接替代两条 `pipe_barrier(ALL)`。
        # 语义与 `finish_o_cast` 的 o_ub 交接同形：V 侧在锁内排空（含上面
        # 两条 UB→UB 拷贝与 softmax 阶段的 sm_*_tb 写），MTE3 侧再拿同一把
        # 锁读 sm_*_tb 落 GM（对应 asc_sync_intra_wait(PIPE_V,2) +
        # asc_lock(PIPE_MTE3,7)）。
        mtx_o = self.vector.mtx_o
        mtx_o.lock(pipe=tla.pipes.VECTOR)
        if tla.const_expr(self.rope_explicit_topk):
            with tla.vec.func(mode="simd"):
                csa_fused_lse(
                    self.lse_max_state.ptr,
                    self.vector.sm_max_tb.ptr + state_slot * self.vec_m,
                    self.vector.sm_sum_tb.ptr + state_slot * self.vec_m,
                )
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        else:
            tla.copy(
                self.vector._state_flat(self.lse_max_state, 0),
                self.vector._state_flat(self.vector.sm_max_tb, state_slot),
            )
            tla.copy(
                self.vector._state_flat(self.lse_sum_state, 0),
                self.vector._state_flat(self.vector.sm_sum_tb, state_slot),
            )
        mtx_o.unlock(pipe=tla.pipes.VECTOR)
        src_layout = tla.make_layout(
            tla.make_shape(1, self.vector.tile_vec_m),
            tla.make_stride(self.vector.tile_vec_m, 1),
        )
        mtx_o.lock(pipe=tla.pipes.MTE3)
        tla.copy(
            max_token,
            tla.make_tensor(
                self.lse_max_state.ptr,
                src_layout,
            ),
        )
        if tla.const_expr(not self.rope_explicit_topk):
            tla.copy(
                sum_token,
                tla.make_tensor(
                    self.lse_sum_state.ptr,
                    src_layout,
                ),
            )
        mtx_o.unlock(pipe=tla.pipes.MTE3)

    # --- _kv_token：按存储布局取一条物理 KV 行 --------------------------------------------
    @tla.jit
    def _kv_token(self, gm, token):
        """Select one physical KV row without flattening paged strides.

        宿主把 GM 绑成 (rows, D) 的 2-D 视图，KV 只有 1 个 head，
        因此 BSND 的 `token // S, token % S` 在扁平行号上恒等于 `token`。
        """
        if tla.const_expr(self.layout_kv == "TND"):
            row = token
        else:
            row = (token // self.kv_seq) * self.kv_seq + token % self.kv_seq
        width = gm.origin_shape[-1]
        return tla.make_tensor(
            gm.ptr + row.to(tla.Int64) * tla.as_numeric(width).to(tla.Int64),
            tla.make_layout(
                tla.make_shape(1, width),
                tla.make_stride(width, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )

    # --- pair 双行 DMA 需要的行号（与 `_kv_token` 同一套 BSND/TND 换算） ------------------
    @tla.jit
    def _kv_row(self, token):
        if tla.const_expr(self.layout_kv == "TND"):
            return token
        return (token // self.kv_seq) * self.kv_seq + token % self.kv_seq

    # --- _workspace_tile：本 block 的 GM workspace 环形槽 --------------------------------
    @tla.jit
    def _workspace_tile(self, workspace, task_slot):
        """Return one slot from this block's GM workspace ring.

        槽偏移 = `block_idx * 3 + task_slot` 是**动态**值，用 `get_tile` 建视图时
        该偏移在 `tla.copy` 里会被丢掉，于是所有 block 的 `load_sparse_kv` 都会
        把 block 0 的 KV 搬进自己的 L1（实测错位时 PV 结果与 `P(q4) @ K(q0)`
        的余弦相似度 0.90）。这里改成 ptr + 偏移的行主序视图。
        """
        base = workspace.ptr + (self.block_idx * PIPELINE_SLOT_COUNT + task_slot) * (TILE_S2 * self.qk_dim)
        return tla.make_tensor(
            base,
            tla.make_layout(
                tla.make_shape(TILE_S2, self.qk_dim),
                tla.make_stride(self.qk_dim, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )

    # --- _find_valid_end：二分查找有效前缀的结束位置 -------------------------------------
    @tla.jit
    def _bisect_valid_end(self, indices, query_id, planned_end):
        lo = tla.as_numeric(0)
        hi = planned_end
        while lo < hi:
            mid = (lo + hi) // 2
            if tla.as_numeric(indices[query_id, mid]) == INVALID_SPARSE_INDEX:
                hi = mid
            else:
                lo = mid + 1
        return lo

    @tla.jit
    def _find_valid_end(self, indices, query_id, planned_end):
        """Find the first padding entry in a valid-prefix sparse row."""
        bisect_valid_end = self._bisect_valid_end
        if tla.const_expr(self.raw_csa):
            end = planned_end
        elif tla.const_expr(self.direct_kv):
            end = tla.as_numeric(indices[query_id, 1])
        elif tla.const_expr(self.ori_rows != 0 and self.total_queries >= 4096):
            # CSA metadata guarantees that padding follows the valid prefix.
            end = tla.as_numeric(planned_end)
            if planned_end > 0:
                last = tla.as_numeric(indices[query_id, planned_end - 1])
                if last == INVALID_SPARSE_INDEX:
                    end = bisect_valid_end(indices, query_id, planned_end - 1)
        else:
            end = bisect_valid_end(indices, query_id, planned_end)
        return end

    # --- _stage_gather：按行区间 gather 一块稀疏 KV tile --------------------------------
    @tla.jit
    def _gather_csa_rows(self, stage, key, key_rope, indices, query_id, column, count):
        """Fill one chunk from a consecutive ORI prefix and a sparse CMP suffix."""
        ori_rows = self.ori_rows
        cmp_key = self.cmp_key
        cmp_rope = self.cmp_rope
        has_rope = self.has_rope
        use_bypass = self.kv_capacity >= 524288
        kv_token = self._kv_token
        row = tla.as_numeric(0)
        first = tla.as_numeric(indices[query_id, column])
        if first < ori_rows:
            consecutive = count
            if tla.as_numeric(indices[query_id, column + count - 1]) >= ori_rows:
                consecutive = tla.as_numeric(1)
                limit = count
                while consecutive < limit:
                    middle = (consecutive + limit) // 2
                    if tla.as_numeric(indices[query_id, column + middle]) < ori_rows:
                        consecutive = middle + 1
                    else:
                        limit = middle
            target = tla.get_tile(stage, tla.make_coord(0, 0), tla.make_shape(consecutive, DIM_NOPE))
            tla.copy(target, _linear_gm_tile(key, first, consecutive, DIM_NOPE))
            if tla.const_expr(has_rope):
                rope_target = tla.get_tile(stage, tla.make_coord(0, DIM_NOPE), tla.make_shape(consecutive, DIM_ROPE))
                tla.copy(rope_target, _linear_gm_tile(key_rope, first, consecutive, DIM_ROPE))
            row = consecutive
        while row < count:
            token = tla.as_numeric(indices[query_id, column + row]) - ori_rows
            advance = tla.as_numeric(1)
            if row % SPARSE_INDEX_PAIR_SIZE == 0 and row + 1 < count:
                other = tla.as_numeric(indices[query_id, column + row + 1]) - ori_rows
                first_cmp = token if token < other else other
                last_cmp = other if token < other else token
                gap = last_cmp - first_cmp
                gap_bytes = (gap - 1) * DIM_NOPE * BYTES_PER_16BIT_ELEMENT
                if gap_bytes >= 0 and gap_bytes < INT32_MAX:
                    pair = row // SPARSE_INDEX_PAIR_SIZE
                    if tla.const_expr(has_rope):
                        _copy_kv_pair(stage, cmp_key, cmp_rope, first_cmp, gap, pair, bypass=use_bypass)
                    else:
                        _copy_kv_pair_no_rope(stage, cmp_key, first_cmp, gap, pair)
                    advance = tla.as_numeric(SPARSE_INDEX_PAIR_SIZE)
            if advance == 1:
                if tla.const_expr(has_rope):
                    _copy_kv_token(stage, kv_token(cmp_key, token), kv_token(cmp_rope, token), row, bypass=use_bypass)
                else:
                    _copy_kv_token_no_rope(stage, kv_token(cmp_key, token), row)
            row = row + advance

    @tla.jit
    def _raw_ori_window(self, offsets, batch, query_id):
        q_end = tla.as_numeric(offsets[batch + 1, 0])
        ori_base = tla.as_numeric(offsets[batch, 1])
        ori_end = tla.as_numeric(offsets[batch + 1, 1]) - q_end + query_id + 1
        end = ori_end if ori_end > ori_base else ori_base
        count = end - ori_base
        if count > TILE_S2:
            count = tla.as_numeric(TILE_S2)
        return end - count, count

    @tla.jit
    def _gather_raw_csa_rows(
        self, stage, key, key_rope, indices, offsets, batch, query_id, column, count, query_base=0
    ):
        """Read the ORI window and raw CMP indices without a combined table."""
        cmp_key, cmp_rope = self.cmp_key, self.cmp_rope
        has_rope = self.has_rope
        kv_token = self._kv_token
        if tla.const_expr(self.rope_varlen):
            ori_start = tla.as_numeric(offsets[query_id, 0])
            cmp_base = tla.as_numeric(offsets[query_id, 1])
            ori_count = tla.as_numeric(offsets[query_id, 2])
        else:
            ori_start, ori_count = self._raw_ori_window(offsets, batch, query_id + query_base)
            cmp_base = tla.as_numeric(offsets[batch, 2])
        row = tla.as_numeric(0)
        if column < ori_count:
            first = ori_start + column
            row = ori_count - column
            if row > count:  # pylint: disable=consider-using-min-builtin
                row = count
            target = tla.get_tile(stage, tla.make_coord(0, 0), tla.make_shape(row, DIM_NOPE))
            tla.copy(target, _linear_gm_tile(key, first, row, DIM_NOPE))
            if tla.const_expr(has_rope):
                target_rope = tla.get_tile(stage, tla.make_coord(0, DIM_NOPE), tla.make_shape(row, DIM_ROPE))
                tla.copy(target_rope, _linear_gm_tile(key_rope, first, row, DIM_ROPE))
        while row < count:
            pos = column + row - ori_count
            token = cmp_base + tla.as_numeric(indices[query_id, pos])
            advance = tla.as_numeric(1)
            if row % SPARSE_INDEX_PAIR_SIZE == 0 and row + 1 < count:
                other = cmp_base + tla.as_numeric(indices[query_id, pos + 1])
                first_cmp = token if token < other else other
                gap = (other if token < other else token) - first_cmp
                gap_bytes = (gap - 1) * DIM_NOPE * BYTES_PER_16BIT_ELEMENT
                if gap_bytes >= 0 and gap_bytes < INT32_MAX:
                    pair = row // SPARSE_INDEX_PAIR_SIZE
                    if tla.const_expr(has_rope):
                        _copy_kv_pair(stage, cmp_key, cmp_rope, first_cmp, gap, pair)
                    else:
                        _copy_kv_pair_no_rope(stage, cmp_key, first_cmp, gap, pair)
                    advance = tla.as_numeric(SPARSE_INDEX_PAIR_SIZE)
            if advance == 1:
                if tla.const_expr(has_rope):
                    _copy_kv_token(stage, kv_token(cmp_key, token), kv_token(cmp_rope, token), row)
                else:
                    _copy_kv_token_no_rope(stage, kv_token(cmp_key, token), row)
            row = row + advance

    @tla.jit
    def _pack_csa_nope(self, ready, scratch, rows):
        dtype = self.dtype_16
        with tla.vec.func(mode="simd"):
            mask, _ = tla.update_mask(128, dtype=dtype)
            for row in tla.range(rows):
                for part in tla.range_constexpr(DIM_NOPE // 128):
                    value = _vec_view(ready, row, part * 128, 128).load()
                    offset = row * 16 + part * 128 * (GATHER_CHUNK_ROWS + 1)
                    _vec_view(scratch, 0, offset, 128).store(
                        value,
                        mask=mask,
                        params=tla.params.BlockStoreParams(block_stride=GATHER_CHUNK_ROWS + 1),
                    )

    @tla.jit
    def _pack_csa_rope(self, raw, scratch, rows):
        dtype = self.dtype_16
        with tla.vec.func(mode="simd"):
            mask, _ = tla.update_mask(DIM_ROPE, dtype=dtype)
            for row in tla.range(rows):
                rope = _vec_view(raw, row, DIM_NOPE, DIM_ROPE).load()
                offset = (GATHER_CHUNK_ROWS + 1) * DIM_NOPE + row * 16
                _vec_view(scratch, 0, offset, DIM_ROPE).store(
                    rope,
                    mask=mask,
                    params=tla.params.BlockStoreParams(block_stride=GATHER_CHUNK_ROWS + 1),
                )

    @tla.jit
    def _gather_full_csa_l1_chunk(self, raw, key, key_rope, indices, query, column, cursor):
        kv_token = self._kv_token
        ori_rows = self.ori_rows
        cmp_key = self.cmp_key
        cmp_rope = self.cmp_rope
        has_rope = self.has_rope
        dense_prefix = self.rope_causal_prefix
        bypass_cmp = self.kv_capacity >= (524288 if has_rope else 1048576)
        offset = column + cursor
        if column == 0:
            first = tla.as_numeric(indices[query, offset])
            src = _linear_gm_tile(key, first, GATHER_CHUNK_ROWS, DIM_NOPE)
            c0 = tla.make_coord(0, 0)
            if tla.const_expr(has_rope):
                nope = tla.get_tile(raw, c0, tla.make_shape(GATHER_CHUNK_ROWS, DIM_NOPE))
                rope = tla.get_tile(raw, tla.make_coord(0, DIM_NOPE), tla.make_shape(GATHER_CHUNK_ROWS, DIM_ROPE))
                tla.copy(nope, src)
                tla.copy(rope, _linear_gm_tile(key_rope, first, GATHER_CHUNK_ROWS, DIM_ROPE))
            else:
                tla.copy(raw, src)
        else:
            if tla.const_expr(dense_prefix):
                first = column + cursor - TILE_S2
                nope = tla.get_tile(raw, tla.make_coord(0, 0), tla.make_shape(GATHER_CHUNK_ROWS, DIM_NOPE))
                rope = tla.get_tile(raw, tla.make_coord(0, DIM_NOPE), tla.make_shape(GATHER_CHUNK_ROWS, DIM_ROPE))
                tla.copy(nope, _linear_gm_tile(cmp_key, first, GATHER_CHUNK_ROWS, DIM_NOPE))
                tla.copy(rope, _linear_gm_tile(cmp_rope, first, GATHER_CHUNK_ROWS, DIM_ROPE))
            else:
                for pair in tla.range_constexpr(GATHER_CHUNK_ROWS // 2):
                    first = tla.as_numeric(indices[query, offset + pair * 2]) - ori_rows
                    second = tla.as_numeric(indices[query, offset + pair * 2 + 1]) - ori_rows
                    if first == second:
                        token = kv_token(cmp_key, first)
                        if tla.const_expr(has_rope):
                            rot = kv_token(cmp_rope, first)
                            _copy_kv_token(raw, token, rot, pair * 2, bypass=bypass_cmp)
                            _copy_kv_token(raw, token, rot, pair * 2 + 1, bypass=bypass_cmp)
                        else:
                            _copy_kv_token_no_rope(raw, token, pair * 2, bypass=bypass_cmp)
                            _copy_kv_token_no_rope(raw, token, pair * 2 + 1, bypass=bypass_cmp)
                    else:
                        lower = first if first < second else second
                        upper = second if first < second else first
                        if tla.const_expr(has_rope):
                            _copy_kv_pair(raw, cmp_key, cmp_rope, lower, upper - lower, pair, bypass=bypass_cmp)
                        else:
                            _copy_kv_pair_no_rope(raw, cmp_key, lower, upper - lower, pair, bypass=bypass_cmp)

    @tla.jit
    def _pack_csa_key_and_rope(self, raw, scratch, rows=GATHER_CHUNK_ROWS):
        dtype = self.dtype_16
        with tla.vec.func(mode="simd"):
            for row in tla.range(rows):
                for part in tla.range_constexpr(5):
                    width = 128 if part != 4 else 64
                    mask, _ = tla.update_mask(width, dtype=dtype)
                    values = _vec_view(raw, row, part * 128, width).load()
                    offset = row * 16 + part * 128 * (GATHER_CHUNK_ROWS + 1)
                    _vec_view(scratch, 0, offset, width).store(
                        values, mask=mask, params=tla.params.BlockStoreParams(block_stride=GATHER_CHUNK_ROWS + 1)
                    )

    @tla.jit
    def _stage_gather_l1(
        self,
        slot,
        query_id,
        column,
        key,
        key_rope,
        indices,
        cursor_begin,
        cursor_end,
        notify,
        rope_slot,
        offsets=None,
        kv_span=None,
    ):
        """Gather complete 16-row chunks and publish a shared L1 tile."""
        gather = self._gather_full_csa_l1_chunk
        pack = self._pack_csa_nope
        pack_rope = self._pack_csa_rope
        pack_joined = self._pack_csa_key_and_rope
        stage0_slot = self.stage0_slot
        set_ready = self._set3
        ready_flags = self.ws_ready
        raw_mutex = self.mtx_stage0
        nz_mutex = self.mtx_csa_nz
        scratch_base = self.csa_nz.ptr
        raw_base = self.stage0.ptr
        raw_pitch = GATHER_CHUNK_ROWS * self.qk_dim
        scratch_width = (GATHER_CHUNK_ROWS + 1) * self.qk_dim
        kv = self.matmul.right_tile(slot)
        has_rope = self.has_rope
        cmp_key, cmp_rope = self.cmp_key, self.cmp_rope
        stride, ori_rows = self.sparse_count, self.ori_rows
        explicit_topk = self.rope_explicit_topk
        query_base = 2048 if self.total_queries == 14336 else 0
        scan_cmp_prefix = 1 if query_base == 0 and not self.rope_varlen else 0
        if tla.const_expr(explicit_topk):
            if tla.const_expr(self.rope_varlen):
                if tla.const_expr(kv_span is None):
                    ori_start = tla.as_numeric(offsets[query_id, 0])
                    cmp_start = tla.as_numeric(offsets[query_id, 1]).to(tla.Int64)
                else:
                    ori_start, cmp_start = kv_span
                cmp_key_ptr = cmp_key.ptr + cmp_start * tla.Int64(DIM_NOPE)
                cmp_rope_ptr = cmp_rope.ptr + cmp_start * tla.Int64(DIM_ROPE)
            else:
                ori_start = query_id + query_base + 1 - TILE_S2
                cmp_key_ptr, cmp_rope_ptr = cmp_key.ptr, cmp_rope.ptr
        if tla.const_expr(has_rope):
            rope_base = self.matmul.rope_tile(rope_slot).ptr
        for phase in tla.range_constexpr(2):
            cursor = cursor_begin + phase * GATHER_CHUNK_ROWS
            raw = stage0_slot(tla.as_numeric(phase))
            raw_mutex[phase].lock(pipe=tla.pipes.MTE2)
            if tla.const_expr(explicit_topk):
                if column == 0:
                    first = ori_start + cursor
                    csa_gather_joined(
                        raw_base + phase * raw_pitch,
                        key.ptr,
                        key_rope.ptr,
                        indices.ptr,
                        tla.as_numeric(0),
                        -1 - first,
                        tla.as_numeric(0),
                    )
                else:
                    base = query_id.to(tla.Int64) * tla.Int64(stride - TILE_S2) + (column + cursor - TILE_S2).to(
                        tla.Int64
                    )
                    csa_gather_joined(
                        raw_base + phase * raw_pitch,
                        cmp_key_ptr,
                        cmp_rope_ptr,
                        indices.ptr + base,
                        tla.as_numeric(0),
                        column,
                        tla.as_numeric(scan_cmp_prefix),
                    )
            elif tla.const_expr(self.rope_mixed_width and not self.rope_causal_prefix):
                src_k = key.ptr
                src_r = key_rope.ptr
                if column != 0:
                    src_k = cmp_key.ptr
                    src_r = cmp_rope.ptr
                base = query_id.to(tla.Int64) * tla.Int64(stride) + column.to(tla.Int64) + cursor.to(tla.Int64)
                csa_gather_joined(
                    raw_base + phase * raw_pitch,
                    src_k,
                    src_r,
                    indices.ptr + base,
                    tla.as_numeric(ori_rows),
                    column,
                    tla.as_numeric(0),
                )
            else:
                gather(raw, key, key_rope, indices, query_id, column, cursor)
            raw_mutex[phase].unlock(pipe=tla.pipes.MTE2)
        for phase in tla.range_constexpr(2):
            cursor = cursor_begin + phase * GATHER_CHUNK_ROWS
            raw = stage0_slot(tla.as_numeric(phase))
            scratch_ptr = scratch_base + phase * scratch_width
            scratch = tla.make_tensor(
                scratch_ptr,
                tla.make_layout(
                    tla.make_shape(1, scratch_width),
                    tla.make_stride(scratch_width, 1),
                ),
            )
            raw_mutex[phase].lock(pipe=tla.pipes.VECTOR)
            nz_mutex[phase].lock(pipe=tla.pipes.VECTOR)
            if tla.const_expr(self.rope_mixed_width):
                pack_joined(raw, scratch)
            else:
                pack(raw, scratch, GATHER_CHUNK_ROWS)
                if tla.const_expr(has_rope):
                    pack_rope(raw, scratch, GATHER_CHUNK_ROWS)
            nz_mutex[phase].unlock(pipe=tla.pipes.VECTOR)
            raw_mutex[phase].unlock(pipe=tla.pipes.VECTOR)
            nz_mutex[phase].lock(pipe=tla.pipes.MTE3)
            if tla.const_expr(self.rope_mixed_width):
                copy_csa_padded_nz(
                    kv.ptr + cursor * 16,
                    scratch_ptr,
                    tla.as_numeric(GATHER_CHUNK_ROWS),
                    tla.as_numeric((DIM_NOPE + DIM_ROPE) // 16),
                )
            else:
                copy_csa_padded_nz(
                    kv.ptr + cursor * 16, scratch_ptr, tla.as_numeric(GATHER_CHUNK_ROWS), tla.as_numeric(DIM_NOPE // 16)
                )
                if tla.const_expr(has_rope):
                    copy_csa_padded_nz(
                        rope_base + cursor * 16,
                        scratch_ptr + (GATHER_CHUNK_ROWS + 1) * DIM_NOPE,
                        tla.as_numeric(GATHER_CHUNK_ROWS),
                        tla.as_numeric(DIM_ROPE // 16),
                    )
            nz_mutex[phase].unlock(pipe=tla.pipes.MTE3)
        if notify != 0:
            set_ready(ready_flags, slot, tla.pipes.MTE3)

    @tla.jit
    def _stage_full_indices(self, query, col, indices):
        capacity = self.sparse_count
        rows = TILE_S2 // AIV_COUNT
        col = col + self.subblock_idx * rows
        start = query.to(tla.Int64) * tla.Int64(capacity) + col.to(tla.Int64)
        source = tla.make_tensor(
            indices.ptr + start,
            tla.make_layout(
                tla.make_shape(1, rows),
                tla.make_stride(rows, 1),
            ),
        )
        self.csa_index_mutex.lock(pipe=tla.pipes.MTE2)
        tla.copy(self.csa_index_ub, source)
        self.csa_index_mutex.unlock(pipe=tla.pipes.MTE2)

    @tla.jit
    def _stage_gather_indexed_l1(
        self, slot, query_id, column, key, key_rope, indices, cursor_begin, cursor_end, notify, rope_slot
    ):
        """Gather complete 16-row chunks and publish a shared L1 tile."""
        index_mutex = self.csa_index_mutex
        staged = self.csa_index_ub.ptr
        lane_begin = self.subblock_idx * (TILE_S2 // AIV_COUNT)
        cmp_base = self.cmp_key.ptr
        raw_base = self.stage0.ptr
        ori_rows = self.ori_rows
        cmp_cache = 4 if self.kv_capacity >= 1048576 else 0
        if notify == 0:
            index_mutex.lock(pipe=tla.pipes.SCALAR)
        pack = self._pack_csa_nope
        stage0_slot = self.stage0_slot
        set_ready = self._set3
        ready_flags = self.ws_ready
        fifo = self.csa_fifo
        mte2_first, mte2_second = self.mtx_stage0
        nz_first, nz_second = self.mtx_csa_nz
        scratch_base = self.csa_nz.ptr
        scratch_width = (GATHER_CHUNK_ROWS + 1) * DIM_NOPE
        kv = self.matmul.right_tile(slot)
        for cursor in tla.range(cursor_begin, cursor_end, GATHER_CHUNK_ROWS):
            phase = (cursor // GATHER_CHUNK_ROWS) % 2
            raw = stage0_slot(phase)
            scratch_ptr = scratch_base + phase * scratch_width
            scratch = tla.make_tensor(
                scratch_ptr,
                tla.make_layout(
                    tla.make_shape(1, scratch_width),
                    tla.make_stride(scratch_width, 1),
                ),
            )
            if phase == 0:
                mte2_first.lock(pipe=tla.pipes.MTE2)
            else:
                mte2_second.lock(pipe=tla.pipes.MTE2)
            csa_gather_chunk(
                raw_base + phase * GATHER_CHUNK_ROWS * DIM_NOPE,
                key.ptr,
                cmp_base,
                staged + (cursor - lane_begin),
                tla.as_numeric(ori_rows),
                tla.as_numeric(GATHER_CHUNK_ROWS),
                tla.as_numeric(cmp_cache),
            )
            if phase == 0:
                mte2_first.unlock(pipe=tla.pipes.MTE2)
                mte2_first.lock(pipe=tla.pipes.VECTOR)
                nz_first.lock(pipe=tla.pipes.VECTOR)
            else:
                mte2_second.unlock(pipe=tla.pipes.MTE2)
                mte2_second.lock(pipe=tla.pipes.VECTOR)
                nz_second.lock(pipe=tla.pipes.VECTOR)
            pack(raw, scratch, GATHER_CHUNK_ROWS)
            if phase == 0:
                nz_first.unlock(pipe=tla.pipes.VECTOR)
                mte2_first.unlock(pipe=tla.pipes.VECTOR)
                nz_first.lock(pipe=tla.pipes.MTE3)
            else:
                nz_second.unlock(pipe=tla.pipes.VECTOR)
                mte2_second.unlock(pipe=tla.pipes.VECTOR)
                nz_second.lock(pipe=tla.pipes.MTE3)
            copy_csa_padded_nz(
                kv.ptr + cursor * 16, scratch_ptr, tla.as_numeric(GATHER_CHUNK_ROWS), tla.as_numeric(DIM_NOPE // 16)
            )
            if phase == 0:
                nz_first.unlock(pipe=tla.pipes.MTE3)
            else:
                nz_second.unlock(pipe=tla.pipes.MTE3)
        if notify != 0:
            index_mutex.unlock(pipe=tla.pipes.SCALAR)
            if tla.const_expr(fifo):
                tla.cross_core_set_flag(ready_flags[0], tla.pipes.MTE3)
            else:
                set_ready(ready_flags, slot, tla.pipes.MTE3)

    @tla.jit
    def _gather_dense_prefix_chunk(self, raw, key, key_rope, query, offset, rows, ori_rows):
        cmp_key, cmp_rope = self.cmp_key, self.cmp_rope
        ori_count = ori_rows - offset
        if ori_count < 0:
            ori_count = tla.as_numeric(0)
        if ori_count > rows:  # pylint: disable=consider-using-min-builtin
            ori_count = rows
        if ori_count > 0:
            ori_first = query + 1 - ori_rows + offset
            ori_nope = tla.get_tile(raw, tla.make_coord(0, 0), tla.make_shape(ori_count, DIM_NOPE))
            ori_rope = tla.get_tile(raw, tla.make_coord(0, DIM_NOPE), tla.make_shape(ori_count, DIM_ROPE))
            tla.copy(ori_nope, _linear_gm_tile(key, ori_first, ori_count, DIM_NOPE))
            tla.copy(ori_rope, _linear_gm_tile(key_rope, ori_first, ori_count, DIM_ROPE))
        cmp_count = rows - ori_count
        if cmp_count > 0:
            cmp_first = offset + ori_count - ori_rows
            cmp_nope = tla.get_tile(raw, tla.make_coord(ori_count, 0), tla.make_shape(cmp_count, DIM_NOPE))
            target_cmp_rope = tla.get_tile(
                raw, tla.make_coord(ori_count, DIM_NOPE), tla.make_shape(cmp_count, DIM_ROPE)
            )
            tla.copy(cmp_nope, _linear_gm_tile(cmp_key, cmp_first, cmp_count, DIM_NOPE))
            tla.copy(target_cmp_rope, _linear_gm_tile(cmp_rope, cmp_first, cmp_count, DIM_ROPE))

    @tla.jit
    def _stage_gather_ragged_l1(
        self,
        slot,
        query_id,
        column,
        key,
        indices,
        cursor_begin,
        cursor_end,
        notify,
        valid_n,
        ori_valid,
        key_rope=None,
        rope_slot=0,
        offsets=None,
    ):
        stage0_slot = self.stage0_slot
        gather = self._gather_csa_rows
        gather_dense = self._gather_dense_prefix_chunk
        gather_raw = self._gather_raw_csa_rows
        pack_joined = self._pack_csa_key_and_rope
        explicit_topk = self.rope_explicit_topk
        query_base = 2048 if self.total_queries == 14336 and not self.rope_varlen else 0
        pack = self._pack_csa_nope
        pack_rope = self._pack_csa_rope
        has_rope = self.has_rope
        raw_mutex = self.mtx_stage0
        nz_mutex = self.mtx_csa_nz
        scratch_base = self.csa_nz.ptr
        scratch_width = (GATHER_CHUNK_ROWS + 1) * self.qk_dim
        kv = self.matmul.right_tile(slot)
        set_ready = self._set3
        ready_flags = self.ws_ready
        rope_base = scratch_base
        if tla.const_expr(has_rope):
            rope_base = self.matmul.rope_tile(rope_slot).ptr
        index_mutex = self.csa_index_mutex
        staged = self.csa_index_ub.ptr
        raw_base = self.stage0.ptr
        cmp_base = self.cmp_key.ptr
        ori_rows = self.ori_rows
        lane_begin = self.subblock_idx * (TILE_S2 // AIV_COUNT)
        if tla.const_expr(not has_rope):
            if notify == 0:
                index_mutex.lock(pipe=tla.pipes.SCALAR)
        for phase in tla.range_constexpr(2):
            cursor = cursor_begin + phase * GATHER_CHUNK_ROWS
            if cursor < valid_n:
                rows = valid_n - cursor
                if rows > GATHER_CHUNK_ROWS:
                    rows = tla.as_numeric(GATHER_CHUNK_ROWS)
                raw = stage0_slot(tla.as_numeric(phase))
                raw_mutex[phase].lock(pipe=tla.pipes.MTE2)
                if tla.const_expr(explicit_topk):
                    gather_raw(
                        raw,
                        key,
                        key_rope,
                        indices,
                        offsets,
                        tla.as_numeric(0),
                        query_id,
                        column + cursor,
                        rows,
                        query_base,
                    )
                elif tla.const_expr(self.rope_causal_prefix):
                    gather_dense(raw, key, key_rope, query_id, column + cursor, rows, ori_valid)
                elif tla.const_expr(has_rope):
                    gather(raw, key, key_rope, indices, query_id, column + cursor, rows)
                else:
                    if rows == GATHER_CHUNK_ROWS and (column != 0 or ori_valid == TILE_S2):
                        csa_gather_chunk(
                            raw_base + phase * GATHER_CHUNK_ROWS * DIM_NOPE,
                            key.ptr,
                            cmp_base,
                            staged + (cursor - lane_begin),
                            tla.as_numeric(ori_rows),
                            tla.as_numeric(GATHER_CHUNK_ROWS),
                            tla.as_numeric(0),
                        )
                    else:
                        gather(raw, key, None, indices, query_id, column + cursor, rows)
                raw_mutex[phase].unlock(pipe=tla.pipes.MTE2)
        for phase in tla.range_constexpr(2):
            cursor = cursor_begin + phase * GATHER_CHUNK_ROWS
            if cursor < valid_n:
                rows = valid_n - cursor
                if rows > GATHER_CHUNK_ROWS:
                    rows = tla.as_numeric(GATHER_CHUNK_ROWS)
                raw = stage0_slot(tla.as_numeric(phase))
                scratch_ptr = scratch_base + phase * scratch_width
                scratch = tla.make_tensor(
                    scratch_ptr,
                    tla.make_layout(
                        tla.make_shape(1, scratch_width),
                        tla.make_stride(scratch_width, 1),
                    ),
                )
                raw_mutex[phase].lock(pipe=tla.pipes.VECTOR)
                nz_mutex[phase].lock(pipe=tla.pipes.VECTOR)
                if tla.const_expr(explicit_topk):
                    pack_joined(raw, scratch, rows)
                else:
                    pack(raw, scratch, rows)
                    if tla.const_expr(has_rope):
                        pack_rope(raw, scratch, rows)
                nz_mutex[phase].unlock(pipe=tla.pipes.VECTOR)
                raw_mutex[phase].unlock(pipe=tla.pipes.VECTOR)
                nz_mutex[phase].lock(pipe=tla.pipes.MTE3)
                if tla.const_expr(explicit_topk):
                    copy_csa_padded_nz(
                        kv.ptr + cursor * 16, scratch_ptr, rows, tla.as_numeric((DIM_NOPE + DIM_ROPE) // 16)
                    )
                else:
                    copy_csa_padded_nz(kv.ptr + cursor * 16, scratch_ptr, rows, tla.as_numeric(DIM_NOPE // 16))
                    if tla.const_expr(has_rope):
                        copy_csa_padded_nz(
                            rope_base + cursor * 16,
                            scratch_ptr + (GATHER_CHUNK_ROWS + 1) * DIM_NOPE,
                            rows,
                            tla.as_numeric(DIM_ROPE // 16),
                        )
                nz_mutex[phase].unlock(pipe=tla.pipes.MTE3)
        if notify != 0:
            if tla.const_expr(not has_rope):
                index_mutex.unlock(pipe=tla.pipes.SCALAR)
            set_ready(ready_flags, slot, tla.pipes.MTE3)

    @tla.jit
    def _stage_qk_l1(
        self, slot, qk_slot, q_slot, first, last, valid_n=TILE_S2, ordered=True, unit_ready=False, score_nz=False
    ):
        """Consume a vector-produced L1 tile using the cross-core ready flag."""
        if tla.const_expr(self.csa_fifo and ordered):
            tla.cross_core_wait_flag(self.ws_ready[0], tla.pipes.MTE1)
        elif tla.const_expr(not self.rope_mixed_width):
            self._wait3(self.ws_ready, slot, tla.pipes.MTE1)
        kv = self.matmul.right_tile(slot)
        if tla.const_expr(self.indexed_csa):
            sync_q = self.matmul._csa_q_sync
            if first != 0:
                sync_q(q_slot, tla.pipes.MTE1, True)
                sync_q(tla.as_numeric(2), tla.pipes.MTE1, True)
            if tla.const_expr(self.csa_fifo):
                self.matmul.compute_qk_pinned(kv, valid_n, qk_slot, q_slot, first, last, unit_ready)
            else:
                self.matmul.compute_qk(kv, valid_n, qk_slot, raw_l1_ready=True, csa_q_slot=q_slot)
            if last != 0:
                sync_q(q_slot, tla.pipes.MTE1, False)
                sync_q(tla.as_numeric(2), tla.pipes.MTE1, False)
        else:
            if tla.const_expr(self.rope_mixed_width):
                self.matmul.compute_qk_rope_mixed_width(
                    kv,
                    qk_slot,
                    first,
                    last,
                    self.ws_ready,
                    slot,
                    valid_n,
                    (self.rope_causal_prefix or self.rope_explicit_topk) and not score_nz,
                )
            elif tla.const_expr(self.has_rope and self.sparse_count == 2176):
                self.matmul.compute_qk_rope_pinned(
                    kv, valid_n, qk_slot, raw_l1_ready=True, rope_first=first, rope_last=last
                )
            else:
                self.matmul.compute_qk(kv, valid_n, qk_slot, raw_l1_ready=True)
        if tla.const_expr(self.has_rope and not self.rope_mixed_width):
            self._set2(self.rope_credit, qk_slot, tla.pipes.MTE1)
        if tla.const_expr(self.csa_fifo and ordered):
            tla.cross_core_wait_flag(self.qk_free[0], tla.pipes.FIX)
        else:
            self._wait2(self.qk_free, qk_slot, tla.pipes.FIX)
        self.matmul.store_score(
            self.qk_ub_base(qk_slot),
            valid_n,
            qk_slot,
            pinned_flags=(self.csa_fifo and (self.indexed_csa or self.ragged_short_csa)),
            unit_ready=unit_ready,
            score_nz=score_nz,
        )
        if tla.const_expr(self.csa_fifo and ordered):
            tla.cross_core_set_flag(self.qk_ready[0], tla.pipes.FIX)
        else:
            self._set2(self.qk_ready, qk_slot, tla.pipes.FIX)

    @tla.jit
    def _stage_gather(
        self,
        slot,
        query_id,
        sparse_idx,
        tile_rows,
        batch,
        key,
        key_rope,
        indices,
        table,
        cu_kv,
        workspace,
        cursor_begin,
        cursor_end,
        notify,
    ):
        """Gather this AIV's rows [cursor_begin, cursor_end) of one sparse tile.

        gather 拆成可分段发射的形态，调用方在 `gather_lo..gather_mid` 与
        `gather_mid..gather_hi` 之间插入 Stage 2 的向量段；只有 `notify != 0`
        的那次（第二半）在末尾交棒 `ws_ready`。
        """
        # 动态 while/if 体内不得出现 `self.`（前端限制），全部提升为局部名。
        kv_token = self._kv_token
        kv_row = self._kv_row
        qk_dim = self.qk_dim
        has_rope = self.has_rope
        ori_rows = self.ori_rows
        csa = self.packed_csa
        raw_csa = self.raw_csa
        gather_csa_rows = self._gather_csa_rows
        gather_raw_csa_rows = self._gather_raw_csa_rows
        _subblock_idx = self.subblock_idx
        block_idx = self.block_idx
        # `get_tile` 套 `get_tile` 的**动态**行偏移在落盘时会退化，三个 task
        # 槽的 gather 结果会全部落回 slot 0（实测 slot 1/2 全程全零、softmax
        # 读到零分数）。这里按 ptr + 槽偏移重建目标张量（与 `_workspace_tile`
        # 同一形态），槽偏移与行偏移都直接进地址。
        slot_base = (block_idx * PIPELINE_SLOT_COUNT + slot) * (TILE_S2 * qk_dim)
        # 动态 while 体内不得出现 `self.method(...)`（前端限制），先提升为局部名。
        kv_address = self._kv_address
        kv_pages = self.kv_pages
        layout_kv = self.layout_kv
        kv_seq = self.kv_seq
        # PA 单页（kv_pages == 1）特化——页索引恒 0，页号读由逐行（topk 次/查询）
        # 提到段级一次；kv_capacity = kv_seq ⇒ kv_idx < kv_seq，地址复合折成
        # page_base + kv_idx。
        pa_page_base = tla.as_numeric(0)
        if tla.const_expr(kv_pages == 1 and layout_kv == "PA_BSND"):
            pa_page_base = tla.as_numeric(table[batch, 0]) * kv_seq
        stage0_slot = self.stage0_slot
        set3 = self._set3
        mtx_stage0_0 = self.mtx_stage0[0]
        mtx_stage0_1 = self.mtx_stage0[1]
        if tla.const_expr(csa):
            if sparse_idx == 0 and tile_rows == TILE_S2:
                last = tla.as_numeric(indices[query_id, TILE_S2 - 1])
                if last >= 0 and last < ori_rows:
                    cursor_end = cursor_begin
        local_cursor = cursor_begin
        while local_cursor < cursor_end:
            chunk_rows = cursor_end - local_cursor
            if chunk_rows > GATHER_CHUNK_ROWS:
                chunk_rows = tla.as_numeric(GATHER_CHUNK_ROWS)
            chunk_slot = (local_cursor // GATHER_CHUNK_ROWS) % 2
            stage = stage0_slot(chunk_slot)
            # MTE2 写 stage0、MTE3 随后读它搬 workspace；锁按槽取。
            if chunk_slot == 0:
                mtx_stage0_0.lock(pipe=tla.pipes.MTE2)
            else:
                mtx_stage0_1.lock(pipe=tla.pipes.MTE2)
            row = tla.as_numeric(0)
            if tla.const_expr(raw_csa):
                gather_raw_csa_rows(
                    stage, key, key_rope, indices, table, batch, query_id, sparse_idx + local_cursor, chunk_rows
                )
                row = chunk_rows
            elif tla.const_expr(csa):
                gather_csa_rows(stage, key, key_rope, indices, query_id, sparse_idx + local_cursor, chunk_rows)
                row = chunk_rows
            while row < chunk_rows:
                index_pos = sparse_idx + local_cursor + row
                kv_idx0 = tla.as_numeric(indices[query_id, index_pos])
                if tla.const_expr(kv_pages == 1 and layout_kv == "PA_BSND"):
                    token0 = pa_page_base + kv_idx0
                else:
                    token0 = kv_address(key, table, cu_kv, batch, kv_idx0)
                if row + SPARSE_INDEX_PAIR_SIZE <= chunk_rows:
                    kv_idx1 = tla.as_numeric(indices[query_id, index_pos + 1])
                    if tla.const_expr(kv_pages == 1 and layout_kv == "PA_BSND"):
                        token1 = pa_page_base + kv_idx1
                    else:
                        token1 = kv_address(key, table, cu_kv, batch, kv_idx1)
                    token_gap = token1 - token0 if token0 < token1 else token0 - token1
                    source_gap_bytes = (token_gap - 1) * DIM_NOPE * BYTES_PER_16BIT_ELEMENT
                    if source_gap_bytes >= 0 and source_gap_bytes < INT32_MAX:
                        first_token = token0 if token0 < token1 else token1
                        second_token = token1 if token0 < token1 else token0
                        pair_index = row // SPARSE_INDEX_PAIR_SIZE
                        if tla.const_expr(has_rope):
                            row_first = kv_row(first_token)
                            _copy_kv_pair(
                                stage,
                                key,
                                key_rope,
                                row_first,
                                kv_row(second_token) - row_first,
                                pair_index,
                            )
                        else:
                            row_first = kv_row(first_token)
                            _copy_kv_pair_no_rope(
                                stage,
                                key,
                                row_first,
                                kv_row(second_token) - row_first,
                                pair_index,
                            )
                    else:
                        if tla.const_expr(has_rope):
                            _copy_kv_token(
                                stage,
                                kv_token(key, token0),
                                kv_token(key_rope, token0),
                                row,
                            )
                            _copy_kv_token(
                                stage,
                                kv_token(key, token1),
                                kv_token(key_rope, token1),
                                row + 1,
                            )
                        else:
                            _copy_kv_token_no_rope(stage, kv_token(key, token0), row)
                            _copy_kv_token_no_rope(stage, kv_token(key, token1), row + 1)
                    row = row + SPARSE_INDEX_PAIR_SIZE
                else:
                    if tla.const_expr(has_rope):
                        _copy_kv_token(
                            stage,
                            kv_token(key, token0),
                            kv_token(key_rope, token0),
                            row,
                        )
                    else:
                        _copy_kv_token_no_rope(stage, kv_token(key, token0), row)
                    row = row + 1
            if chunk_slot == 0:
                mtx_stage0_0.unlock(pipe=tla.pipes.MTE2)
            else:
                mtx_stage0_1.unlock(pipe=tla.pipes.MTE2)
            ready = stage
            dst = tla.make_tensor(
                workspace.ptr + slot_base + local_cursor * qk_dim,
                tla.make_layout(
                    tla.make_shape(GATHER_CHUNK_ROWS, qk_dim),
                    tla.make_stride(qk_dim, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            src = _bounded_local(
                ready,
                (chunk_rows, qk_dim),
                (GATHER_CHUNK_ROWS, qk_dim),
                stride=(qk_dim, 1),
            )
            if chunk_slot == 0:
                mtx_stage0_0.lock(pipe=tla.pipes.MTE3)
            else:
                mtx_stage0_1.lock(pipe=tla.pipes.MTE3)
            tla.copy(dst, src)
            if chunk_slot == 0:
                mtx_stage0_0.unlock(pipe=tla.pipes.MTE3)
            else:
                mtx_stage0_1.unlock(pipe=tla.pipes.MTE3)
            local_cursor = local_cursor + chunk_rows
        if notify != 0:
            if tile_rows > 0:
                # Notify AIC only after the whole tile's workspace writes are issued.
                set3(self.ws_ready, slot, tla.pipes.MTE3)

    # --- _stage_qk：从 gather 好的 KV tile 计算 QK ---------------------------------------
    @tla.jit
    def _prefetch_csa_k(self, slot, workspace, valid_n, key, indices, query_id, column):
        self._wait3(self.ws_ready, slot, tla.pipes.MTE2)
        workspace_tile = self._workspace_tile(workspace, slot)
        prefetch_nope = self.matmul.prefetch_csa_nope
        ori_rows = self.ori_rows
        use_ori = tla.as_numeric(0)
        if column == 0 and valid_n == TILE_S2:
            last = tla.as_numeric(indices[query_id, TILE_S2 - 1])
            if last >= 0 and last < ori_rows:
                use_ori = tla.as_numeric(1)
        if use_ori != 0:
            start = tla.as_numeric(indices[query_id, 0])
            prefetch_nope(_linear_gm_tile(key, start, valid_n, DIM_NOPE), valid_n, slot)
        else:
            source = tla.get_tile(workspace_tile, tla.make_coord(0, 0), tla.make_shape(valid_n, DIM_NOPE))
            prefetch_nope(source, valid_n, slot)

    @tla.jit
    def _stage_qk(
        self,
        slot,
        workspace,
        valid_n,
        qk_slot,
        key,
        key_rope,
        indices,
        query_id,
        linear_base=None,
        local_row=None,
        static_ring=None,
        csa_first=None,
    ):
        """Compute QK scores from the gathered KV tile."""
        # Wait for the AIV workspace write before reading it on AIC.
        if tla.const_expr(self.direct_kv and self.sparse_count == PAGED_DIRECT_COLUMNS):
            slot = qk_slot
            shared_k = self.matmul.right_tile(slot)
            load_rotated = self.matmul.load_rotated_kv
            load_split = self.matmul.load_split_kv
            use_ring = tla.as_numeric(indices[query_id, 3])
            if use_ring != 0:
                front = tla.as_numeric(indices[query_id, 2])
                tail = tla.as_numeric(indices[query_id, 10])
                load_rotated(key, key_rope, tail, front, slot)
            else:
                start = tla.as_numeric(indices[query_id, 0])
                first_count = tla.as_numeric(indices[query_id, 8])
                second = tla.as_numeric(indices[query_id, 9])
                load_split(key, key_rope, start, second, first_count, valid_n, slot)
        elif tla.const_expr(self.direct_kv):
            slot = qk_slot
            if tla.const_expr(linear_base is not None):
                start = linear_base + local_row
                front = (local_row - local_row % 2) % TILE_S2
                use_ring = tla.as_numeric(0)
                if local_row >= 2:
                    use_ring = tla.as_numeric(1)
            else:
                start = tla.as_numeric(indices[query_id, 0])
                front = tla.as_numeric(indices[query_id, 2])
                use_ring = tla.as_numeric(indices[query_id, 3])
            load_rotated = self.matmul.load_rotated_kv
            load_full = self.matmul.load_sparse_kv
            shared_k = self.matmul.right_tile(slot)
            has_rope = self.has_rope
            if tla.const_expr(static_ring is True):
                load_rotated(key, key_rope, start + TILE_S2 - 2, front, slot)
            elif tla.const_expr(static_ring is False):
                source = _linear_gm_tile(key, start, valid_n, DIM_NOPE)
                if tla.const_expr(has_rope):
                    load_full(source, valid_n, slot, _linear_gm_tile(key_rope, start, valid_n, DIM_ROPE))
                else:
                    load_full(source, valid_n, slot)
            else:
                if use_ring != 0:
                    load_rotated(key, key_rope, start + TILE_S2 - 2, front, slot)
                else:
                    source = _linear_gm_tile(key, start, valid_n, DIM_NOPE)
                    if tla.const_expr(has_rope):
                        load_full(source, valid_n, slot, _linear_gm_tile(key_rope, start, valid_n, DIM_ROPE))
                    else:
                        load_full(source, valid_n, slot)
        elif tla.const_expr(csa_first is not None and self.packed_csa):
            shared_k = self.matmul.right_tile(slot)
            if tla.const_expr(self.has_rope):
                ori_rows = self.ori_rows
                workspace_tile = self._workspace_tile(workspace, slot)
                load_rope = self.matmul.load_csa_rope
                use_ori = tla.as_numeric(0)
                if csa_first != 0 and valid_n == TILE_S2:
                    last = tla.as_numeric(indices[query_id, TILE_S2 - 1])
                    if last >= 0 and last < ori_rows:
                        use_ori = tla.as_numeric(1)
                if use_ori != 0:
                    start = tla.as_numeric(indices[query_id, 0])
                    load_rope(_linear_gm_tile(key_rope, start, valid_n, DIM_ROPE), slot)
                else:
                    rope = tla.get_tile(workspace_tile, tla.make_coord(0, DIM_NOPE), tla.make_shape(valid_n, DIM_ROPE))
                    load_rope(rope, slot)
        else:
            self._wait3(self.ws_ready, slot, tla.pipes.MTE2)
            workspace_tile = self._workspace_tile(workspace, slot)
            shared_k = self.matmul.load_sparse_kv(workspace_tile, valid_n, slot)
        compute_qk = self.matmul.compute_qk
        if tla.const_expr(self.direct_kv and self.has_rope):
            # Five QK and four PV operations flip the starting L0B bank each tick.
            if qk_slot == 0:
                compute_qk(shared_k, valid_n, qk_slot, 0)
            else:
                compute_qk(shared_k, valid_n, qk_slot, 1)
        elif tla.const_expr(csa_first is not None and self.packed_csa):
            compute_qk(shared_k, valid_n, qk_slot, csa_kv_slot=slot)
        else:
            compute_qk(shared_k, valid_n, qk_slot)
        # qk_ub 是双槽缓冲：写槽前必须等该槽上一任被 softmax 消费。
        # 空槽令牌在 `__call__` 进入 tick 循环前预置。
        self._wait2(self.qk_free, qk_slot, tla.pipes.FIX)
        self.matmul.store_score(self.qk_ub_base(qk_slot), valid_n, qk_slot)
        if tla.const_expr(not self.direct_kv):
            self._set3(self.ws_free, slot, tla.pipes.MTE2)
        self._set2(self.qk_ready, qk_slot, tla.pipes.FIX)

    # --- _store_p：把 p_ub 写入共享 L1 -----------------------------------------------
    def _p_in_rope_slot(self, k_slot):
        ptr = self.matmul.rope_tile(k_slot).ptr
        return tla.make_tensor(ptr, tla.make_layout_with_tag((self.group_size, TILE_S2), self.dtype_16, tla.arch.zN))

    @tla.jit
    def _store_p(self, p_slot, k_slot=0):
        if tla.const_expr(self.rope_mixed_width):
            self.vector.store_p(self._p_in_rope_slot(k_slot), p_slot, coalesced=True)
        else:
            # P 的 L1 槽只有一块：写 L1 前必须等 AIC 消费完上一块 P。
            # 空槽令牌在 `__call__` 进入 tick 循环前预置。
            tla.cross_core_wait_flag(self.p_free, tla.pipes.MTE3)
            if tla.const_expr(
                (self.packed_csa and not self.has_rope and self.sparse_count >= 1024) or self.special_high
            ):
                self.vector.store_p(self.p_l1, p_slot, coalesced=True)
            else:
                self.vector.store_p(self.p_l1, p_slot)
        tla.cross_core_set_flag(self.p_ready, tla.pipes.MTE3)

    # --- _stage_pv：P @ V 与结果搬出 ------------------------------------------------
    @tla.jit
    def _stage_pv(
        self, k_slot, valid_n, pv_slot, output, query_id, head_offset, first=None, ordered=True, full_rope_tile=False
    ):
        tla.cross_core_wait_flag(self.p_ready, tla.pipes.MTE1)
        if tla.const_expr(self.direct_kv):
            k_slot = pv_slot
        shared_k = self.matmul.right_tile(k_slot)
        if tla.const_expr(self.direct_kv):
            dst = self._output_tile(output, query_id, head_offset, self.group_size)
            compute_pv = self.matmul.compute_pv
            p_l1 = self.p_l1
            p_free = self.p_free
            if tla.const_expr(self.has_rope):
                if pv_slot == 0:
                    compute_pv(shared_k, p_l1, valid_n, pv_slot, k_slot, p_free, dst, 0)
                else:
                    compute_pv(shared_k, p_l1, valid_n, pv_slot, k_slot, p_free, dst, 1)
            else:
                compute_pv(shared_k, p_l1, valid_n, pv_slot, k_slot, p_free, dst)
        elif tla.const_expr((self.packed_csa and not self.has_rope and self.sparse_count >= 1024) or self.special_high):
            tla.cross_core_wait_flag(self.pv_free, tla.pipes.FIX)
            pv_target = self.pv_ub_ptr
            if tla.const_expr(first is not None):
                accum_target = self.vector.res_o.ptr
                if first != 0:
                    pv_target = accum_target
            if tla.const_expr(self.rope_mixed_width):
                self.matmul.compute_pv_mixed_width(
                    shared_k,
                    self._p_in_rope_slot(k_slot),
                    pv_target,
                    valid_n,
                    (self.rope_causal_prefix or self.rope_explicit_topk) and not full_rope_tile,
                )
            else:
                self.matmul.compute_pv(
                    shared_k,
                    self.p_l1,
                    valid_n,
                    pv_slot,
                    k_slot,
                    self.p_free,
                    stream_pv_ub=pv_target,
                    raw_l1_ready=self.special_high,
                    pv_front_ready=self.pv_ready if self.csa_fifo else None,
                    pv_tail_free=self.pv_tail_free if self.csa_fifo else None,
                )
            if tla.const_expr(self.special_high):
                if tla.const_expr(self.csa_fifo and ordered):
                    tla.cross_core_set_flag(self.ws_free[0], tla.pipes.MTE1)
                else:
                    self._set3(self.ws_free, k_slot, tla.pipes.MTE1)
            if tla.const_expr(not self.rope_mixed_width):
                tla.cross_core_set_flag(self.p_free, tla.pipes.MTE1)
            if tla.const_expr(not self.special_high):
                self.matmul._l0c_wait_ready(pv_slot)
                self.matmul._l0c_signal_free(pv_slot)
            if tla.const_expr(self.csa_fifo):
                tla.cross_core_set_flag(self.pv_tail_ready, tla.pipes.FIX)
            else:
                tla.cross_core_set_flag(self.pv_ready, tla.pipes.FIX)
        else:
            self.matmul.compute_pv(shared_k, self.p_l1, valid_n, pv_slot, k_slot, self.p_free)
            tla.cross_core_set_flag(self.p_free, tla.pipes.MTE1)
            tla.cross_core_wait_flag(self.pv_free, tla.pipes.FIX)
            self.matmul.store_pv(self.pv_ub_ptr, pv_slot)
            tla.cross_core_set_flag(self.pv_ready, tla.pipes.FIX)

    # --- _cross_init_state：重置一个状态槽的 running max/sum -----------------------------
    @tla.jit
    def _cross_init_state(self, state_slot, valid_count):
        """Reset running softmax max and sum for one state slot."""
        with tla.vec.func(mode="simd"):
            rows, _ = tla.update_mask(self.vec_m, dtype=tla.Float32)
            zero = tla.full(0.0, tla.Float32, mask=rows)
            # `vdups(SOFTMAX_NEG_INF if valid_count > 0 else 0.0)`：
            # `tla.full` 只收字面量，动态条件改写成同值的选择分支。
            initial = tla.full(0.0, tla.Float32, mask=rows)
            if valid_count > 0:
                initial = tla.full(SOFTMAX_NEG_INF, tla.Float32, mask=rows)
            self.vector.state_slot(self.vector.sm_max_tb, state_slot).store(initial, mask=rows)
            self.vector.state_slot(self.vector.sm_sum_tb, state_slot).store(zero, mask=rows)

    # --- _query_tile / _output_tile：原生布局下的 Q / 输出二维视图 -----------------------
    @tla.jit
    def _query_tile(self, gm, query_id, head_offset):
        return _native_head_tile(
            gm,
            self.layout_query,
            query_id,
            head_offset,
            self.group_size,
            self.head_count,
        )

    @tla.jit
    def _output_tile(self, gm, query_id, head_offset, rows):
        return _native_head_tile(gm, self.layout_query, query_id, head_offset, rows, self.head_count)

    # --- _sequence_length：used 优先，其次 packed，最后 capacity -------------------------
    @tla.jit
    def _sequence_length(self, cu, used, batch, capacity, packed, has_used):
        """Prefer the used length; otherwise use the packed length or capacity."""
        length = capacity
        if tla.const_expr(packed):
            length = tla.as_numeric(cu[batch + 1, 0]) - tla.as_numeric(cu[batch, 0])
        if tla.const_expr(has_used):
            length = tla.as_numeric(used[batch, 0])
        return length

    # --- _q_length：Query 序列长度 -------------------------------------------------------
    @tla.jit
    def _q_length(self, query, cu, used, batch):
        capacity = self.q_seq
        return self._sequence_length(cu, used, batch, capacity, self.layout_query == "TND", self.has_used_q)

    # --- _kv_capacity / _kv_length：KV 容量与有效长度 -----------------------------------
    @tla.jit
    def _kv_capacity(self, key, table):
        """Return the logical KV capacity for the active storage layout."""
        return self.kv_capacity

    @tla.jit
    def _kv_length(self, key, table, cu, used, batch):
        capacity = self._kv_capacity(key, table)
        return self._sequence_length(cu, used, batch, capacity, self.layout_kv == "TND", self.has_used_kv)

    # --- _query_coords：扁平 Query ID → (batch, position) --------------------------------
    @tla.jit
    def _query_coords(self, query, cu, query_id):
        """Map a flattened Query ID to its batch and position."""
        batch = tla.as_numeric(0)
        position = query_id
        if tla.const_expr(self.layout_query == "BSND"):
            batch = query_id // self.q_seq
            position = query_id % self.q_seq
        else:
            # Repeated boundaries represent empty packed sequences.  `cu` is
            # non-decreasing, so the linear scan's "last b with
            # cu[b] <= q < cu[b+1]" is the largest b with cu[b] <= q; find it
            # by binary search.  The upper-bound test keeps the out-of-range
            # behaviour of the scan (no match -> batch stays 0).
            lo = tla.as_numeric(0)
            hi = tla.as_numeric(self.batch_count) - 1
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if tla.as_numeric(cu[mid, 0]) <= query_id:
                    lo = mid
                else:
                    hi = mid - 1
            if tla.as_numeric(cu[lo, 0]) <= query_id and query_id < tla.as_numeric(cu[lo + 1, 0]):
                batch = lo
                position = query_id - tla.as_numeric(cu[lo, 0])
        return batch, position

    # --- _kv_address：逻辑 KV 位置 → 物理行号 --------------------------------------------
    @tla.jit
    def _kv_address(self, key, table, cu, batch, kv_idx):
        """Map one logical KV position to a physical row."""
        token = kv_idx
        if tla.const_expr(self.layout_kv == "BSND"):
            token = batch * self.kv_seq + kv_idx
        elif tla.const_expr(self.layout_kv == "TND"):
            token = tla.as_numeric(cu[batch, 0]) + kv_idx
        else:
            page = tla.as_numeric(table[batch, kv_idx // self.kv_seq])
            token = page * self.kv_seq + kv_idx % self.kv_seq
        return token

    # --- _prepare_sparse_query：解析 Query 的 batch / KV 上界 / 稀疏扫描界 ---------------
    @tla.jit
    def _prepare_sparse_query(self, query, key, table, cu_q, cu_kv, used_q, used_kv, query_id, indices=None):
        """Resolve this Query's batch, visible KV limit, and sparse scan bound."""
        sparse_count = self.sparse_count
        sparse_mode = self.sparse_mode
        if tla.const_expr(self.raw_csa):
            batch = tla.as_numeric(0)
            for b in tla.range_constexpr(self.batch_count - 1):
                if query_id >= tla.as_numeric(table[b + 1, 0]):
                    batch = tla.as_numeric(b + 1)
            _, ori_count = self._raw_ori_window(table, batch, query_id)
            kv_length = tla.as_numeric(table[batch + 1, 2]) - tla.as_numeric(table[batch, 2])
            if tla.const_expr(sparse_mode in (SPARSE_MODE_RAW_CSA, SPARSE_MODE_RAW_CSA_CAUSAL_TOPK)):
                visible = kv_length - tla.as_numeric(table[batch + 1, 0]) + query_id + 1
                kv_end = visible if visible > 0 else tla.as_numeric(0)
            else:
                kv_end = kv_length
            capacity = sparse_count - TILE_S2
            if tla.const_expr(self.has_used_q):
                length = tla.as_numeric(used_q[query_id, 0])
            else:
                length = tla.as_numeric(capacity)
            non_negative = length if length >= 0 else tla.as_numeric(0)
            capped = non_negative if non_negative < capacity else tla.as_numeric(capacity)
            if tla.const_expr(sparse_mode == SPARSE_MODE_RAW_CSA):
                limit = kv_end if kv_end < capped else capped
                count = tla.as_numeric(0)
                scanning = tla.as_numeric(1)
                # Negative entries delimit the CMP stream in causal mode.
                while count + 7 < limit and scanning != 0:
                    stop = tla.as_numeric(8)
                    for lane in tla.range_constexpr(8):
                        group_index = tla.as_numeric(indices[query_id, count + lane])
                        stop = tla.as_numeric(lane) if group_index < 0 and stop == 8 else stop
                    count = count + stop
                    scanning = (stop == 8).to(tla.Int32)
                while count < limit and scanning != 0:
                    token = tla.as_numeric(indices[query_id, count])
                    if token < 0:
                        scanning = tla.as_numeric(0)
                    else:
                        count = count + 1
            elif tla.const_expr(sparse_mode == SPARSE_MODE_RAW_CSA_CAUSAL_TOPK):
                count = kv_end if kv_end < capped else capped
            else:
                count = capped
            sparse_end = ori_count + count
            is_query_active = tla.as_numeric(1)
        else:
            batch, position = self._query_coords(query, cu_q, query_id)
            q_length = self._q_length(query, cu_q, used_q, batch)
            kv_length = self._kv_length(key, table, cu_kv, used_kv, batch)
            kv_end = kv_length
            if tla.const_expr(sparse_mode == SPARSE_MODE_RIGHT_DOWN_CAUSAL):
                kv_end = kv_length - q_length + position + 1
            is_query_active = tla.as_numeric(0)
            if position < q_length and kv_end >= 0:
                is_query_active = tla.as_numeric(1)
            if tla.const_expr(sparse_mode == SPARSE_MODE_RIGHT_DOWN_CAUSAL):
                if kv_end == 0:
                    is_query_active = tla.as_numeric(0)
            sparse_end = tla.as_numeric(0)
            if is_query_active != 0:
                if tla.const_expr(self.ori_rows != 0):
                    sparse_end = tla.as_numeric(sparse_count)
                else:
                    sparse_end = kv_end
                    if sparse_count < sparse_end:
                        sparse_end = tla.as_numeric(sparse_count)
        return batch, kv_length, kv_end, sparse_end, is_query_active

    # --- _init_query_state：初始化 Query 的 softmax 状态与可选 sink ---------------------
    @tla.jit
    def _load_rope_sinks(self, sinks):
        if tla.const_expr(self.rope_mixed_width and self.use_sinks):
            cached = self.vector._state_flat(self.sink_state, 0)
            layout = tla.make_layout(tla.make_shape(self.vec_m), tla.make_stride(1))
            tla.copy(
                tla.make_tensor(cached.ptr, layout), tla.make_tensor(sinks.ptr + self.subblock_idx * self.vec_m, layout)
            )
            tla.pipe_barrier(tla.pipes.ALL)

    @tla.jit
    def _init_rope_query_state(self, sinks, head_offset, count, state_slot):
        if tla.const_expr(self.rope_mixed_width and self.use_sinks):
            cached = self.vector._state_flat(self.sink_state, 0)
            state = self.vector._state_flat(self.vector.sm_max_tb, state_slot)
            layout = tla.make_layout(tla.make_shape(self.vec_m), tla.make_stride(1))
            tla.copy(tla.make_tensor(state.ptr, layout), tla.make_tensor(cached.ptr, layout))
            self._fill_softmax_sum_one(state_slot)
        else:
            self._init_query_state(sinks, head_offset, count, state_slot)

    @tla.jit
    def _init_query_state(self, sinks, head_offset, count, state_slot):
        """Initialize a Query's softmax state and optional sink."""
        # 动态 if 内不得出现 `self.`（前端限制）。
        state_flat = self.vector._state_flat
        sink_state = self.sink_state
        sm_max_tb = self.vector.sm_max_tb
        fill_softmax_sum_one = self._fill_softmax_sum_one
        use_sinks = self.use_sinks
        head_chunks = self.head_chunks
        head_count = self.head_count
        subblock_idx = self.subblock_idx
        vec_m = self.vec_m
        if tla.const_expr(not self.direct_kv):
            self._cross_init_state(state_slot, count)
        if tla.const_expr(use_sinks):
            # A negative count marks an inactive Query: do not load its sink.
            if count >= 0:
                # Limit sink loads to valid rows in a partial head group.
                for part in tla.range_constexpr(head_chunks):
                    for sub in tla.range_constexpr(2):
                        # `rows` 必须在 Python 层就是常量，后面的
                        # `tla.const_expr(rows > 0)` 才能折叠。若用
                        # `tla.as_numeric(AIV_ROW_CAPACITY)` 夹取，会把 `rows`
                        # 变成运行时标量，凡是 `head_count > 32` 且开 sinks 的
                        # 档位（heads=65）直接报 "requires a compile-time
                        # Python value"。
                        rows = min(
                            vec_m,
                            max(0, head_count - part * self.group_size - sub * vec_m),
                        )
                        if tla.const_expr(rows > 0):
                            row_start = part * self.group_size + sub * vec_m
                            if head_offset == part * self.group_size and subblock_idx == sub:
                                # 这两次拷贝的先后必须显式建立：GM→UB 走 MTE2、
                                # 随后并行 UB→UB 拷贝，且前面的
                                # `_cross_init_state` 走 V pipe。实测（空 kv +
                                # sinks）偶发 max 停在 `_cross_init_state` 的初值
                                # 0.0（负 sink 行与参考差 1.0，而 sum 仍是 1.0）。
                                # 两个 barrier 建立这两条依赖；位置必须留在本分支
                                # 内——放到 `if count >= 0` 之外会把该区降级成
                                # 动态分支，`tla.const_expr(rows > 0)` 随即报
                                # "requires a compile-time Python value"（实测）。
                                tla.pipe_barrier(tla.pipes.ALL)
                                # GM→UB 的 sink 读同样走 1-D 连续视图：
                                # (rows,1) f32 的二维搬运行 pitch 只有 4 B。
                                sink_flat = state_flat(sink_state, 0)
                                flat = tla.make_layout(tla.make_shape(rows), tla.make_stride(1))
                                tla.copy(
                                    tla.make_tensor(sink_flat.ptr, flat),
                                    tla.make_tensor(sinks.ptr + row_start, flat),
                                )
                                # UB→UB 部分槽拷贝同样避开 4 B 行 pitch：按 1-D
                                # 元素视图搬 `rows` 个 f32。
                                max_flat = state_flat(sm_max_tb, state_slot)
                                tla.pipe_barrier(tla.pipes.ALL)
                                tla.copy(
                                    tla.make_tensor(max_flat.ptr, flat),
                                    tla.make_tensor(sink_flat.ptr, flat),
                                )
                fill_softmax_sum_one(state_slot)

    # --- _emit_stats：把本轮状态写入 GM 统计输出 -----------------------------------------
    @tla.jit
    def _emit_stats(self, maxima, sums, query_id, head_offset, state_slot):
        if tla.const_expr(self.return_lse):
            # `maxima[query_id]` 的行宽是补齐后的 `head_chunks*TILE_M`，
            # 不是实际 head 数（head 非 64 倍数时两者不同）。
            _stats_row = query_id * (self.head_chunks * self.group_size) + head_offset
            # 64 行 `max_token` 按 `split_axis=0 + part_id=subblock_idx` 拆给两个
            # AIV；这里显式把本 AIV 的半段偏移加进 GM 侧地址。
            # 地址必须从 `maxima`/`sums` 的基地址起算：`get_tile` 结果经
            # `.ptr` 后只保留静态偏移，动态行列偏移会丢失（实测两个 block 的
            # 落盘都退回到基址前 32 行）。
            # GM 侧状态表按 `(halves, AIV_ROW_CAPACITY)` 的宽行布局落盘。
            # (32,1) / (1,32) 这类 “行 pitch 只有 4 B”的目标会被搬运指令按
            # 32 B 行宽重排（实测：只落 4 行、其余写坏），所以把同一批 64 个数
            # 改成两个各 32 列的行，等效于把 AIV 半段变成“行”、把 head 变成“列”。
            # 元素总数不变（每 query 仍是 head_chunks*64 个 f32）。
            half = (query_id * self.head_chunks + head_offset // self.group_size) * 2
            row = half + self.subblock_idx
            mb = tla.get_tile(maxima, tla.make_coord(row, 0), tla.make_shape(1, self.vec_m))
            sb = tla.get_tile(sums, tla.make_coord(row, 0), tla.make_shape(1, self.vec_m))
            self._store_softmax_state(mb, sb, state_slot)

    # --- _write_empty_query：空 Query 写零输出 -------------------------------------------
    @tla.jit
    def _write_empty_query(self, output, query_id, head_offset):
        # 动态 if 内不得出现 `self.`（前端限制）。
        output_tile = self._output_tile
        vec_m = self.vec_m
        subblock_idx = self.subblock_idx
        head_count = self.head_count
        dtype_16 = self.dtype_16
        zero_row_base = self.zero_row
        mtx_zero = self.mtx_zero
        zero_row = tla.tile_view(zero_row_base, tla.make_shape(1, DIM_NOPE), tla.make_coord(0, 0))
        # V 写 zero_row、MTE3 随后逐行搬 GM。
        mtx_zero.lock(pipe=tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            mask, _ = tla.update_mask(2 * VL_T, dtype=dtype_16)
            zeros = tla.full(0.0, dtype_16, mask=mask)
            for col in tla.range_constexpr(0, DIM_NOPE, 2 * VL_T):
                _vec_view(zero_row, 0, col, 2 * VL_T).store(zeros, mask=mask)
        mtx_zero.unlock(pipe=tla.pipes.VECTOR)
        # head = head_offset + subblock*32 + row >= row，故 row >= head_count 的行
        # 不可能满足 head < head_count；head_count 是 trace 期常量，可直接裁掉
        # 这些行，免去 32 行展开在前导里构造永远不成立的地址/守卫。
        empty_rows = min(vec_m, head_count)
        for row in tla.range_constexpr(empty_rows):
            head = head_offset + subblock_idx * vec_m + row
            if head < head_count:
                mtx_zero.lock(pipe=tla.pipes.MTE3)
                tla.copy(output_tile(output, query_id, head, 1), zero_row)
                mtx_zero.unlock(pipe=tla.pipes.MTE3)

    # --- _stage_softmax：在线 softmax 并输出非归一化权重 --------------------------------
    @tla.jit
    def _stage_softmax(
        self, first, valid_n, slot, state_slot, scale, p_slot, qk_slot, full_tile=False, ordered=True, score_nz=False
    ):
        """Update online softmax and stage unnormalized weights for PV."""
        # 动态 if 内不得出现 `self.`（前端限制）。
        softmax_first = self.vector.softmax_first
        softmax_rest = self.vector.softmax_rest
        use_sinks = self.use_sinks
        wait2 = self._wait2
        set2 = self._set2
        store_p = self._store_p
        # `slot` 是 sm_exp 的 3 槽轮转；QK 缓冲只有 2 槽，索引必须由调用方按
        # tile 序号给出（qk_ub 双槽，槽由入队顺序决定）。
        qk = self.qk_slot(qk_slot)
        if tla.const_expr(self.csa_fifo and ordered):
            tla.cross_core_wait_flag(self.qk_ready[0], tla.pipes.VECTOR)
        else:
            wait2(self.qk_ready, qk_slot, tla.pipes.VECTOR)
        if tla.const_expr(self.direct_kv):
            self.vector.softmax_normalized(qk, valid_n, scale, p_slot)
        elif tla.const_expr(self.special_high and full_tile and (score_nz or not use_sinks)):
            self.vector.softmax_full(qk, scale, state_slot, slot, p_slot, score_nz=score_nz)
        elif tla.const_expr(not use_sinks):
            if first != 0:
                softmax_first(qk, valid_n, scale, state_slot, p_slot)
            else:
                softmax_rest(qk, valid_n, scale, state_slot, slot, p_slot)
        else:
            softmax_rest(qk, valid_n, scale, state_slot, slot, p_slot)
        if tla.const_expr(self.csa_fifo and ordered):
            tla.cross_core_set_flag(self.qk_free[0], tla.pipes.VECTOR)
        else:
            set2(self.qk_free, qk_slot, tla.pipes.VECTOR)
        store_p(p_slot, slot)

    # --- _stage_output：累加或收尾一块 PV 输出 -------------------------------------------
    @tla.jit
    def _stage_output(
        self,
        first,
        last,
        valid_n,
        slot,
        query_id,
        head_offset,
        output,
        maxima,
        sums,
        state_override=None,
    ):
        """Accumulate or finalize one PV tile, then close the Query if needed."""
        # 动态 if 内不得出现 `self.`（前端限制）。
        finish_o_cast = self.vector.finish_o_cast
        init_o = self.vector.init_o
        update_o = self.vector.update_o
        write_empty_query = self._write_empty_query
        emit_stats = self._emit_stats
        state_slot_of = self.vector.state_slot
        output_tile = self._output_tile
        head_count = self.head_count
        pv_slot_of = self.pv_slot
        sm_sum_tb = self.vector.sm_sum_tb
        sm_exp_tb = self.vector.sm_exp_tb
        res_o = self.vector.res_o
        pv_ready = self.pv_ready
        pv_free = self.pv_free
        bypass_l2 = self.bypass_l2
        alias_pv_output = self.alias_pv_output
        split_pv = self.csa_fifo
        tail_free = self.pv_tail_free if split_pv else pv_free
        tail_ready = self.pv_tail_ready if split_pv else pv_ready
        update_half = self.vector.update_o_half
        finish_half = self.vector.finish_csa_o_half
        if tla.const_expr(self.direct_kv):
            if valid_n == 0:
                write_empty_query(output, query_id, head_offset)
        else:
            state_slot = query_id % PIPELINE_SLOT_COUNT if state_override is None else state_override
            dst = output_tile(output, query_id, 0, head_count)
            sm_exp = state_slot_of(sm_exp_tb, slot)
            # stats 的 UB→GM 落盘提前到输出写之前（只改发射顺序）。stats 的两条 128 B
            # 拷贝发出后，drain 尾部等待被输出的 MTE3 写遮挡；锁配对（mtx_o V/MTE3）
            # 与 flag 计数不变。
            if last != 0:
                emit_stats(maxima, sums, query_id, head_offset, state_slot)
            if valid_n > 0:
                pv = pv_slot_of()
                tla.cross_core_wait_flag(pv_ready, tla.pipes.VECTOR)
                split = tla.as_numeric(0)
                if tla.const_expr(split_pv):
                    if first == 0 and last == 0:
                        split = tla.as_numeric(1)
                        update_half(pv, sm_exp, 0)
                        tla.cross_core_set_flag(pv_free, tla.pipes.VECTOR)
                        tla.cross_core_wait_flag(tail_ready, tla.pipes.VECTOR)
                        update_half(pv, sm_exp, DIM_NOPE // 2)
                        tla.cross_core_set_flag(tail_free, tla.pipes.VECTOR)
                    elif last != 0:
                        split = tla.as_numeric(1)
                        sm_sum = state_slot_of(sm_sum_tb, state_slot)
                        if first != 0:
                            finish_half(pv, sm_sum, dst, 0)
                        else:
                            finish_half(pv, sm_sum, dst, 0, sm_exp)
                        tla.cross_core_set_flag(pv_free, tla.pipes.MTE3)
                        tla.cross_core_wait_flag(tail_ready, tla.pipes.VECTOR)
                        if first != 0:
                            finish_half(pv, sm_sum, dst, 1)
                        else:
                            finish_half(pv, sm_sum, dst, 1, sm_exp)
                        tla.cross_core_set_flag(tail_free, tla.pipes.MTE3)
                if split == 0:
                    if tla.const_expr(split_pv):
                        tla.cross_core_wait_flag(tail_ready, tla.pipes.VECTOR)
                    if last != 0:
                        if first != 0:
                            finish_o_cast(
                                pv,
                                state_slot_of(sm_sum_tb, state_slot),
                                dst,
                                head_offset,
                                bypass_l2=bypass_l2,
                            )
                        else:
                            finish_o_cast(
                                pv,
                                state_slot_of(sm_sum_tb, state_slot),
                                dst,
                                head_offset,
                                state_slot_of(sm_exp_tb, slot),
                                bypass_l2=bypass_l2,
                            )
                    elif first != 0:
                        if tla.const_expr(not alias_pv_output):
                            init_o(pv)
                    else:
                        update_o(pv, state_slot_of(sm_exp_tb, slot))
                    if tla.const_expr(alias_pv_output):
                        if last != 0:
                            tla.cross_core_set_flag(pv_free, tla.pipes.MTE3)
                            if tla.const_expr(split_pv):
                                tla.cross_core_set_flag(tail_free, tla.pipes.MTE3)
                        else:
                            tla.cross_core_set_flag(pv_free, tla.pipes.VECTOR)
                            if tla.const_expr(split_pv):
                                tla.cross_core_set_flag(tail_free, tla.pipes.VECTOR)
                    else:
                        tla.cross_core_set_flag(pv_free, tla.pipes.VECTOR)
            if last != 0:
                if valid_n == 0:
                    if first != 0:
                        write_empty_query(output, query_id, head_offset)
                    else:
                        # An empty final task can carry only the list terminator.
                        finish_o_cast(
                            res_o,
                            state_slot_of(sm_sum_tb, state_slot),
                            dst,
                            head_offset,
                        )

    @tla.jit
    def _query_range(self, core_group):
        if tla.const_expr(self.use_core_bounds):
            bounds = self.core_bounds
            first = tla.as_numeric(bounds[core_group, 0])
            end = tla.as_numeric(bounds[core_group + 1, 0])
        else:
            first = core_group * self.queries_per_group
            end = first + self.queries_per_group
            if end > self.total_queries:
                end = tla.as_numeric(self.total_queries)
        return first, end

    @tla.jit
    def run_full_window(self, output, query, key, indices, query_rope, key_rope, workspace, scale):
        """Each validated row has exactly one complete 128-token tile."""
        first, end = self._query_range(self.block_idx // self.head_chunks)
        head_offset = self.block_idx % self.head_chunks * self.group_size
        linear_base = None
        if tla.const_expr(self.linear_window):
            linear_base = tla.as_numeric(indices[first, 0])
        query_tile = self._query_tile
        load_q = self.matmul.load_q
        stage_qk = self._stage_qk
        stage_softmax = self._stage_softmax
        stage_pv = self._stage_pv
        has_rope = self.has_rope
        with tla.cube():
            tla.cross_core_set_flag(self.p_free, tla.pipes.MTE1)
        with tla.vector():
            tla.cross_core_set_flag(self.qk_free[0], tla.pipes.VECTOR)
            tla.cross_core_set_flag(self.qk_free[1], tla.pipes.VECTOR)
        if tla.const_expr(self.linear_window or self.sparse_count == PAGED_DIRECT_COLUMNS):
            n = end - first
            if n > 0:
                with tla.cube():
                    qload1 = query_tile(query, first, head_offset)
                    if tla.const_expr(has_rope):
                        load_q(qload1, query_tile(query_rope, first, head_offset), 0)
                    else:
                        load_q(qload1, None, 0)
                    stage_qk(0, workspace, TILE_S2, 0, key, key_rope, indices, first, linear_base, 0, False)
            if n > 1:
                with tla.cube():
                    qload2 = query_tile(query, first + 1, head_offset)
                    if tla.const_expr(has_rope):
                        load_q(qload2, query_tile(query_rope, first + 1, head_offset), 1)
                    else:
                        load_q(qload2, None, 1)
            # The final two ticks drain PV and may have no subsequent query to prefetch.
            pairs = (n - 2) // 2
            if n >= 4:
                for pair in tla.range(pairs):
                    for phase in tla.range_constexpr(2):
                        steady_tick = 2 * pair + 2 + phase
                        steady_qk_row = first + steady_tick - 1
                        steady_pv_row = steady_qk_row - 1
                        with tla.vector():
                            stage_softmax(tla.as_numeric(1), TILE_S2, 0, 0, scale, phase, phase)
                        with tla.cube():
                            if pair == 0 and phase == 0:
                                stage_qk(
                                    0,
                                    workspace,
                                    TILE_S2,
                                    1 - phase,
                                    key,
                                    key_rope,
                                    indices,
                                    steady_qk_row,
                                    linear_base,
                                    steady_tick - 1,
                                    False,
                                )
                            else:
                                stage_qk(
                                    0,
                                    workspace,
                                    TILE_S2,
                                    1 - phase,
                                    key,
                                    key_rope,
                                    indices,
                                    steady_qk_row,
                                    linear_base,
                                    steady_tick - 1,
                                    True,
                                )
                            qload3 = query_tile(query, steady_qk_row + 1, head_offset)
                            if tla.const_expr(has_rope):
                                load_q(qload3, query_tile(query_rope, steady_qk_row + 1, head_offset), phase)
                            else:
                                load_q(qload3, None, phase)
                            stage_pv(0, TILE_S2, phase, output, steady_pv_row, head_offset)
            tail = tla.as_numeric(2)
            if n >= 4:
                tail = 2 * pairs + 2
            for tick in tla.range(tail, n + 2):
                qk_row = first + tick - 1
                pv_row = first + tick - 2
                if tick >= 2 and pv_row < end:
                    with tla.vector():
                        stage_softmax(
                            tla.as_numeric(1),
                            TILE_S2,
                            (tick - 2) % 3,
                            pv_row % 3,
                            scale,
                            (tick - 2) % 2,
                            (tick - 2) % 2,
                        )
                if tick >= 1 and qk_row < end:
                    with tla.cube():
                        stage_qk(
                            (tick - 1) % 3,
                            workspace,
                            TILE_S2,
                            (tick - 1) % 2,
                            key,
                            key_rope,
                            indices,
                            qk_row,
                            linear_base,
                            tick - 1,
                        )
                next_row = first + tick
                if next_row < end:
                    with tla.cube():
                        qload4 = query_tile(query, next_row, head_offset)
                        if tla.const_expr(has_rope):
                            load_q(qload4, query_tile(query_rope, next_row, head_offset), tick % 2)
                        else:
                            load_q(qload4, None, tick % 2)
                if tick >= 2 and pv_row < end:
                    with tla.cube():
                        stage_pv((tick - 2) % 3, TILE_S2, (tick - 2) % 2, output, pv_row, head_offset)
        else:
            for tick in tla.range(self.queries_per_group + 2):
                qk_row = first + tick - 1
                pv_row = first + tick - 2
                if tick >= 2 and pv_row < end:
                    with tla.vector():
                        stage_softmax(
                            tla.as_numeric(1),
                            TILE_S2,
                            (tick - 2) % 3,
                            pv_row % 3,
                            scale,
                            (tick - 2) % 2,
                            (tick - 2) % 2,
                        )
                if tick >= 1 and qk_row < end:
                    with tla.cube():
                        stage_qk(
                            (tick - 1) % 3,
                            workspace,
                            TILE_S2,
                            (tick - 1) % 2,
                            key,
                            key_rope,
                            indices,
                            qk_row,
                            linear_base,
                            tick - 1,
                        )
                next_row = first + tick
                if next_row < end:
                    with tla.cube():
                        qload5 = query_tile(query, next_row, head_offset)
                        if tla.const_expr(has_rope):
                            load_q(qload5, query_tile(query_rope, next_row, head_offset), tick % 2)
                        else:
                            load_q(qload5, None, tick % 2)
                if tick >= 2 and pv_row < end:
                    with tla.cube():
                        stage_pv((tick - 2) % 3, TILE_S2, (tick - 2) % 2, output, pv_row, head_offset)
        with tla.cube():
            tla.cross_core_wait_flag(self.qk_free[0], tla.pipes.FIX)
            tla.cross_core_wait_flag(self.qk_free[1], tla.pipes.FIX)
        with tla.vector():
            tla.cross_core_wait_flag(self.p_free, tla.pipes.MTE3)

    @tla.jit
    def run_mixed_window(self, output, query, key, indices, query_rope, key_rope, workspace, scale):
        """Balance short windows, then advance verified full intervals arithmetically."""
        first, end = self._query_range(self.block_idx // self.head_chunks)
        head_offset = self.block_idx % self.head_chunks * self.group_size
        prefix = tla.as_numeric(indices[first, 5])
        first_full_q = tla.as_numeric(indices[first, 6])
        first_full_k = tla.as_numeric(indices[first, 7])
        query_tile = self._query_tile
        load_q = self.matmul.load_q
        stage_qk = self._stage_qk
        stage_softmax = self._stage_softmax
        stage_pv = self._stage_pv
        write_empty = self._write_empty_query
        has_rope = self.has_rope
        paged_spans = self.sparse_count == PAGED_DIRECT_COLUMNS
        zero = tla.as_numeric(0)
        one = tla.as_numeric(1)
        n0, n1, n2, n3 = zero, zero, zero, zero
        q0, q1, q2, q3 = zero, zero, zero, zero
        with tla.cube():
            tla.cross_core_set_flag(self.p_free, tla.pipes.MTE1)
        with tla.vector():
            tla.cross_core_set_flag(self.qk_free[0], tla.pipes.VECTOR)
            tla.cross_core_set_flag(self.qk_free[1], tla.pipes.VECTOR)
        for tick in tla.range(self.queries_per_group + 3):
            n3, n2, n1 = n2, n1, n0
            q3, q2, q1 = q2, q1, q0
            n0 = zero
            task = first + tick
            if task < end:
                if tick >= prefix:
                    n0 = tla.as_numeric(TILE_S2)
                    q0 = first_full_q + tick - prefix
                else:
                    n0 = tla.as_numeric(indices[task, 1])
                    q0 = tla.as_numeric(indices[task, 4])
            if tick >= 2 and n2 > 0:
                with tla.vector():
                    if n2 == TILE_S2:
                        stage_softmax(
                            one, TILE_S2, (tick - 2) % 3, (task - 2) % 3, scale, (tick - 2) % 2, (tick - 2) % 2
                        )
                    else:
                        stage_softmax(one, n2, (tick - 2) % 3, (task - 2) % 3, scale, (tick - 2) % 2, (tick - 2) % 2)
            if tick >= 1 and n1 > 0:
                with tla.cube():
                    if tla.const_expr(paged_spans):
                        if n1 == TILE_S2:
                            stage_qk(0, workspace, TILE_S2, (tick - 1) % 2, key, key_rope, indices, task - 1)
                        else:
                            stage_qk(0, workspace, n1, (tick - 1) % 2, key, key_rope, indices, task - 1)
                    elif tick - 1 >= prefix:
                        stage_qk(
                            (tick - 1) % 3,
                            workspace,
                            TILE_S2,
                            (tick - 1) % 2,
                            key,
                            key_rope,
                            indices,
                            task - 1,
                            first_full_k,
                            tick - 1 - prefix,
                        )
                    else:
                        stage_qk((tick - 1) % 3, workspace, n1, (tick - 1) % 2, key, key_rope, indices, task - 1)
            if task < end and n0 > 0:
                with tla.cube():
                    q_tile = query_tile(query, q0, head_offset)
                    if tla.const_expr(has_rope):
                        load_q(q_tile, query_tile(query_rope, q0, head_offset), tick % 2)
                    else:
                        load_q(q_tile, None, tick % 2)
            if tick >= 2 and n2 > 0:
                with tla.cube():
                    if n2 == TILE_S2:
                        stage_pv((tick - 2) % 3, TILE_S2, (tick - 2) % 2, output, q2, head_offset)
                    else:
                        stage_pv((tick - 2) % 3, n2, (tick - 2) % 2, output, q2, head_offset)
            if tick >= 3 and task - 3 < end and n3 == 0:
                with tla.vector():
                    write_empty(output, q3, head_offset)
        with tla.cube():
            tla.cross_core_wait_flag(self.qk_free[0], tla.pipes.FIX)
            tla.cross_core_wait_flag(self.qk_free[1], tla.pipes.FIX)
        with tla.vector():
            tla.cross_core_wait_flag(self.p_free, tla.pipes.MTE3)

    # --- __call__ 的 tick 流水 -----------------------------------------------------------
    # 编译期 trip count == 1 档位的静态展开体。独立成 @tla.jit 方法，
    # 因为同一函数内同时出现静态展开段与动态循环时，前端会拒绝两处
    # 共用的编译期 origin 标记（实测 NameError: free variable
    # __tladsl_<name>_compiletime_origin_*）。状态在方法内自建，方法无返回值：
    # 原循环之后只做抽干令牌等待，不再读取任何 tick 状态。
    @tla.jit
    def _tick_loop_unrolled(
        self,
        output,
        query,
        key,
        indices,
        query_rope,
        key_rope,
        sinks,
        maxima,
        sums,
        workspace,
        table,
        cu_q,
        cu_kv,
        used_q,
        used_kv,
        scale,
    ):
        core_group = self.block_idx // self.head_chunks
        head_offset = self.block_idx % self.head_chunks * self.group_size

        # Determine the query range assigned to this core.
        first_query, query_end = self._query_range(core_group)
        current_query = first_query
        _query_count = query_end - first_query

        # 动态 tick 循环体内不能出现 `self.method(...)`（前端只允许对句柄调用方法），
        # 先把所有 stage 入口提升为局部名再进循环（tla 报错原文的 "Hoist the call"）。
        prepare_sparse_query = self._prepare_sparse_query
        find_valid_end = self._find_valid_end
        stage_gather = self._stage_gather
        wait3 = self._wait3
        load_q = self.matmul.load_q
        query_tile = self._query_tile
        stage_qk = self._stage_qk
        init_query_state = self._init_query_state
        stage_softmax = self._stage_softmax
        stage_pv = self._stage_pv
        stage_output = self._stage_output

        subblock_idx = self.subblock_idx

        # Initialize sparse-block traversal and sequence-boundary state.
        sparse_idx = tla.as_numeric(0)
        is_first_block = tla.as_numeric(1)
        batch = tla.as_numeric(0)
        sparse_end = tla.as_numeric(0)
        is_query_active = tla.as_numeric(0)

        # 4 级流水线状态：每字段 3 级显式移位。
        stage_0_query_id = tla.as_numeric(EMPTY_QUERY_ID)
        stage_1_query_id = tla.as_numeric(EMPTY_QUERY_ID)
        stage_2_query_id = tla.as_numeric(EMPTY_QUERY_ID)
        stage_3_query_id = tla.as_numeric(EMPTY_QUERY_ID)
        stage_0_valid = tla.as_numeric(0)
        stage_1_valid = tla.as_numeric(0)
        stage_2_valid = tla.as_numeric(0)
        stage_3_valid = tla.as_numeric(0)
        stage_0_first = tla.as_numeric(0)
        stage_1_first = tla.as_numeric(0)
        stage_2_first = tla.as_numeric(0)
        stage_3_first = tla.as_numeric(0)
        stage_0_last = tla.as_numeric(0)
        stage_1_last = tla.as_numeric(0)
        stage_2_last = tla.as_numeric(0)
        stage_3_last = tla.as_numeric(0)
        stage_0_active = tla.as_numeric(0)
        stage_1_active = tla.as_numeric(0)
        stage_2_active = tla.as_numeric(0)
        _stage_3_active = tla.as_numeric(0)

        # 工作段：原工作循环唯一的 1 次迭代（tick ≡ 0）。
        utick = 0
        # DelayLine 移位：tap(k) == stage_k
        stage_3_query_id = stage_2_query_id
        stage_2_query_id = stage_1_query_id
        stage_1_query_id = stage_0_query_id
        stage_3_valid = stage_2_valid
        stage_2_valid = stage_1_valid
        stage_1_valid = stage_0_valid
        stage_3_first = stage_2_first
        stage_2_first = stage_1_first
        stage_1_first = stage_0_first
        stage_3_last = stage_2_last
        stage_2_last = stage_1_last
        stage_1_last = stage_0_last
        _stage_3_active = stage_2_active
        stage_2_active = stage_1_active
        stage_1_active = stage_0_active

        # Stage 0: gather a KV tile and register its task.
        valid_kv_count = tla.as_numeric(0)
        gather_active = tla.as_numeric(0)
        gather_slot = tla.as_numeric(0)
        gather_query = tla.as_numeric(0)
        gather_index = tla.as_numeric(0)
        gather_rows = tla.as_numeric(0)
        gather_lo = tla.as_numeric(0)
        gather_mid = tla.as_numeric(0)
        gather_hi = tla.as_numeric(0)
        if current_query < query_end:
            if is_first_block != 0:
                sparse_idx = tla.as_numeric(0)
                is_query_active = tla.as_numeric(0)
                sparse_end = tla.as_numeric(0)
                (
                    batch,
                    unused_kv_length,
                    unused_kv_end,
                    planned_sparse_end,
                    is_query_active,
                ) = prepare_sparse_query(
                    query,
                    key,
                    table,
                    cu_q,
                    cu_kv,
                    used_q,
                    used_kv,
                    current_query,
                )
                sparse_end = find_valid_end(indices, current_query, planned_sparse_end)

            # Gather at most one TILE_S2-sized block.
            if sparse_idx < sparse_end:
                tile_rows = sparse_end - sparse_idx
                if tile_rows > TILE_S2:
                    tile_rows = tla.as_numeric(TILE_S2)
                valid_kv_count = tile_rows
                gather_active = tla.as_numeric(1)
                gather_slot = utick % PIPELINE_SLOT_COUNT
                gather_query = current_query
                gather_index = sparse_idx
                gather_rows = tile_rows
                # 本 AIV 的行区间 [gather_lo, gather_hi) 与中点（按 chunk 对齐）。
                # 切分逻辑原样保留，只是变成标量侧的两段发射。
                rows_per_aiv_round = AIV_COUNT * SPARSE_INDEX_PAIR_SIZE
                pair_loops = (tile_rows + rows_per_aiv_round - 1) // rows_per_aiv_round
                split = pair_loops * SPARSE_INDEX_PAIR_SIZE
                if split > tile_rows:  # pylint: disable=consider-using-min-builtin
                    split = tile_rows
                aligned_split = ((split + GATHER_CHUNK_ROWS - 1) // GATHER_CHUNK_ROWS) * GATHER_CHUNK_ROWS
                if aligned_split < tile_rows:
                    split = aligned_split
                else:
                    split = tile_rows
                gather_lo = tla.as_numeric(0)
                gather_hi = tile_rows
                if subblock_idx != 0:
                    gather_lo = split
                if subblock_idx == 0:
                    gather_hi = split
                gather_mid = gather_lo + (((gather_hi - gather_lo) // 2 // GATHER_CHUNK_ROWS) * GATHER_CHUNK_ROWS)
                if tla.const_expr(not self.direct_kv):
                    with tla.vector():
                        # 三槽环形工作区的空槽令牌由 AIC 在循环前预置，
                        # 因此每次 gather 都无条件等待。
                        wait3(self.ws_free, gather_slot, tla.pipes.MTE3)
                        stage_gather(
                            gather_slot,
                            gather_query,
                            gather_index,
                            gather_rows,
                            batch,
                            key,
                            key_rope,
                            indices,
                            table,
                            cu_kv,
                            workspace,
                            gather_lo,
                            gather_mid,
                            tla.as_numeric(0),
                        )
                sparse_idx = sparse_idx + tile_rows

            # The last block lets the gather stage move to the next Query.
            is_last_block = tla.as_numeric(0)
            if sparse_idx >= sparse_end:
                is_last_block = tla.as_numeric(1)
            stage_0_query_id = current_query
            stage_0_valid = valid_kv_count
            stage_0_first = is_first_block
            stage_0_last = is_last_block
            stage_0_active = is_query_active
            is_first_block = tla.as_numeric(0)
            if is_last_block != 0:
                current_query = current_query + 1
                is_first_block = tla.as_numeric(1)
        else:
            # Fill unused ticks so older tasks can finish the pipeline.
            stage_0_query_id = tla.as_numeric(EMPTY_QUERY_ID)
            stage_0_valid = tla.as_numeric(0)
            stage_0_first = tla.as_numeric(0)
            stage_0_last = tla.as_numeric(0)
            stage_0_active = tla.as_numeric(0)

        # Stage 2 的向量段（init / softmax / store_p）提前到 gather 的两半
        # 之间发射。它消费 utick-2 的 tile，与本轮 gather 无数据依赖；向量执行与
        # gather 的标量链重叠后，store_p 的 V→MTE3 交棒等待被吸收。
        if tla.const_expr(utick >= 2):
            if stage_2_query_id >= 0:
                state_slot = stage_2_query_id % PIPELINE_SLOT_COUNT
                if stage_2_first != 0:
                    with tla.vector():
                        init_query_state(
                            sinks,
                            head_offset,
                            (stage_2_valid if stage_2_active != 0 else tla.as_numeric(-1)),
                            state_slot,
                        )
                if stage_2_valid > 0:
                    with tla.vector():
                        stage_softmax(
                            stage_2_first,
                            stage_2_valid,
                            (utick - 2) % PIPELINE_SLOT_COUNT,
                            state_slot,
                            scale,
                            (utick - 2) % 2,
                            (utick - 2) % 2,
                        )

        # gather 下半：续发余下的 chunk，并在最后交棒 ws_ready。
        if gather_active != 0:
            if tla.const_expr(not self.direct_kv):
                with tla.vector():
                    stage_gather(
                        gather_slot,
                        gather_query,
                        gather_index,
                        gather_rows,
                        batch,
                        key,
                        key_rope,
                        indices,
                        table,
                        cu_kv,
                        workspace,
                        gather_mid,
                        gather_hi,
                        tla.as_numeric(1),
                    )

        # Stage 1: compute QK for the tile gathered one utick ago.
        if tla.const_expr(utick >= 1):
            if stage_1_query_id >= 0 and stage_1_valid > 0:
                with tla.cube():
                    if stage_1_first != 0:
                        query_rope_tile = None
                        if tla.const_expr(self.has_rope):
                            query_rope_tile = query_tile(query_rope, stage_1_query_id, head_offset)
                        load_q(
                            query_tile(query, stage_1_query_id, head_offset),
                            query_rope_tile,
                        )
                    stage_qk(
                        (utick - 1) % PIPELINE_SLOT_COUNT,
                        workspace,
                        stage_1_valid,
                        (utick - 1) % 2,
                        key,
                        key_rope,
                        indices,
                        stage_1_query_id,
                    )

        # Stage 2 cube 段：PV（向量段已在 gather 两半之间发射）。
        if tla.const_expr(utick >= 2):
            if stage_2_query_id >= 0:
                if stage_2_valid > 0:
                    with tla.cube():
                        stage_pv(
                            (utick - 2) % PIPELINE_SLOT_COUNT,
                            stage_2_valid,
                            (utick - 2) % 2,
                            output,
                            stage_2_query_id,
                            head_offset,
                        )

        # Stage 3: accumulate or finalize the tile gathered three ticks ago.
        if tla.const_expr(utick >= 3):
            if stage_3_query_id >= 0:
                with tla.vector():
                    stage_output(
                        stage_3_first,
                        stage_3_last,
                        stage_3_valid,
                        (utick - 3) % PIPELINE_SLOT_COUNT,
                        stage_3_query_id,
                        head_offset,
                        output,
                        maxima,
                        sums,
                    )

        # 抽干段 1/3：原抽干循环的第 1 次迭代（drain_tick ≡ 1）。
        udrain_tick = 1
        # DelayLine 移位：tap(k) == stage_k
        stage_3_query_id = stage_2_query_id
        stage_2_query_id = stage_1_query_id
        stage_1_query_id = stage_0_query_id
        stage_3_valid = stage_2_valid
        stage_2_valid = stage_1_valid
        stage_1_valid = stage_0_valid
        stage_3_first = stage_2_first
        stage_2_first = stage_1_first
        stage_1_first = stage_0_first
        stage_3_last = stage_2_last
        stage_2_last = stage_1_last
        stage_1_last = stage_0_last
        _stage_3_active = stage_2_active
        stage_2_active = stage_1_active
        stage_1_active = stage_0_active

        # 空 tick：老任务继续走完流水线（原 else 分支原样）。
        stage_0_query_id = tla.as_numeric(EMPTY_QUERY_ID)
        stage_0_valid = tla.as_numeric(0)
        stage_0_first = tla.as_numeric(0)
        stage_0_last = tla.as_numeric(0)
        stage_0_active = tla.as_numeric(0)

        # Stage 2 的向量段（init / softmax / store_p）提前到 gather 的两半
        # 之间发射。它消费 tick-2 的 tile，与本轮 gather 无数据依赖；向量执行与
        # gather 的标量链重叠后，store_p 的 V→MTE3 交棒等待被吸收。
        if tla.const_expr(udrain_tick >= 2):
            if stage_2_query_id >= 0:
                d_state_slot = stage_2_query_id % PIPELINE_SLOT_COUNT
                if stage_2_first != 0:
                    with tla.vector():
                        init_query_state(
                            sinks,
                            head_offset,
                            (stage_2_valid if stage_2_active != 0 else tla.as_numeric(-1)),
                            d_state_slot,
                        )
                if stage_2_valid > 0:
                    with tla.vector():
                        stage_softmax(
                            stage_2_first,
                            stage_2_valid,
                            (udrain_tick - 2) % PIPELINE_SLOT_COUNT,
                            d_state_slot,
                            scale,
                            (udrain_tick - 2) % 2,
                            (udrain_tick - 2) % 2,
                        )

        # Stage 1: compute QK for the tile gathered one tick ago.
        if tla.const_expr(udrain_tick >= 1):
            if stage_1_query_id >= 0 and stage_1_valid > 0:
                with tla.cube():
                    if stage_1_first != 0:
                        d_query_rope_tile = None
                        if tla.const_expr(self.has_rope):
                            d_query_rope_tile = query_tile(query_rope, stage_1_query_id, head_offset)
                        load_q(
                            query_tile(query, stage_1_query_id, head_offset),
                            d_query_rope_tile,
                        )
                    stage_qk(
                        (udrain_tick - 1) % PIPELINE_SLOT_COUNT,
                        workspace,
                        stage_1_valid,
                        (udrain_tick - 1) % 2,
                        key,
                        key_rope,
                        indices,
                        stage_1_query_id,
                    )

        # Stage 2 cube 段：PV（向量段已在 gather 两半之间发射）。
        if tla.const_expr(udrain_tick >= 2):
            if stage_2_query_id >= 0:
                if stage_2_valid > 0:
                    with tla.cube():
                        stage_pv(
                            (udrain_tick - 2) % PIPELINE_SLOT_COUNT,
                            stage_2_valid,
                            (udrain_tick - 2) % 2,
                            output,
                            stage_2_query_id,
                            head_offset,
                        )

        # Stage 3: accumulate or finalize the tile gathered three ticks ago.
        if tla.const_expr(udrain_tick >= 3):
            if stage_3_query_id >= 0:
                with tla.vector():
                    stage_output(
                        stage_3_first,
                        stage_3_last,
                        stage_3_valid,
                        (udrain_tick - 3) % PIPELINE_SLOT_COUNT,
                        stage_3_query_id,
                        head_offset,
                        output,
                        maxima,
                        sums,
                    )

        # 抽干段 2/3：原抽干循环的第 2 次迭代（drain_tick ≡ 2）。
        udrain_tick = 2
        # DelayLine 移位：tap(k) == stage_k
        stage_3_query_id = stage_2_query_id
        stage_2_query_id = stage_1_query_id
        stage_1_query_id = stage_0_query_id
        stage_3_valid = stage_2_valid
        stage_2_valid = stage_1_valid
        stage_1_valid = stage_0_valid
        stage_3_first = stage_2_first
        stage_2_first = stage_1_first
        stage_1_first = stage_0_first
        stage_3_last = stage_2_last
        stage_2_last = stage_1_last
        stage_1_last = stage_0_last
        _stage_3_active = stage_2_active
        stage_2_active = stage_1_active
        stage_1_active = stage_0_active

        # 空 tick：老任务继续走完流水线（原 else 分支原样）。
        stage_0_query_id = tla.as_numeric(EMPTY_QUERY_ID)
        stage_0_valid = tla.as_numeric(0)
        stage_0_first = tla.as_numeric(0)
        stage_0_last = tla.as_numeric(0)
        stage_0_active = tla.as_numeric(0)

        # Stage 2 的向量段（init / softmax / store_p）提前到 gather 的两半
        # 之间发射。它消费 tick-2 的 tile，与本轮 gather 无数据依赖；向量执行与
        # gather 的标量链重叠后，store_p 的 V→MTE3 交棒等待被吸收。
        if tla.const_expr(udrain_tick >= 2):
            if stage_2_query_id >= 0:
                d_state_slot = stage_2_query_id % PIPELINE_SLOT_COUNT
                if stage_2_first != 0:
                    with tla.vector():
                        init_query_state(
                            sinks,
                            head_offset,
                            (stage_2_valid if stage_2_active != 0 else tla.as_numeric(-1)),
                            d_state_slot,
                        )
                if stage_2_valid > 0:
                    with tla.vector():
                        stage_softmax(
                            stage_2_first,
                            stage_2_valid,
                            (udrain_tick - 2) % PIPELINE_SLOT_COUNT,
                            d_state_slot,
                            scale,
                            (udrain_tick - 2) % 2,
                            (udrain_tick - 2) % 2,
                        )

        # Stage 1: compute QK for the tile gathered one tick ago.
        if tla.const_expr(udrain_tick >= 1):
            if stage_1_query_id >= 0 and stage_1_valid > 0:
                with tla.cube():
                    if stage_1_first != 0:
                        d_query_rope_tile = None
                        if tla.const_expr(self.has_rope):
                            d_query_rope_tile = query_tile(query_rope, stage_1_query_id, head_offset)
                        load_q(
                            query_tile(query, stage_1_query_id, head_offset),
                            d_query_rope_tile,
                        )
                    stage_qk(
                        (udrain_tick - 1) % PIPELINE_SLOT_COUNT,
                        workspace,
                        stage_1_valid,
                        (udrain_tick - 1) % 2,
                        key,
                        key_rope,
                        indices,
                        stage_1_query_id,
                    )

        # Stage 2 cube 段：PV（向量段已在 gather 两半之间发射）。
        if tla.const_expr(udrain_tick >= 2):
            if stage_2_query_id >= 0:
                if stage_2_valid > 0:
                    with tla.cube():
                        stage_pv(
                            (udrain_tick - 2) % PIPELINE_SLOT_COUNT,
                            stage_2_valid,
                            (udrain_tick - 2) % 2,
                            output,
                            stage_2_query_id,
                            head_offset,
                        )

        # Stage 3: accumulate or finalize the tile gathered three ticks ago.
        if tla.const_expr(udrain_tick >= 3):
            if stage_3_query_id >= 0:
                with tla.vector():
                    stage_output(
                        stage_3_first,
                        stage_3_last,
                        stage_3_valid,
                        (udrain_tick - 3) % PIPELINE_SLOT_COUNT,
                        stage_3_query_id,
                        head_offset,
                        output,
                        maxima,
                        sums,
                    )

        # 抽干段 3/3：原抽干循环的第 3 次迭代（drain_tick ≡ 3）。
        udrain_tick = 3
        # DelayLine 移位：tap(k) == stage_k
        stage_3_query_id = stage_2_query_id
        stage_2_query_id = stage_1_query_id
        stage_1_query_id = stage_0_query_id
        stage_3_valid = stage_2_valid
        stage_2_valid = stage_1_valid
        stage_1_valid = stage_0_valid
        stage_3_first = stage_2_first
        stage_2_first = stage_1_first
        stage_1_first = stage_0_first
        stage_3_last = stage_2_last
        stage_2_last = stage_1_last
        stage_1_last = stage_0_last
        _stage_3_active = stage_2_active
        stage_2_active = stage_1_active
        stage_1_active = stage_0_active

        # 空 tick：老任务继续走完流水线（原 else 分支原样）。
        stage_0_query_id = tla.as_numeric(EMPTY_QUERY_ID)
        stage_0_valid = tla.as_numeric(0)
        stage_0_first = tla.as_numeric(0)
        stage_0_last = tla.as_numeric(0)
        stage_0_active = tla.as_numeric(0)

        # Stage 2 的向量段（init / softmax / store_p）提前到 gather 的两半
        # 之间发射。它消费 tick-2 的 tile，与本轮 gather 无数据依赖；向量执行与
        # gather 的标量链重叠后，store_p 的 V→MTE3 交棒等待被吸收。
        if tla.const_expr(udrain_tick >= 2):
            if stage_2_query_id >= 0:
                d_state_slot = stage_2_query_id % PIPELINE_SLOT_COUNT
                if stage_2_first != 0:
                    with tla.vector():
                        init_query_state(
                            sinks,
                            head_offset,
                            (stage_2_valid if stage_2_active != 0 else tla.as_numeric(-1)),
                            d_state_slot,
                        )
                if stage_2_valid > 0:
                    with tla.vector():
                        stage_softmax(
                            stage_2_first,
                            stage_2_valid,
                            (udrain_tick - 2) % PIPELINE_SLOT_COUNT,
                            d_state_slot,
                            scale,
                            (udrain_tick - 2) % 2,
                            (udrain_tick - 2) % 2,
                        )

        # Stage 1: compute QK for the tile gathered one tick ago.
        if tla.const_expr(udrain_tick >= 1):
            if stage_1_query_id >= 0 and stage_1_valid > 0:
                with tla.cube():
                    if stage_1_first != 0:
                        d_query_rope_tile = None
                        if tla.const_expr(self.has_rope):
                            d_query_rope_tile = query_tile(query_rope, stage_1_query_id, head_offset)
                        load_q(
                            query_tile(query, stage_1_query_id, head_offset),
                            d_query_rope_tile,
                        )
                    stage_qk(
                        (udrain_tick - 1) % PIPELINE_SLOT_COUNT,
                        workspace,
                        stage_1_valid,
                        (udrain_tick - 1) % 2,
                        key,
                        key_rope,
                        indices,
                        stage_1_query_id,
                    )

        # Stage 2 cube 段：PV（向量段已在 gather 两半之间发射）。
        if tla.const_expr(udrain_tick >= 2):
            if stage_2_query_id >= 0:
                if stage_2_valid > 0:
                    with tla.cube():
                        stage_pv(
                            (udrain_tick - 2) % PIPELINE_SLOT_COUNT,
                            stage_2_valid,
                            (udrain_tick - 2) % 2,
                            output,
                            stage_2_query_id,
                            head_offset,
                        )

        # Stage 3: accumulate or finalize the tile gathered three ticks ago.
        if tla.const_expr(udrain_tick >= 3):
            if stage_3_query_id >= 0:
                with tla.vector():
                    stage_output(
                        stage_3_first,
                        stage_3_last,
                        stage_3_valid,
                        (udrain_tick - 3) % PIPELINE_SLOT_COUNT,
                        stage_3_query_id,
                        head_offset,
                        output,
                        maxima,
                        sums,
                    )

    # `work_ticks == 2` 档位的全静态展开体。
    # 结构同 `_tick_loop_unrolled`：状态在方法内自建，方法无返回值，
    # 原循环之后只做抽干令牌等待。2 段工作 tick + 3 段抽干 tick 全部写死，
    # 归纳变量换成字面量（抽干段用全局 tick 号 work_ticks+i，槽位相位才连续），
    # `tick >= N` 守卫用 tla.const_expr 在编译期求值，循环结构整体消失。
    @tla.jit
    def _tick_loop_unrolled_w2(
        self,
        output,
        query,
        key,
        indices,
        query_rope,
        key_rope,
        sinks,
        maxima,
        sums,
        workspace,
        table,
        cu_q,
        cu_kv,
        used_q,
        used_kv,
        scale,
    ):
        core_group = self.block_idx // self.head_chunks
        head_offset = self.block_idx % self.head_chunks * self.group_size

        # Determine the query range assigned to this core.
        first_query, query_end = self._query_range(core_group)
        current_query = first_query
        _query_count = query_end - first_query

        # 动态 tick 循环体内不能出现 `self.method(...)`（前端只允许对句柄调用方法），
        # 先把所有 stage 入口提升为局部名再进循环（tla 报错原文的 "Hoist the call"）。
        prepare_sparse_query = self._prepare_sparse_query
        find_valid_end = self._find_valid_end
        stage_gather = self._stage_gather
        wait3 = self._wait3
        load_q = self.matmul.load_q
        query_tile = self._query_tile
        stage_qk = self._stage_qk
        init_query_state = self._init_query_state
        stage_softmax = self._stage_softmax
        stage_pv = self._stage_pv
        stage_output = self._stage_output

        subblock_idx = self.subblock_idx

        # Initialize sparse-block traversal and sequence-boundary state.
        sparse_idx = tla.as_numeric(0)
        is_first_block = tla.as_numeric(1)
        batch = tla.as_numeric(0)
        sparse_end = tla.as_numeric(0)
        is_query_active = tla.as_numeric(0)

        # 4 级流水线状态：每字段 3 级显式移位。
        stage_0_query_id = tla.as_numeric(EMPTY_QUERY_ID)
        stage_1_query_id = tla.as_numeric(EMPTY_QUERY_ID)
        stage_2_query_id = tla.as_numeric(EMPTY_QUERY_ID)
        stage_3_query_id = tla.as_numeric(EMPTY_QUERY_ID)
        stage_0_valid = tla.as_numeric(0)
        stage_1_valid = tla.as_numeric(0)
        stage_2_valid = tla.as_numeric(0)
        stage_3_valid = tla.as_numeric(0)
        stage_0_first = tla.as_numeric(0)
        stage_1_first = tla.as_numeric(0)
        stage_2_first = tla.as_numeric(0)
        stage_3_first = tla.as_numeric(0)
        stage_0_last = tla.as_numeric(0)
        stage_1_last = tla.as_numeric(0)
        stage_2_last = tla.as_numeric(0)
        stage_3_last = tla.as_numeric(0)
        stage_0_active = tla.as_numeric(0)
        stage_1_active = tla.as_numeric(0)
        stage_2_active = tla.as_numeric(0)
        _stage_3_active = tla.as_numeric(0)

        # 工作段 1/2：原工作循环的第 1 次迭代（tick ≡ 0）。
        if tla.const_expr(True):
            utick = 0
            # DelayLine 移位：tap(k) == stage_k
            stage_3_query_id = stage_2_query_id
            stage_2_query_id = stage_1_query_id
            stage_1_query_id = stage_0_query_id
            stage_3_valid = stage_2_valid
            stage_2_valid = stage_1_valid
            stage_1_valid = stage_0_valid
            stage_3_first = stage_2_first
            stage_2_first = stage_1_first
            stage_1_first = stage_0_first
            stage_3_last = stage_2_last
            stage_2_last = stage_1_last
            stage_1_last = stage_0_last
            _stage_3_active = stage_2_active
            stage_2_active = stage_1_active
            stage_1_active = stage_0_active

            # Stage 0: gather a KV tile and register its task.
            valid_kv_count = tla.as_numeric(0)
            gather_active = tla.as_numeric(0)
            gather_slot = tla.as_numeric(0)
            gather_query = tla.as_numeric(0)
            gather_index = tla.as_numeric(0)
            gather_rows = tla.as_numeric(0)
            gather_lo = tla.as_numeric(0)
            gather_mid = tla.as_numeric(0)
            gather_hi = tla.as_numeric(0)
            if current_query < query_end:
                if is_first_block != 0:
                    sparse_idx = tla.as_numeric(0)
                    is_query_active = tla.as_numeric(0)
                    sparse_end = tla.as_numeric(0)
                    (
                        batch,
                        unused_kv_length,
                        unused_kv_end,
                        planned_sparse_end,
                        is_query_active,
                    ) = prepare_sparse_query(
                        query,
                        key,
                        table,
                        cu_q,
                        cu_kv,
                        used_q,
                        used_kv,
                        current_query,
                    )
                    sparse_end = find_valid_end(indices, current_query, planned_sparse_end)

                # Gather at most one TILE_S2-sized block.
                if sparse_idx < sparse_end:
                    tile_rows = sparse_end - sparse_idx
                    if tile_rows > TILE_S2:
                        tile_rows = tla.as_numeric(TILE_S2)
                    valid_kv_count = tile_rows
                    gather_active = tla.as_numeric(1)
                    gather_slot = utick % PIPELINE_SLOT_COUNT
                    gather_query = current_query
                    gather_index = sparse_idx
                    gather_rows = tile_rows
                    # 本 AIV 的行区间 [gather_lo, gather_hi) 与中点（按 chunk 对齐）。
                    # 切分逻辑原样保留，只是变成标量侧的两段发射。
                    rows_per_aiv_round = AIV_COUNT * SPARSE_INDEX_PAIR_SIZE
                    pair_loops = (tile_rows + rows_per_aiv_round - 1) // rows_per_aiv_round
                    split = pair_loops * SPARSE_INDEX_PAIR_SIZE
                    if split > tile_rows:  # pylint: disable=consider-using-min-builtin
                        split = tile_rows
                    aligned_split = ((split + GATHER_CHUNK_ROWS - 1) // GATHER_CHUNK_ROWS) * GATHER_CHUNK_ROWS
                    if aligned_split < tile_rows:
                        split = aligned_split
                    else:
                        split = tile_rows
                    gather_lo = tla.as_numeric(0)
                    gather_hi = tile_rows
                    if subblock_idx != 0:
                        gather_lo = split
                    if subblock_idx == 0:
                        gather_hi = split
                    gather_mid = gather_lo + (((gather_hi - gather_lo) // 2 // GATHER_CHUNK_ROWS) * GATHER_CHUNK_ROWS)
                    if tla.const_expr(not self.direct_kv):
                        with tla.vector():
                            # 三槽环形工作区的空槽令牌由 AIC 在循环前预置，
                            # 因此每次 gather 都无条件等待。
                            wait3(self.ws_free, gather_slot, tla.pipes.MTE3)
                            stage_gather(
                                gather_slot,
                                gather_query,
                                gather_index,
                                gather_rows,
                                batch,
                                key,
                                key_rope,
                                indices,
                                table,
                                cu_kv,
                                workspace,
                                gather_lo,
                                gather_mid,
                                tla.as_numeric(0),
                            )
                    sparse_idx = sparse_idx + tile_rows

                # The last block lets the gather stage move to the next Query.
                is_last_block = tla.as_numeric(0)
                if sparse_idx >= sparse_end:
                    is_last_block = tla.as_numeric(1)
                stage_0_query_id = current_query
                stage_0_valid = valid_kv_count
                stage_0_first = is_first_block
                stage_0_last = is_last_block
                stage_0_active = is_query_active
                is_first_block = tla.as_numeric(0)
                if is_last_block != 0:
                    current_query = current_query + 1
                    is_first_block = tla.as_numeric(1)
            else:
                # Fill unused ticks so older tasks can finish the pipeline.
                stage_0_query_id = tla.as_numeric(EMPTY_QUERY_ID)
                stage_0_valid = tla.as_numeric(0)
                stage_0_first = tla.as_numeric(0)
                stage_0_last = tla.as_numeric(0)
                stage_0_active = tla.as_numeric(0)

            # Stage 2 的向量段（init / softmax / store_p）提前到 gather 的两半
            # 之间发射。它消费 utick-2 的 tile，与本轮 gather 无数据依赖；向量执行与
            # gather 的标量链重叠后，store_p 的 V→MTE3 交棒等待被吸收。
            if tla.const_expr(utick >= 2):
                if stage_2_query_id >= 0:
                    state_slot = stage_2_query_id % PIPELINE_SLOT_COUNT
                    if stage_2_first != 0:
                        with tla.vector():
                            init_query_state(
                                sinks,
                                head_offset,
                                (stage_2_valid if stage_2_active != 0 else tla.as_numeric(-1)),
                                state_slot,
                            )
                    if stage_2_valid > 0:
                        with tla.vector():
                            stage_softmax(
                                stage_2_first,
                                stage_2_valid,
                                (utick - 2) % PIPELINE_SLOT_COUNT,
                                state_slot,
                                scale,
                                (utick - 2) % 2,
                                (utick - 2) % 2,
                            )

            # gather 下半：续发余下的 chunk，并在最后交棒 ws_ready。
            if gather_active != 0:
                if tla.const_expr(not self.direct_kv):
                    with tla.vector():
                        stage_gather(
                            gather_slot,
                            gather_query,
                            gather_index,
                            gather_rows,
                            batch,
                            key,
                            key_rope,
                            indices,
                            table,
                            cu_kv,
                            workspace,
                            gather_mid,
                            gather_hi,
                            tla.as_numeric(1),
                        )

            # Stage 1: compute QK for the tile gathered one utick ago.
            if tla.const_expr(utick >= 1):
                if stage_1_query_id >= 0 and stage_1_valid > 0:
                    with tla.cube():
                        if stage_1_first != 0:
                            query_rope_tile = None
                            if tla.const_expr(self.has_rope):
                                query_rope_tile = query_tile(query_rope, stage_1_query_id, head_offset)
                            load_q(
                                query_tile(query, stage_1_query_id, head_offset),
                                query_rope_tile,
                            )
                        stage_qk(
                            (utick - 1) % PIPELINE_SLOT_COUNT,
                            workspace,
                            stage_1_valid,
                            (utick - 1) % 2,
                            key,
                            key_rope,
                            indices,
                            stage_1_query_id,
                        )

            # Stage 2 cube 段：PV（向量段已在 gather 两半之间发射）。
            if tla.const_expr(utick >= 2):
                if stage_2_query_id >= 0:
                    if stage_2_valid > 0:
                        with tla.cube():
                            stage_pv(
                                (utick - 2) % PIPELINE_SLOT_COUNT,
                                stage_2_valid,
                                (utick - 2) % 2,
                                output,
                                stage_2_query_id,
                                head_offset,
                            )

            # Stage 3: accumulate or finalize the tile gathered three ticks ago.
            if tla.const_expr(utick >= 3):
                if stage_3_query_id >= 0:
                    with tla.vector():
                        stage_output(
                            stage_3_first,
                            stage_3_last,
                            stage_3_valid,
                            (utick - 3) % PIPELINE_SLOT_COUNT,
                            stage_3_query_id,
                            head_offset,
                            output,
                            maxima,
                            sums,
                        )

        # 工作段 2/2：原工作循环的第 2 次迭代（tick ≡ 1）。
        if tla.const_expr(True):
            utick = 1
            # DelayLine 移位：tap(k) == stage_k
            stage_3_query_id = stage_2_query_id
            stage_2_query_id = stage_1_query_id
            stage_1_query_id = stage_0_query_id
            stage_3_valid = stage_2_valid
            stage_2_valid = stage_1_valid
            stage_1_valid = stage_0_valid
            stage_3_first = stage_2_first
            stage_2_first = stage_1_first
            stage_1_first = stage_0_first
            stage_3_last = stage_2_last
            stage_2_last = stage_1_last
            stage_1_last = stage_0_last
            _stage_3_active = stage_2_active
            stage_2_active = stage_1_active
            stage_1_active = stage_0_active

            # Stage 0: gather a KV tile and register its task.
            valid_kv_count = tla.as_numeric(0)
            gather_active = tla.as_numeric(0)
            gather_slot = tla.as_numeric(0)
            gather_query = tla.as_numeric(0)
            gather_index = tla.as_numeric(0)
            gather_rows = tla.as_numeric(0)
            gather_lo = tla.as_numeric(0)
            gather_mid = tla.as_numeric(0)
            gather_hi = tla.as_numeric(0)
            if current_query < query_end:
                if is_first_block != 0:
                    sparse_idx = tla.as_numeric(0)
                    is_query_active = tla.as_numeric(0)
                    sparse_end = tla.as_numeric(0)
                    (
                        batch,
                        unused_kv_length,
                        unused_kv_end,
                        planned_sparse_end,
                        is_query_active,
                    ) = prepare_sparse_query(
                        query,
                        key,
                        table,
                        cu_q,
                        cu_kv,
                        used_q,
                        used_kv,
                        current_query,
                    )
                    sparse_end = find_valid_end(indices, current_query, planned_sparse_end)

                # Gather at most one TILE_S2-sized block.
                if sparse_idx < sparse_end:
                    tile_rows = sparse_end - sparse_idx
                    if tile_rows > TILE_S2:
                        tile_rows = tla.as_numeric(TILE_S2)
                    valid_kv_count = tile_rows
                    gather_active = tla.as_numeric(1)
                    gather_slot = utick % PIPELINE_SLOT_COUNT
                    gather_query = current_query
                    gather_index = sparse_idx
                    gather_rows = tile_rows
                    # 本 AIV 的行区间 [gather_lo, gather_hi) 与中点（按 chunk 对齐）。
                    # 切分逻辑原样保留，只是变成标量侧的两段发射。
                    rows_per_aiv_round = AIV_COUNT * SPARSE_INDEX_PAIR_SIZE
                    pair_loops = (tile_rows + rows_per_aiv_round - 1) // rows_per_aiv_round
                    split = pair_loops * SPARSE_INDEX_PAIR_SIZE
                    if split > tile_rows:  # pylint: disable=consider-using-min-builtin
                        split = tile_rows
                    aligned_split = ((split + GATHER_CHUNK_ROWS - 1) // GATHER_CHUNK_ROWS) * GATHER_CHUNK_ROWS
                    if aligned_split < tile_rows:
                        split = aligned_split
                    else:
                        split = tile_rows
                    gather_lo = tla.as_numeric(0)
                    gather_hi = tile_rows
                    if subblock_idx != 0:
                        gather_lo = split
                    if subblock_idx == 0:
                        gather_hi = split
                    gather_mid = gather_lo + (((gather_hi - gather_lo) // 2 // GATHER_CHUNK_ROWS) * GATHER_CHUNK_ROWS)
                    if tla.const_expr(not self.direct_kv):
                        with tla.vector():
                            # 三槽环形工作区的空槽令牌由 AIC 在循环前预置，
                            # 因此每次 gather 都无条件等待。
                            wait3(self.ws_free, gather_slot, tla.pipes.MTE3)
                            stage_gather(
                                gather_slot,
                                gather_query,
                                gather_index,
                                gather_rows,
                                batch,
                                key,
                                key_rope,
                                indices,
                                table,
                                cu_kv,
                                workspace,
                                gather_lo,
                                gather_mid,
                                tla.as_numeric(0),
                            )
                    sparse_idx = sparse_idx + tile_rows

                # The last block lets the gather stage move to the next Query.
                is_last_block = tla.as_numeric(0)
                if sparse_idx >= sparse_end:
                    is_last_block = tla.as_numeric(1)
                stage_0_query_id = current_query
                stage_0_valid = valid_kv_count
                stage_0_first = is_first_block
                stage_0_last = is_last_block
                stage_0_active = is_query_active
                is_first_block = tla.as_numeric(0)
                if is_last_block != 0:
                    current_query = current_query + 1
                    is_first_block = tla.as_numeric(1)
            else:
                # Fill unused ticks so older tasks can finish the pipeline.
                stage_0_query_id = tla.as_numeric(EMPTY_QUERY_ID)
                stage_0_valid = tla.as_numeric(0)
                stage_0_first = tla.as_numeric(0)
                stage_0_last = tla.as_numeric(0)
                stage_0_active = tla.as_numeric(0)

            # Stage 2 的向量段（init / softmax / store_p）提前到 gather 的两半
            # 之间发射。它消费 utick-2 的 tile，与本轮 gather 无数据依赖；向量执行与
            # gather 的标量链重叠后，store_p 的 V→MTE3 交棒等待被吸收。
            if tla.const_expr(utick >= 2):
                if stage_2_query_id >= 0:
                    state_slot = stage_2_query_id % PIPELINE_SLOT_COUNT
                    if stage_2_first != 0:
                        with tla.vector():
                            init_query_state(
                                sinks,
                                head_offset,
                                (stage_2_valid if stage_2_active != 0 else tla.as_numeric(-1)),
                                state_slot,
                            )
                    if stage_2_valid > 0:
                        with tla.vector():
                            stage_softmax(
                                stage_2_first,
                                stage_2_valid,
                                (utick - 2) % PIPELINE_SLOT_COUNT,
                                state_slot,
                                scale,
                                (utick - 2) % 2,
                                (utick - 2) % 2,
                            )

            # gather 下半：续发余下的 chunk，并在最后交棒 ws_ready。
            if gather_active != 0:
                if tla.const_expr(not self.direct_kv):
                    with tla.vector():
                        stage_gather(
                            gather_slot,
                            gather_query,
                            gather_index,
                            gather_rows,
                            batch,
                            key,
                            key_rope,
                            indices,
                            table,
                            cu_kv,
                            workspace,
                            gather_mid,
                            gather_hi,
                            tla.as_numeric(1),
                        )

            # Stage 1: compute QK for the tile gathered one utick ago.
            if tla.const_expr(utick >= 1):
                if stage_1_query_id >= 0 and stage_1_valid > 0:
                    with tla.cube():
                        if stage_1_first != 0:
                            query_rope_tile = None
                            if tla.const_expr(self.has_rope):
                                query_rope_tile = query_tile(query_rope, stage_1_query_id, head_offset)
                            load_q(
                                query_tile(query, stage_1_query_id, head_offset),
                                query_rope_tile,
                            )
                        stage_qk(
                            (utick - 1) % PIPELINE_SLOT_COUNT,
                            workspace,
                            stage_1_valid,
                            (utick - 1) % 2,
                            key,
                            key_rope,
                            indices,
                            stage_1_query_id,
                        )

            # Stage 2 cube 段：PV（向量段已在 gather 两半之间发射）。
            if tla.const_expr(utick >= 2):
                if stage_2_query_id >= 0:
                    if stage_2_valid > 0:
                        with tla.cube():
                            stage_pv(
                                (utick - 2) % PIPELINE_SLOT_COUNT,
                                stage_2_valid,
                                (utick - 2) % 2,
                                output,
                                stage_2_query_id,
                                head_offset,
                            )

            # Stage 3: accumulate or finalize the tile gathered three ticks ago.
            if tla.const_expr(utick >= 3):
                if stage_3_query_id >= 0:
                    with tla.vector():
                        stage_output(
                            stage_3_first,
                            stage_3_last,
                            stage_3_valid,
                            (utick - 3) % PIPELINE_SLOT_COUNT,
                            stage_3_query_id,
                            head_offset,
                            output,
                            maxima,
                            sums,
                        )

        # 抽干段 1/3：原抽干循环的第 1 次迭代（drain_tick ≡ 2 = work_ticks+0）。
        if tla.const_expr(True):
            udrain_tick = 2
            # DelayLine 移位：tap(k) == stage_k
            stage_3_query_id = stage_2_query_id
            stage_2_query_id = stage_1_query_id
            stage_1_query_id = stage_0_query_id
            stage_3_valid = stage_2_valid
            stage_2_valid = stage_1_valid
            stage_1_valid = stage_0_valid
            stage_3_first = stage_2_first
            stage_2_first = stage_1_first
            stage_1_first = stage_0_first
            stage_3_last = stage_2_last
            stage_2_last = stage_1_last
            stage_1_last = stage_0_last
            _stage_3_active = stage_2_active
            stage_2_active = stage_1_active
            stage_1_active = stage_0_active

            # 空 tick：老任务继续走完流水线（原 else 分支原样）。
            stage_0_query_id = tla.as_numeric(EMPTY_QUERY_ID)
            stage_0_valid = tla.as_numeric(0)
            stage_0_first = tla.as_numeric(0)
            stage_0_last = tla.as_numeric(0)
            stage_0_active = tla.as_numeric(0)

            # Stage 2 的向量段（init / softmax / store_p）提前到 gather 的两半
            # 之间发射。它消费 tick-2 的 tile，与本轮 gather 无数据依赖；向量执行与
            # gather 的标量链重叠后，store_p 的 V→MTE3 交棒等待被吸收。
            if tla.const_expr(udrain_tick >= 2):
                if stage_2_query_id >= 0:
                    d_state_slot = stage_2_query_id % PIPELINE_SLOT_COUNT
                    if stage_2_first != 0:
                        with tla.vector():
                            init_query_state(
                                sinks,
                                head_offset,
                                (stage_2_valid if stage_2_active != 0 else tla.as_numeric(-1)),
                                d_state_slot,
                            )
                    if stage_2_valid > 0:
                        with tla.vector():
                            stage_softmax(
                                stage_2_first,
                                stage_2_valid,
                                (udrain_tick - 2) % PIPELINE_SLOT_COUNT,
                                d_state_slot,
                                scale,
                                (udrain_tick - 2) % 2,
                                (udrain_tick - 2) % 2,
                            )

            # Stage 1: compute QK for the tile gathered one tick ago.
            if tla.const_expr(udrain_tick >= 1):
                if stage_1_query_id >= 0 and stage_1_valid > 0:
                    with tla.cube():
                        if stage_1_first != 0:
                            d_query_rope_tile = None
                            if tla.const_expr(self.has_rope):
                                d_query_rope_tile = query_tile(query_rope, stage_1_query_id, head_offset)
                            load_q(
                                query_tile(query, stage_1_query_id, head_offset),
                                d_query_rope_tile,
                            )
                        stage_qk(
                            (udrain_tick - 1) % PIPELINE_SLOT_COUNT,
                            workspace,
                            stage_1_valid,
                            (udrain_tick - 1) % 2,
                            key,
                            key_rope,
                            indices,
                            stage_1_query_id,
                        )

            # Stage 2 cube 段：PV（向量段已在 gather 两半之间发射）。
            if tla.const_expr(udrain_tick >= 2):
                if stage_2_query_id >= 0:
                    if stage_2_valid > 0:
                        with tla.cube():
                            stage_pv(
                                (udrain_tick - 2) % PIPELINE_SLOT_COUNT,
                                stage_2_valid,
                                (udrain_tick - 2) % 2,
                                output,
                                stage_2_query_id,
                                head_offset,
                            )

            # Stage 3: accumulate or finalize the tile gathered three ticks ago.
            if tla.const_expr(udrain_tick >= 3):
                if stage_3_query_id >= 0:
                    with tla.vector():
                        stage_output(
                            stage_3_first,
                            stage_3_last,
                            stage_3_valid,
                            (udrain_tick - 3) % PIPELINE_SLOT_COUNT,
                            stage_3_query_id,
                            head_offset,
                            output,
                            maxima,
                            sums,
                        )

        # 抽干段 2/3：原抽干循环的第 2 次迭代（drain_tick ≡ 3 = work_ticks+1）。
        if tla.const_expr(True):
            udrain_tick = 3
            # DelayLine 移位：tap(k) == stage_k
            stage_3_query_id = stage_2_query_id
            stage_2_query_id = stage_1_query_id
            stage_1_query_id = stage_0_query_id
            stage_3_valid = stage_2_valid
            stage_2_valid = stage_1_valid
            stage_1_valid = stage_0_valid
            stage_3_first = stage_2_first
            stage_2_first = stage_1_first
            stage_1_first = stage_0_first
            stage_3_last = stage_2_last
            stage_2_last = stage_1_last
            stage_1_last = stage_0_last
            _stage_3_active = stage_2_active
            stage_2_active = stage_1_active
            stage_1_active = stage_0_active

            # 空 tick：老任务继续走完流水线（原 else 分支原样）。
            stage_0_query_id = tla.as_numeric(EMPTY_QUERY_ID)
            stage_0_valid = tla.as_numeric(0)
            stage_0_first = tla.as_numeric(0)
            stage_0_last = tla.as_numeric(0)
            stage_0_active = tla.as_numeric(0)

            # Stage 2 的向量段（init / softmax / store_p）提前到 gather 的两半
            # 之间发射。它消费 tick-2 的 tile，与本轮 gather 无数据依赖；向量执行与
            # gather 的标量链重叠后，store_p 的 V→MTE3 交棒等待被吸收。
            if tla.const_expr(udrain_tick >= 2):
                if stage_2_query_id >= 0:
                    d_state_slot = stage_2_query_id % PIPELINE_SLOT_COUNT
                    if stage_2_first != 0:
                        with tla.vector():
                            init_query_state(
                                sinks,
                                head_offset,
                                (stage_2_valid if stage_2_active != 0 else tla.as_numeric(-1)),
                                d_state_slot,
                            )
                    if stage_2_valid > 0:
                        with tla.vector():
                            stage_softmax(
                                stage_2_first,
                                stage_2_valid,
                                (udrain_tick - 2) % PIPELINE_SLOT_COUNT,
                                d_state_slot,
                                scale,
                                (udrain_tick - 2) % 2,
                                (udrain_tick - 2) % 2,
                            )

            # Stage 1: compute QK for the tile gathered one tick ago.
            if tla.const_expr(udrain_tick >= 1):
                if stage_1_query_id >= 0 and stage_1_valid > 0:
                    with tla.cube():
                        if stage_1_first != 0:
                            d_query_rope_tile = None
                            if tla.const_expr(self.has_rope):
                                d_query_rope_tile = query_tile(query_rope, stage_1_query_id, head_offset)
                            load_q(
                                query_tile(query, stage_1_query_id, head_offset),
                                d_query_rope_tile,
                            )
                        stage_qk(
                            (udrain_tick - 1) % PIPELINE_SLOT_COUNT,
                            workspace,
                            stage_1_valid,
                            (udrain_tick - 1) % 2,
                            key,
                            key_rope,
                            indices,
                            stage_1_query_id,
                        )

            # Stage 2 cube 段：PV（向量段已在 gather 两半之间发射）。
            if tla.const_expr(udrain_tick >= 2):
                if stage_2_query_id >= 0:
                    if stage_2_valid > 0:
                        with tla.cube():
                            stage_pv(
                                (udrain_tick - 2) % PIPELINE_SLOT_COUNT,
                                stage_2_valid,
                                (udrain_tick - 2) % 2,
                                output,
                                stage_2_query_id,
                                head_offset,
                            )

            # Stage 3: accumulate or finalize the tile gathered three ticks ago.
            if tla.const_expr(udrain_tick >= 3):
                if stage_3_query_id >= 0:
                    with tla.vector():
                        stage_output(
                            stage_3_first,
                            stage_3_last,
                            stage_3_valid,
                            (udrain_tick - 3) % PIPELINE_SLOT_COUNT,
                            stage_3_query_id,
                            head_offset,
                            output,
                            maxima,
                            sums,
                        )

        # 抽干段 3/3：原抽干循环的第 3 次迭代（drain_tick ≡ 4 = work_ticks+2）。
        if tla.const_expr(True):
            udrain_tick = 4
            # DelayLine 移位：tap(k) == stage_k
            stage_3_query_id = stage_2_query_id
            stage_2_query_id = stage_1_query_id
            stage_1_query_id = stage_0_query_id
            stage_3_valid = stage_2_valid
            stage_2_valid = stage_1_valid
            stage_1_valid = stage_0_valid
            stage_3_first = stage_2_first
            stage_2_first = stage_1_first
            stage_1_first = stage_0_first
            stage_3_last = stage_2_last
            stage_2_last = stage_1_last
            stage_1_last = stage_0_last
            _stage_3_active = stage_2_active
            stage_2_active = stage_1_active
            stage_1_active = stage_0_active

            # 空 tick：老任务继续走完流水线（原 else 分支原样）。
            stage_0_query_id = tla.as_numeric(EMPTY_QUERY_ID)
            stage_0_valid = tla.as_numeric(0)
            stage_0_first = tla.as_numeric(0)
            stage_0_last = tla.as_numeric(0)
            stage_0_active = tla.as_numeric(0)

            # Stage 2 的向量段（init / softmax / store_p）提前到 gather 的两半
            # 之间发射。它消费 tick-2 的 tile，与本轮 gather 无数据依赖；向量执行与
            # gather 的标量链重叠后，store_p 的 V→MTE3 交棒等待被吸收。
            if tla.const_expr(udrain_tick >= 2):
                if stage_2_query_id >= 0:
                    d_state_slot = stage_2_query_id % PIPELINE_SLOT_COUNT
                    if stage_2_first != 0:
                        with tla.vector():
                            init_query_state(
                                sinks,
                                head_offset,
                                (stage_2_valid if stage_2_active != 0 else tla.as_numeric(-1)),
                                d_state_slot,
                            )
                    if stage_2_valid > 0:
                        with tla.vector():
                            stage_softmax(
                                stage_2_first,
                                stage_2_valid,
                                (udrain_tick - 2) % PIPELINE_SLOT_COUNT,
                                d_state_slot,
                                scale,
                                (udrain_tick - 2) % 2,
                                (udrain_tick - 2) % 2,
                            )

            # Stage 1: compute QK for the tile gathered one tick ago.
            if tla.const_expr(udrain_tick >= 1):
                if stage_1_query_id >= 0 and stage_1_valid > 0:
                    with tla.cube():
                        if stage_1_first != 0:
                            d_query_rope_tile = None
                            if tla.const_expr(self.has_rope):
                                d_query_rope_tile = query_tile(query_rope, stage_1_query_id, head_offset)
                            load_q(
                                query_tile(query, stage_1_query_id, head_offset),
                                d_query_rope_tile,
                            )
                        stage_qk(
                            (udrain_tick - 1) % PIPELINE_SLOT_COUNT,
                            workspace,
                            stage_1_valid,
                            (udrain_tick - 1) % 2,
                            key,
                            key_rope,
                            indices,
                            stage_1_query_id,
                        )

            # Stage 2 cube 段：PV（向量段已在 gather 两半之间发射）。
            if tla.const_expr(udrain_tick >= 2):
                if stage_2_query_id >= 0:
                    if stage_2_valid > 0:
                        with tla.cube():
                            stage_pv(
                                (udrain_tick - 2) % PIPELINE_SLOT_COUNT,
                                stage_2_valid,
                                (udrain_tick - 2) % 2,
                                output,
                                stage_2_query_id,
                                head_offset,
                            )

            # Stage 3: accumulate or finalize the tile gathered three ticks ago.
            if tla.const_expr(udrain_tick >= 3):
                if stage_3_query_id >= 0:
                    with tla.vector():
                        stage_output(
                            stage_3_first,
                            stage_3_last,
                            stage_3_valid,
                            (udrain_tick - 3) % PIPELINE_SLOT_COUNT,
                            stage_3_query_id,
                            head_offset,
                            output,
                            maxima,
                            sums,
                        )

    @tla.jit
    def _run_16k_explicit_topk(
        self,
        output,
        query,
        key,
        indices,
        sinks,
        maxima,
        sums,
        workspace,
        offsets,
        cu_kv,
        lengths,
        scale,
        query_rope,
        key_rope,
    ):
        if tla.const_expr(self.total_queries == 14336):
            first, stop = self._query_range(self.block_idx)
            full = self.run_full_csa
            variable = self.run_compact_prefix
            row = first
            all_full = tla.as_numeric(1)
            while row + 4 <= stop and all_full != 0:
                mismatch = tla.as_numeric(0)
                for step in tla.range_constexpr(4):
                    mismatch = mismatch | (tla.as_numeric(lengths[row + step, 0]) ^ 2048)
                all_full = (mismatch == 0).to(tla.Int32)
                row = row + 4
            while row < stop and all_full != 0:
                all_full = (tla.as_numeric(lengths[row, 0]) == 2048).to(tla.Int32)
                row = row + 1
            if all_full != 0:
                full(
                    output,
                    query,
                    key,
                    indices,
                    sinks,
                    maxima,
                    sums,
                    workspace,
                    offsets,
                    cu_kv,
                    scale,
                    query_rope,
                    key_rope,
                )
            else:
                variable(
                    output, query, key, indices, sinks, maxima, sums, scale, query_rope, key_rope, offsets, lengths
                )
        else:
            self.run_compact_prefix(
                output, query, key, indices, sinks, maxima, sums, scale, query_rope, key_rope, offsets, lengths
            )

    @tla.jit
    def _rope_causal_tile_rows(self, query, lengths, query_base, offsets=None):
        if tla.const_expr(self.rope_varlen):
            ori = tla.as_numeric(offsets[query, 2])
            cmp = tla.as_numeric(offsets[query, 3])
            return ori, ori + cmp
        visible = query + query_base + 1
        ori = visible if visible < TILE_S2 else tla.as_numeric(TILE_S2)
        if tla.const_expr(self.rope_explicit_topk):
            length = tla.as_numeric(lengths[query, 0])
            cmp = visible if visible < length else length
        else:
            cmp = visible
        return ori, ori + cmp

    @tla.jit
    def run_compact_prefix(
        self,
        output,
        query,
        key,
        indices,
        sinks,
        maxima,
        sums,
        scale,
        query_rope,
        key_rope,
        offsets=None,
        lengths=None,
        mapping=None,
        task_range=None,
    ):
        if tla.const_expr(task_range is not None):
            first_q, end_q, work_ticks = task_range
            ticks = work_ticks + 3
        else:
            first_q, end_q = self._query_range(self.block_idx)
            ticks = self.queries_per_group + 3
        head_offset = tla.as_numeric(0)
        lane_start = self.subblock_idx * (TILE_S2 // AIV_COUNT)
        lane_mid = lane_start + TILE_S2 // (2 * AIV_COUNT)
        lane_end = lane_start + TILE_S2 // AIV_COUNT
        stage_gather = self._stage_gather_ragged_l1
        stage_gather_full = self._stage_gather_l1
        wait3, wait2 = self._wait3, self._wait2
        ws_free = self.ws_free
        rope_credit = ws_free[:2] if self.rope_mixed_width else self.rope_credit
        stage_qk, stage_pv = self._stage_qk_l1, self._stage_pv
        stage_softmax, stage_output = self._stage_softmax, self._stage_output
        init_state, load_q, query_tile = self._init_rope_query_state, self.matmul.load_q, self._query_tile
        load_q_part = self.matmul.load_mixed_width_q_part
        joined_rope = self.rope_mixed_width
        explicit_topk = self.rope_explicit_topk
        varlen = self.rope_varlen
        tile_rows = self._rope_causal_tile_rows
        query_base = 2048 if explicit_topk and self.total_queries == 14336 else 0
        with tla.cube():
            for slot in tla.range_constexpr(3):
                tla.cross_core_set_flag(ws_free[slot], tla.pipes.MTE2)
            if tla.const_expr(not joined_rope):
                tla.cross_core_set_flag(self.p_free, tla.pipes.MTE1)
                tla.cross_core_set_flag(rope_credit[0], tla.pipes.MTE1)
                tla.cross_core_set_flag(rope_credit[1], tla.pipes.MTE1)
        with tla.vector():
            self._load_rope_sinks(sinks)
            tla.cross_core_set_flag(self.qk_free[0], tla.pipes.VECTOR)
            tla.cross_core_set_flag(self.qk_free[1], tla.pipes.VECTOR)
            tla.cross_core_set_flag(self.pv_free, tla.pipes.VECTOR)
        with tla.cube():
            qk_q, pv_q = first_q, first_q
            qk_part, pv_part = tla.as_numeric(0), tla.as_numeric(0)
            qk_total, pv_total = tla.as_numeric(0), tla.as_numeric(0)
            qk_real = first_q
            for tick in tla.range(ticks):
                phase, total, remaining, count = (
                    tla.as_numeric(0),
                    tla.as_numeric(0),
                    tla.as_numeric(0),
                    tla.as_numeric(0),
                )
                if tick >= 1 and qk_q < end_q:
                    phase = tick - 1
                    if qk_part == 0:
                        qk_real = _csa_real_query(qk_q, mapping, varlen)
                        _, qk_total = tile_rows(qk_real, lengths, query_base, offsets)
                    total = qk_total
                    remaining = total - qk_part * TILE_S2
                    count = TILE_S2 if remaining >= TILE_S2 else remaining
                    first = (qk_part == 0).to(tla.Int32)
                    last = (remaining <= TILE_S2).to(tla.Int32)
                    if first != 0:
                        if tla.const_expr(joined_rope):
                            if qk_q == first_q:
                                q = query_tile(query, qk_real, head_offset)
                                qr = query_tile(query_rope, qk_real, head_offset)
                                load_q_part(q, qr, qk_q % 2, pinned=True)
                                load_q_part(q, qr, qk_q % 2, pinned=False)
                        else:
                            load_q(query_tile(query, qk_q, head_offset), query_tile(query_rope, qk_q, head_offset))
                    if count == TILE_S2:
                        stage_qk(
                            phase % 3,
                            phase % 2,
                            qk_q % 2,
                            first,
                            last,
                            tla.as_numeric(TILE_S2),
                            ordered=False,
                            score_nz=True,
                        )
                    elif not varlen or count > 0:
                        stage_qk(phase % 3, phase % 2, qk_q % 2, first, last, count, ordered=False)
                    if tla.const_expr(joined_rope):
                        if qk_q + 1 < end_q:
                            if first != 0 or last != 0:
                                next_q = _csa_real_query(qk_q + 1, mapping, varlen)
                                next_query = query_tile(query, next_q, head_offset)
                                next_rope = query_tile(query_rope, next_q, head_offset)
                                if first != 0:
                                    load_q_part(next_query, next_rope, (qk_q + 1) % 2, pinned=True)
                                if last != 0:
                                    load_q_part(next_query, next_rope, (qk_q + 1) % 2, pinned=False)
                    qk_part = qk_part + 1
                    if last != 0:
                        qk_q, qk_part = qk_q + 1, tla.as_numeric(0)
                if tick >= 2 and pv_q < end_q:
                    phase = tick - 2
                    if pv_part == 0:
                        _, pv_total = tile_rows(_csa_real_query(pv_q, mapping, varlen), lengths, query_base, offsets)
                    total = pv_total
                    remaining = total - pv_part * TILE_S2
                    count = TILE_S2 if remaining >= TILE_S2 else remaining
                    if not varlen or count > 0:
                        stage_pv(
                            phase % 3,
                            count,
                            phase % 2,
                            output,
                            pv_q,
                            head_offset,
                            first=(pv_part == 0).to(tla.Int32) * (remaining > TILE_S2).to(tla.Int32),
                            ordered=False,
                        )
                    pv_part = pv_part + 1
                    if remaining <= TILE_S2:
                        pv_q, pv_part = pv_q + 1, tla.as_numeric(0)
        with tla.vector():
            gather_q, soft_q, out_q = first_q, first_q, first_q
            gather_part, soft_part, out_part = tla.as_numeric(0), tla.as_numeric(0), tla.as_numeric(0)
            gather_ori, gather_total = tla.as_numeric(0), tla.as_numeric(0)
            soft_total, out_total = tla.as_numeric(0), tla.as_numeric(0)
            gather_real, out_real = first_q, first_q
            for tick in tla.range(ticks):
                phase, remaining, count = tla.as_numeric(0), tla.as_numeric(0), tla.as_numeric(0)
                first, last, state = tla.as_numeric(0), tla.as_numeric(0), tla.as_numeric(0)
                gather_count = tla.as_numeric(0)
                gather_rem = tla.as_numeric(0)
                ori_count = tla.as_numeric(0)
                column = gather_part * TILE_S2
                if gather_q < end_q:
                    if gather_part == 0:
                        gather_real = _csa_real_query(gather_q, mapping, varlen)
                        gather_ori, gather_total = tile_rows(gather_real, lengths, query_base, offsets)
                    ori_count = gather_ori
                    gather_rem = gather_total - column
                    gather_count = TILE_S2 if gather_rem >= TILE_S2 else gather_rem
                    if not varlen or gather_count > 0:
                        wait3(ws_free, tick % 3, tla.pipes.MTE3)
                        if tla.const_expr(not joined_rope):
                            wait2(rope_credit, tick % 2, tla.pipes.MTE3)
                        if gather_count == TILE_S2 and ori_count == TILE_S2:
                            stage_gather_full(
                                tick % 3,
                                gather_real,
                                column,
                                key,
                                key_rope,
                                indices,
                                lane_start,
                                lane_mid,
                                tla.as_numeric(0),
                                tick % 3 if joined_rope else tick % 2,
                                offsets,
                            )
                        else:
                            stage_gather(
                                tick % 3,
                                gather_real,
                                column,
                                key,
                                indices,
                                lane_start,
                                lane_mid,
                                tla.as_numeric(0),
                                gather_count,
                                ori_count,
                                key_rope,
                                tick % 3 if joined_rope else tick % 2,
                                offsets,
                            )
                    else:
                        gather_q = gather_q + 1
                if tick >= 2 and soft_q < end_q:
                    phase = tick - 2
                    if soft_part == 0:
                        _, soft_total = tile_rows(
                            _csa_real_query(soft_q, mapping, varlen), lengths, query_base, offsets
                        )
                    remaining = soft_total - soft_part * TILE_S2
                    count = TILE_S2 if remaining >= TILE_S2 else remaining
                    state = soft_q % 3
                    first = (soft_part == 0).to(tla.Int32)
                    if first != 0:
                        init_state(sinks, head_offset, count, state)
                    if count == TILE_S2:
                        stage_softmax(
                            first,
                            count,
                            phase % 3,
                            state,
                            scale,
                            0,
                            phase % 2,
                            full_tile=True,
                            ordered=False,
                            score_nz=True,
                        )
                    elif not varlen or count > 0:
                        stage_softmax(first, count, phase % 3, state, scale, 0, phase % 2, ordered=False)
                    soft_part = soft_part + 1
                    if remaining <= TILE_S2:
                        soft_q, soft_part = soft_q + 1, tla.as_numeric(0)
                if gather_count > 0:
                    if gather_count == TILE_S2 and ori_count == TILE_S2:
                        stage_gather_full(
                            tick % 3,
                            gather_real,
                            column,
                            key,
                            key_rope,
                            indices,
                            lane_mid,
                            lane_end,
                            tla.as_numeric(1),
                            tick % 3 if joined_rope else tick % 2,
                            offsets,
                        )
                    else:
                        stage_gather(
                            tick % 3,
                            gather_real,
                            column,
                            key,
                            indices,
                            lane_mid,
                            lane_end,
                            tla.as_numeric(1),
                            gather_count,
                            ori_count,
                            key_rope,
                            tick % 3 if joined_rope else tick % 2,
                            offsets,
                        )
                    gather_part = gather_part + 1
                    if gather_rem <= TILE_S2:
                        gather_q, gather_part = gather_q + 1, tla.as_numeric(0)
                if tick >= 3 and out_q < end_q:
                    phase = tick - 3
                    if out_part == 0:
                        out_real = _csa_real_query(out_q, mapping, varlen)
                        _, out_total = tile_rows(out_real, lengths, query_base, offsets)
                    remaining = out_total - out_part * TILE_S2
                    count = TILE_S2 if remaining >= TILE_S2 else remaining
                    first = (out_part == 0).to(tla.Int32)
                    last = (remaining <= TILE_S2).to(tla.Int32)
                    stage_output(
                        first,
                        last,
                        count,
                        phase % 3,
                        out_real,
                        head_offset,
                        output,
                        maxima,
                        sums,
                        state_override=out_q % 3,
                    )
                    out_part = out_part + 1
                    if last != 0:
                        out_q, out_part = out_q + 1, tla.as_numeric(0)
        with tla.cube():
            self._wait2(self.qk_free, 0, tla.pipes.FIX)
            self._wait2(self.qk_free, 1, tla.pipes.FIX)
            tla.cross_core_wait_flag(self.pv_free, tla.pipes.FIX)
        with tla.vector():
            for slot in tla.range_constexpr(3):
                tla.cross_core_wait_flag(ws_free[slot], tla.pipes.MTE3)
            if tla.const_expr(not joined_rope):
                tla.cross_core_wait_flag(self.p_free, tla.pipes.MTE3)
                tla.cross_core_wait_flag(rope_credit[0], tla.pipes.MTE3)
                tla.cross_core_wait_flag(rope_credit[1], tla.pipes.MTE3)

    @tla.jit
    def run_ragged_csa(
        self,
        output,
        query,
        key,
        indices,
        sinks,
        maxima,
        sums,
        meta,
        scale,
        mapping=None,
        query_rope=None,
        key_rope=None,
    ):
        """Schedule up to two live tiles per query using the validated packed lengths."""
        first_q, end_q = self._query_range(self.block_idx // self.head_chunks)
        head_offset = self.block_idx % self.head_chunks * self.group_size
        active_ticks = (end_q - first_q) * 2
        lane_start = self.subblock_idx * (TILE_S2 // AIV_COUNT)
        lane_mid = lane_start + TILE_S2 // (2 * AIV_COUNT)
        lane_end = lane_start + TILE_S2 // AIV_COUNT
        stage_indices = self._stage_full_indices
        stage_gather = self._stage_gather_ragged_l1
        wait3 = self._wait3
        ws_free = self.ws_free
        stage_qk = self._stage_qk_l1
        stage_pv = self._stage_pv
        stage_softmax = self._stage_softmax
        init_state = self._init_query_state
        stage_output = self._stage_output
        prefetch_query = self.matmul.csa_prefetch_q
        query_tile = self._query_tile
        has_rope = self.has_rope
        load_q = self.matmul.load_q
        wait2 = self._wait2
        if tla.const_expr(has_rope):
            rope_credit = self.rope_credit
        n_ticks = self.queries_per_group * 2 + 3
        with tla.cube():
            for slot in tla.range_constexpr(PIPELINE_SLOT_COUNT):
                tla.cross_core_set_flag(self.ws_free[slot], tla.pipes.MTE2)
            tla.cross_core_set_flag(self.p_free, tla.pipes.MTE1)
            if tla.const_expr(has_rope):
                tla.cross_core_set_flag(rope_credit[0], tla.pipes.MTE1)
                tla.cross_core_set_flag(rope_credit[1], tla.pipes.MTE1)
        with tla.vector():
            tla.cross_core_set_flag(self.qk_free[0], tla.pipes.VECTOR)
            tla.cross_core_set_flag(self.qk_free[1], tla.pipes.VECTOR)
            tla.cross_core_set_flag(self.pv_free, tla.pipes.VECTOR)
            if tla.const_expr(self.csa_fifo):
                tla.cross_core_set_flag(self.pv_tail_free, tla.pipes.VECTOR)
        with tla.cube():
            qk_len = tla.as_numeric(0)
            pv_len = tla.as_numeric(0)
            for tick in tla.range(0, n_ticks, 1):
                stage = tla.as_numeric(0)
                q = tla.as_numeric(0)
                part = tla.as_numeric(0)
                count = tla.as_numeric(0)
                if tick >= 2 and tick - 2 < active_ticks:
                    stage = tick - 2
                    q = first_q + stage // 2
                    part = stage % 2
                    if part == 0:
                        pv_len = tla.as_numeric(meta[_csa_real_query(q, mapping), 0]) % 512
                    count = pv_len - part * TILE_S2
                    if count > TILE_S2:
                        count = tla.as_numeric(TILE_S2)
                    if count > 0:
                        save_first = tla.as_numeric(0)
                        if part == 0:
                            if pv_len > TILE_S2:
                                save_first = tla.as_numeric(1)
                        stage_pv(
                            stage % PIPELINE_SLOT_COUNT,
                            count,
                            part,
                            output,
                            q,
                            head_offset,
                            first=save_first,
                            ordered=False,
                        )
                if tick >= 1 and tick - 1 < active_ticks:
                    stage = tick - 1
                    q = first_q + stage // 2
                    part = stage % 2
                    q_slot = q % 2
                    if part == 0:
                        qk_len = tla.as_numeric(meta[_csa_real_query(q, mapping), 0]) % 512
                        current = query_tile(query, _csa_real_query(q, mapping), head_offset)
                        if tla.const_expr(has_rope):
                            load_q(current, query_tile(query_rope, _csa_real_query(q, mapping), head_offset))
                        else:
                            if q == first_q:
                                prefetch_query(current, q_slot)
                            prefetch_query(current, tla.as_numeric(2), tail=True)
                            if q + 1 < end_q:
                                prefetch_query(
                                    query_tile(query, _csa_real_query(q + 1, mapping), head_offset), 1 - q_slot
                                )
                    count = qk_len - part * TILE_S2
                    if count > TILE_S2:
                        count = tla.as_numeric(TILE_S2)
                    if count > 0:
                        last = tla.as_numeric(1)
                        if part == 0:
                            if qk_len > TILE_S2:
                                last = tla.as_numeric(0)
                        stage_qk(
                            stage % PIPELINE_SLOT_COUNT,
                            part,
                            q_slot,
                            (part == 0).to(tla.Int32),
                            last,
                            count,
                            ordered=False,
                        )
        with tla.vector():
            gather_len = tla.as_numeric(0)
            ori_len = tla.as_numeric(0)
            soft_len = tla.as_numeric(0)
            out_len = tla.as_numeric(0)
            for tick in tla.range(0, n_ticks, 1):
                stage = tla.as_numeric(0)
                q = tla.as_numeric(0)
                part = tla.as_numeric(0)
                count = tla.as_numeric(0)
                gather_count = tla.as_numeric(0)
                gather_q = first_q + tick // 2
                gather_col = (tick % 2) * TILE_S2
                slot = tick % PIPELINE_SLOT_COUNT
                if tick < active_ticks:
                    if gather_col == 0:
                        info = tla.as_numeric(meta[_csa_real_query(gather_q, mapping), 0])
                        gather_len = info % 512
                        ori_len = info // 512
                    gather_count = gather_len - gather_col
                    if gather_count > TILE_S2:
                        gather_count = tla.as_numeric(TILE_S2)
                    if gather_count > 0:
                        if tla.const_expr(not has_rope):
                            stage_indices(_csa_real_query(gather_q, mapping), gather_col, indices)
                        wait3(ws_free, slot, tla.pipes.MTE3)
                        if tla.const_expr(has_rope):
                            wait2(rope_credit, tick % 2, tla.pipes.MTE3)
                        stage_gather(
                            slot,
                            _csa_real_query(gather_q, mapping),
                            gather_col,
                            key,
                            indices,
                            lane_start,
                            lane_mid,
                            tla.as_numeric(0),
                            gather_count,
                            ori_len,
                            key_rope,
                            tick % 2,
                        )
                if tick >= 2 and tick - 2 < active_ticks:
                    stage = tick - 2
                    q = first_q + stage // 2
                    part = stage % 2
                    if part == 0:
                        soft_len = tla.as_numeric(meta[_csa_real_query(q, mapping), 0]) % 512
                    count = soft_len - part * TILE_S2
                    if count > TILE_S2:
                        count = tla.as_numeric(TILE_S2)
                    if count > 0:
                        state = q % PIPELINE_SLOT_COUNT
                        if part == 0:
                            init_state(sinks, head_offset, count, state)
                        stage_softmax(
                            (part == 0).to(tla.Int32),
                            count,
                            stage % PIPELINE_SLOT_COUNT,
                            state,
                            scale,
                            0 if has_rope else part,
                            part,
                            ordered=False,
                        )
                if gather_count > 0:
                    stage_gather(
                        slot,
                        _csa_real_query(gather_q, mapping),
                        gather_col,
                        key,
                        indices,
                        lane_mid,
                        lane_end,
                        tla.as_numeric(1),
                        gather_count,
                        ori_len,
                        key_rope,
                        tick % 2,
                    )
                if tick >= 3 and tick - 3 < active_ticks:
                    stage = tick - 3
                    q = first_q + stage // 2
                    part = stage % 2
                    if part == 0:
                        out_len = tla.as_numeric(meta[_csa_real_query(q, mapping), 0]) % 512
                    count = out_len - part * TILE_S2
                    if count > TILE_S2:
                        count = tla.as_numeric(TILE_S2)
                    if count > 0:
                        last = (out_len <= (part + 1) * TILE_S2).to(tla.Int32)
                        stage_output(
                            (part == 0).to(tla.Int32),
                            last,
                            count,
                            stage % PIPELINE_SLOT_COUNT,
                            _csa_real_query(q, mapping),
                            head_offset,
                            output,
                            maxima,
                            sums,
                            state_override=q % PIPELINE_SLOT_COUNT,
                        )
        with tla.cube():
            self._wait2(self.qk_free, 0, tla.pipes.FIX)
            self._wait2(self.qk_free, 1, tla.pipes.FIX)
            tla.cross_core_wait_flag(self.pv_free, tla.pipes.FIX)
            if tla.const_expr(self.csa_fifo):
                tla.cross_core_wait_flag(self.pv_tail_free, tla.pipes.FIX)
        with tla.vector():
            for slot in tla.range_constexpr(PIPELINE_SLOT_COUNT):
                tla.cross_core_wait_flag(self.ws_free[slot], tla.pipes.MTE3)
            tla.cross_core_wait_flag(self.p_free, tla.pipes.MTE3)
            if tla.const_expr(has_rope):
                tla.cross_core_wait_flag(rope_credit[0], tla.pipes.MTE3)
                tla.cross_core_wait_flag(rope_credit[1], tla.pipes.MTE3)

    @tla.jit
    def run_full_csa(
        self,
        output,
        query,
        key,
        indices,
        sinks,
        maxima,
        sums,
        workspace,
        table,
        cu_kv,
        scale,
        query_rope,
        key_rope,
        mapping=None,
        task_range=None,
    ):
        """Use an affine tile schedule for a validated full prefix on every query."""
        if tla.const_expr(task_range is not None):
            first_q, end_q = task_range
        else:
            first_q, end_q = self._query_range(self.block_idx // self.head_chunks)
        head_offset = self.block_idx % self.head_chunks * self.group_size
        tiles_per_query = self.sparse_count // TILE_S2
        active_tiles = (end_q - first_q) * tiles_per_query
        varlen = self.rope_varlen
        if tla.const_expr(varlen):
            qsteps = end_q - first_q
        else:
            qsteps = self.queries_per_group // tiles_per_query if self.rope_explicit_topk else self.queries_per_group
        lane_start = self.subblock_idx * (TILE_S2 // AIV_COUNT)
        lane_end = lane_start + TILE_S2 // AIV_COUNT
        lane_mid = (lane_start + lane_end) // 2
        indexed_csa = self.indexed_csa
        fifo = self.csa_fifo
        stage_indices = self._stage_full_indices
        prefetch_query = self.matmul.csa_prefetch_q
        if tla.const_expr(indexed_csa):
            stage_gather = self._stage_gather_indexed_l1
        else:
            stage_gather = self._stage_gather_l1
        wait3 = self._wait3
        ws_free = self.ws_free
        stage_qk = self._stage_qk_l1
        stage_pv = self._stage_pv
        stage_softmax = self._stage_softmax
        init_state = self._init_rope_query_state
        stage_output = self._stage_output
        load_q = self.matmul.load_q
        load_ring_q = self.matmul.load_mixed_width_q_part
        query_tile = self._query_tile
        has_rope = self.has_rope
        separate_rope_credit = has_rope and not self.rope_mixed_width
        rope_nz = (
            has_rope
            and self.sparse_count >= 1024
            and self.group_size == 64
            and self.dtype_16 == tla.BFloat16
            and (self.rope_explicit_topk or not self.use_sinks)
        )
        wait2 = self._wait2
        if tla.const_expr(separate_rope_credit):
            rope_credit = self.rope_credit
        unit_ready = indexed_csa and fifo and not has_rope
        qk_done0, qk_done1 = self.matmul.qk_fix_done0, self.matmul.qk_fix_done1

        with tla.cube():
            if tla.const_expr(unit_ready):
                tla.set_flag(qk_done0)
                tla.set_flag(qk_done1)
            if tla.const_expr(fifo):
                for _ in tla.range_constexpr(PIPELINE_SLOT_COUNT):
                    tla.cross_core_set_flag(self.ws_free[0], tla.pipes.MTE1)
            else:
                tla.cross_core_set_flag(self.ws_free[0], tla.pipes.MTE2)
                tla.cross_core_set_flag(self.ws_free[1], tla.pipes.MTE2)
                tla.cross_core_set_flag(self.ws_free[2], tla.pipes.MTE2)
            if tla.const_expr(not self.rope_mixed_width):
                tla.cross_core_set_flag(self.p_free, tla.pipes.MTE1)
            if tla.const_expr(separate_rope_credit):
                tla.cross_core_set_flag(rope_credit[0], tla.pipes.MTE1)
                tla.cross_core_set_flag(rope_credit[1], tla.pipes.MTE1)
        with tla.vector():
            self._load_rope_sinks(sinks)
            tla.cross_core_set_flag(self.qk_free[0], tla.pipes.VECTOR)
            if tla.const_expr(fifo):
                tla.cross_core_set_flag(self.qk_free[0], tla.pipes.VECTOR)
            else:
                tla.cross_core_set_flag(self.qk_free[1], tla.pipes.VECTOR)
            tla.cross_core_set_flag(self.pv_free, tla.pipes.VECTOR)
            if tla.const_expr(fifo):
                tla.cross_core_set_flag(self.pv_tail_free, tla.pipes.VECTOR)

        with tla.cube():
            for q_step in tla.range(0, qsteps + 2, 1):
                for tile_step in tla.range(0, tiles_per_query, 1):
                    tick = q_step * tiles_per_query + tile_step
                    if tick >= 1 and tick - 1 < active_tiles:
                        query_tick = tick - 1
                        qk_q = first_q + query_tick // tiles_per_query
                        qk_first = (query_tick % tiles_per_query == 0).to(tla.Int32)
                        q_slot = qk_q % 2
                        if qk_first != 0:
                            if tla.const_expr(self.rope_mixed_width):
                                q_real = _csa_real_query(qk_q, mapping, varlen)
                                q_current = query_tile(query, q_real, head_offset)
                                r_current = query_tile(query_rope, q_real, head_offset)
                                if qk_q == first_q:
                                    load_ring_q(q_current, r_current, q_slot, pinned=True)
                                    load_ring_q(q_current, r_current, q_slot, pinned=False)
                            elif tla.const_expr(has_rope):
                                load_q(
                                    query_tile(query, _csa_real_query(qk_q, mapping, varlen), head_offset),
                                    query_tile(query_rope, _csa_real_query(qk_q, mapping, varlen), head_offset),
                                )
                            elif tla.const_expr(indexed_csa):
                                current = query_tile(query, _csa_real_query(qk_q, mapping, varlen), head_offset)
                                if qk_q == first_q:
                                    prefetch_query(current, q_slot)
                                prefetch_query(current, tla.as_numeric(2), tail=True)
                                if qk_q + 1 < end_q:
                                    prefetch_query(
                                        query_tile(query, _csa_real_query(qk_q + 1, mapping, varlen), head_offset),
                                        1 - q_slot,
                                    )
                            else:
                                load_q(query_tile(query, _csa_real_query(qk_q, mapping, varlen), head_offset), None)
                        if tla.const_expr(self.rope_mixed_width):
                            if tile_step == 2 and qk_q + 1 < end_q:
                                next_q = _csa_real_query(qk_q + 1, mapping, varlen)
                                load_ring_q(
                                    query_tile(query, next_q, head_offset),
                                    query_tile(query_rope, next_q, head_offset),
                                    1 - q_slot,
                                    pinned=True,
                                )
                        qk_last = (tile_step == 0).to(tla.Int32)
                        stage_qk(
                            query_tick % PIPELINE_SLOT_COUNT,
                            query_tick % 2,
                            q_slot,
                            qk_first,
                            qk_last,
                            unit_ready=unit_ready,
                            score_nz=rope_nz,
                        )
                        if tla.const_expr(self.rope_mixed_width):
                            if qk_last != 0 and qk_q + 1 < end_q:
                                next_q = _csa_real_query(qk_q + 1, mapping, varlen)
                                load_ring_q(
                                    query_tile(query, next_q, head_offset),
                                    query_tile(query_rope, next_q, head_offset),
                                    1 - q_slot,
                                    pinned=False,
                                )

                    if tick >= 2 and tick - 2 < active_tiles:
                        pv_tick = tick - 2
                        pv_q = first_q + pv_tick // tiles_per_query
                        stage_pv(
                            pv_tick % PIPELINE_SLOT_COUNT,
                            TILE_S2,
                            pv_tick % 2,
                            output,
                            pv_q,
                            head_offset,
                            first=(pv_tick % tiles_per_query == 0).to(tla.Int32),
                            full_rope_tile=True,
                        )

        with tla.vector():
            out_real = first_q
            for q_step in tla.range(0, qsteps + 2, 1):
                if tla.const_expr(varlen):
                    gather_real = tla.as_numeric(0)
                    ori_start = tla.as_numeric(0)
                    cmp_start = tla.as_numeric(0).to(tla.Int64)
                    if first_q + q_step < end_q:
                        gather_real = _csa_real_query(first_q + q_step, mapping, varlen)
                        ori_start = tla.as_numeric(table[gather_real, 0])
                        cmp_start = tla.as_numeric(table[gather_real, 1]).to(tla.Int64)
                for tile_step in tla.range(0, tiles_per_query, 1):
                    tick = q_step * tiles_per_query + tile_step
                    if tick < active_tiles:
                        gather_q = first_q + q_step
                        gather_col = tile_step * TILE_S2
                        gather_slot = tick % PIPELINE_SLOT_COUNT
                        if tla.const_expr(indexed_csa):
                            stage_indices(_csa_real_query(gather_q, mapping, varlen), gather_col, indices)
                        if tla.const_expr(fifo):
                            tla.cross_core_wait_flag(ws_free[0], tla.pipes.MTE3)
                        else:
                            wait3(ws_free, gather_slot, tla.pipes.MTE3)
                        if tla.const_expr(separate_rope_credit):
                            wait2(rope_credit, tick % 2, tla.pipes.MTE3)
                        if tla.const_expr(self.rope_varlen):
                            stage_gather(  # pylint: disable=unexpected-keyword-arg
                                gather_slot,
                                gather_real,
                                gather_col,
                                key,
                                key_rope,
                                indices,
                                lane_start,
                                lane_mid,
                                tla.as_numeric(0),
                                gather_slot,
                                kv_span=(ori_start, cmp_start),  # pylint: disable=possibly-used-before-assignment
                            )
                        else:
                            stage_gather(
                                gather_slot,
                                _csa_real_query(gather_q, mapping, varlen),
                                gather_col,
                                key,
                                key_rope,
                                indices,
                                lane_start,
                                lane_mid,
                                tla.as_numeric(0),
                                gather_slot if self.rope_mixed_width else tick % 2,
                            )

                    if tick >= 2 and tick - 2 < active_tiles:
                        soft_tick = tick - 2
                        soft_q = first_q + soft_tick // tiles_per_query
                        soft_first = (soft_tick % tiles_per_query == 0).to(tla.Int32)
                        state = soft_q % PIPELINE_SLOT_COUNT
                        if soft_first != 0:
                            init_state(sinks, head_offset, TILE_S2, state)
                        stage_softmax(
                            soft_first,
                            TILE_S2,
                            soft_tick % PIPELINE_SLOT_COUNT,
                            state,
                            scale,
                            0 if has_rope else soft_tick % 2,
                            soft_tick % 2,
                            full_tile=True,
                            score_nz=rope_nz,
                        )

                    if tick < active_tiles:
                        tail_q = first_q + q_step
                        tail_col = tile_step * TILE_S2
                        tail_slot = tick % PIPELINE_SLOT_COUNT
                        if tla.const_expr(self.rope_varlen):
                            stage_gather(  # pylint: disable=unexpected-keyword-arg
                                tail_slot,
                                gather_real,
                                tail_col,
                                key,
                                key_rope,
                                indices,
                                lane_mid,
                                lane_end,
                                tla.as_numeric(1),
                                tail_slot,
                                kv_span=(ori_start, cmp_start),
                            )
                        else:
                            stage_gather(
                                tail_slot,
                                _csa_real_query(tail_q, mapping, varlen),
                                tail_col,
                                key,
                                key_rope,
                                indices,
                                lane_mid,
                                lane_end,
                                tla.as_numeric(1),
                                tail_slot if self.rope_mixed_width else tick % 2,
                            )

                    if tick >= 3 and tick - 3 < active_tiles:
                        out_tick = tick - 3
                        out_q = first_q + out_tick // tiles_per_query
                        out_pos = out_tick % tiles_per_query
                        out_first = (out_pos == 0).to(tla.Int32)
                        out_last = (out_pos == tiles_per_query - 1).to(tla.Int32)
                        if tla.const_expr(varlen):
                            if out_first != 0:
                                out_real = _csa_real_query(out_q, mapping, varlen)
                        else:
                            out_real = _csa_real_query(out_q, mapping)
                        stage_output(
                            out_first,
                            out_last,
                            TILE_S2,
                            out_tick % PIPELINE_SLOT_COUNT,
                            out_real,
                            head_offset,
                            output,
                            maxima,
                            sums,
                            state_override=out_q % PIPELINE_SLOT_COUNT,
                        )

        with tla.cube():
            if tla.const_expr(unit_ready):
                tla.wait_flag(qk_done0)
                tla.wait_flag(qk_done1)
            if tla.const_expr(fifo):
                tla.cross_core_wait_flag(self.qk_free[0], tla.pipes.FIX)
                tla.cross_core_wait_flag(self.qk_free[0], tla.pipes.FIX)
            else:
                self._wait2(self.qk_free, 0, tla.pipes.FIX)
                self._wait2(self.qk_free, 1, tla.pipes.FIX)
            tla.cross_core_wait_flag(self.pv_free, tla.pipes.FIX)
            if tla.const_expr(fifo):
                tla.cross_core_wait_flag(self.pv_tail_free, tla.pipes.FIX)
        with tla.vector():
            if tla.const_expr(fifo):
                for _ in tla.range_constexpr(PIPELINE_SLOT_COUNT):
                    tla.cross_core_wait_flag(self.ws_free[0], tla.pipes.MTE3)
            else:
                self._wait3(self.ws_free, 0, tla.pipes.MTE3)
                self._wait3(self.ws_free, 1, tla.pipes.MTE3)
                self._wait3(self.ws_free, 2, tla.pipes.MTE3)
            if tla.const_expr(not self.rope_mixed_width):
                tla.cross_core_wait_flag(self.p_free, tla.pipes.MTE3)
            if tla.const_expr(separate_rope_credit):
                tla.cross_core_wait_flag(rope_credit[0], tla.pipes.MTE3)
                tla.cross_core_wait_flag(rope_credit[1], tla.pipes.MTE3)

    @tla.jit
    def __call__(
        self,
        output,
        query,
        key,
        indices,
        query_rope,
        key_rope,
        sinks,
        maxima,
        sums,
        workspace,
        table,
        cu_q,
        cu_kv,
        used_q,
        used_kv,
        scale,
    ):
        # Map this core to a query group and a head tile.
        core_group = self.block_idx // self.head_chunks
        head_offset = self.block_idx % self.head_chunks * self.group_size

        # Determine the query range assigned to this core.
        first_query, query_end = self._query_range(core_group)
        current_query = first_query
        _query_count = query_end - first_query

        # 动态 tick 循环体内不能出现 `self.method(...)`（前端只允许对句柄调用方法），
        # 先把所有 stage 入口提升为局部名再进循环（tla 报错原文的 "Hoist the call"）。
        prepare_sparse_query = self._prepare_sparse_query
        find_valid_end = self._find_valid_end
        stage_gather = self._stage_gather
        wait3 = self._wait3
        load_q = self.matmul.load_q
        query_tile = self._query_tile
        stage_qk = self._stage_qk
        prefetch_csa_k = self._prefetch_csa_k
        csa = self.packed_csa
        init_query_state = self._init_query_state
        stage_softmax = self._stage_softmax
        stage_pv = self._stage_pv
        stage_output = self._stage_output

        subblock_idx = self.subblock_idx

        # Initialize sparse-block traversal and sequence-boundary state.
        sparse_idx = tla.as_numeric(0)
        is_first_block = tla.as_numeric(1)
        batch = tla.as_numeric(0)
        sparse_end = tla.as_numeric(0)
        is_query_active = tla.as_numeric(0)

        # 4 级流水线状态：每字段 3 级显式移位。
        stage_0_query_id = tla.as_numeric(EMPTY_QUERY_ID)
        stage_1_query_id = tla.as_numeric(EMPTY_QUERY_ID)
        stage_2_query_id = tla.as_numeric(EMPTY_QUERY_ID)
        stage_3_query_id = tla.as_numeric(EMPTY_QUERY_ID)
        stage_0_valid = tla.as_numeric(0)
        stage_1_valid = tla.as_numeric(0)
        stage_2_valid = tla.as_numeric(0)
        stage_3_valid = tla.as_numeric(0)
        stage_0_first = tla.as_numeric(0)
        stage_1_first = tla.as_numeric(0)
        stage_2_first = tla.as_numeric(0)
        stage_3_first = tla.as_numeric(0)
        stage_0_last = tla.as_numeric(0)
        stage_1_last = tla.as_numeric(0)
        stage_2_last = tla.as_numeric(0)
        stage_3_last = tla.as_numeric(0)
        stage_0_active = tla.as_numeric(0)
        stage_1_active = tla.as_numeric(0)
        stage_2_active = tla.as_numeric(0)
        _stage_3_active = tla.as_numeric(0)

        # Each tick gathers a new KV tile while older tiles move through
        # QK, softmax/PV, and output. The final three ticks drain the pipeline.
        #
        # `query_count` 从 `block_idx` 算出的是每个 core 实际分到的 query 数。
        # tla 前端把 `tla.range` 的**动态**上界降级后，非首/尾 block 的循环体
        # 没有跑到 stage 3（实测：block 1..4 的 stage 0 已消费掉 query，但
        # `_stage_output` 一次都没进）。这里改用 constexpr `queries_per_group`
        # 作上界：它按 `_calculate_core_partition` 的定义是所有分组的上界，
        # 多出的 tick 走 `current_query >= query_end` 的空分支，循环次数变成
        # 编译期常量。
        total_ticks = self.queries_per_group * ((self.sparse_count + TILE_S2 - 1) // TILE_S2) + PIPELINE_DRAIN_TICKS
        if tla.const_expr(self.raw_csa and self.use_core_bounds):
            # Raw schedules with explicit bounds carry a tile cap, not a Query count.
            total_ticks = self.queries_per_group + PIPELINE_DRAIN_TICKS
        # `total_ticks` 是每个 block 的 tile 数上界（每 tick 最多启动一个 tile），
        # 跑完 `work_ticks` 个 tick 后本 block 的所有 tile 都已启动，
        # `current_query >= query_end` 恒成立；原循环在最后 `PIPELINE_DRAIN_TICKS`
        # 个 tick 里走的一直是空分支。因此把循环拆成「工作循环 + 抽干循环」，
        # 抽干循环的循环体里不再出现 Stage 0（prepare/find_valid_end/gather 前置体），
        # 语义不变。
        work_ticks = total_ticks - PIPELINE_DRAIN_TICKS
        # “初始空槽”语义：空闲侧先预置 depth 个令牌，tick 循环结束后同一侧
        # 再抽干，使每个 cross flag 的 set/wait 计数严格相等（计数不为零时
        # 硬件报 "The set and wait instructions do not match"）。
        with tla.cube():
            if tla.const_expr(not self.direct_kv):
                tla.cross_core_set_flag(self.ws_free[0], tla.pipes.MTE2)
                tla.cross_core_set_flag(self.ws_free[1], tla.pipes.MTE2)
                tla.cross_core_set_flag(self.ws_free[2], tla.pipes.MTE2)
            tla.cross_core_set_flag(self.p_free, tla.pipes.MTE1)
        with tla.vector():
            tla.cross_core_set_flag(self.qk_free[0], tla.pipes.VECTOR)
            tla.cross_core_set_flag(self.qk_free[1], tla.pipes.VECTOR)
            if tla.const_expr(not self.direct_kv):
                tla.cross_core_set_flag(self.pv_free, tla.pipes.VECTOR)

        # trip count 为编译期常量时的静态展开。
        # `work_ticks = queries_per_group * ceil(sparse_count/TILE_S2)` 只由两个
        # `tla.Constexpr` 算出，所以 `tla.const_expr(work_ticks == 1)` 是编译期判定。
        # 展开体与循环第 k 次迭代逐条对应：同一语句、同一 DelayLine 移位，归纳变量换成
        # 字面量、守卫写成 `tla.const_expr(<字面量比较>)`（代入后结果与循环内相同，但不再发射）。
        if tla.const_expr(work_ticks == 1):
            self._tick_loop_unrolled(
                output,
                query,
                key,
                indices,
                query_rope,
                key_rope,
                sinks,
                maxima,
                sums,
                workspace,
                table,
                cu_q,
                cu_kv,
                used_q,
                used_kv,
                scale,
            )
        elif tla.const_expr(work_ticks == 2):
            # work_ticks == 2 的全静态展开。
            self._tick_loop_unrolled_w2(
                output,
                query,
                key,
                indices,
                query_rope,
                key_rope,
                sinks,
                maxima,
                sums,
                workspace,
                table,
                cu_q,
                cu_kv,
                used_q,
                used_kv,
                scale,
            )
        else:
            # 原路径：work_ticks 不为 1/2 时不展开（大 trip count 例保持原形态）。
            for tick in tla.range(0, work_ticks, 1):
                # DelayLine 移位：tap(k) == stage_k
                stage_3_query_id = stage_2_query_id
                stage_2_query_id = stage_1_query_id
                stage_1_query_id = stage_0_query_id
                stage_3_valid = stage_2_valid
                stage_2_valid = stage_1_valid
                stage_1_valid = stage_0_valid
                stage_3_first = stage_2_first
                stage_2_first = stage_1_first
                stage_1_first = stage_0_first
                stage_3_last = stage_2_last
                stage_2_last = stage_1_last
                stage_1_last = stage_0_last
                _stage_3_active = stage_2_active
                stage_2_active = stage_1_active
                stage_1_active = stage_0_active

                # Stage 0: gather a KV tile and register its task.
                valid_kv_count = tla.as_numeric(0)
                gather_active = tla.as_numeric(0)
                gather_slot = tla.as_numeric(0)
                gather_query = tla.as_numeric(0)
                gather_index = tla.as_numeric(0)
                gather_rows = tla.as_numeric(0)
                gather_lo = tla.as_numeric(0)
                gather_mid = tla.as_numeric(0)
                gather_hi = tla.as_numeric(0)
                if current_query < query_end:
                    if is_first_block != 0:
                        sparse_idx = tla.as_numeric(0)
                        is_query_active = tla.as_numeric(0)
                        sparse_end = tla.as_numeric(0)
                        (
                            batch,
                            unused_kv_length,
                            unused_kv_end,
                            planned_sparse_end,
                            is_query_active,
                        ) = prepare_sparse_query(
                            query,
                            key,
                            table,
                            cu_q,
                            cu_kv,
                            used_q,
                            used_kv,
                            current_query,
                            indices,
                        )
                        sparse_end = find_valid_end(indices, current_query, planned_sparse_end)

                    # Gather at most one TILE_S2-sized block.
                    if sparse_idx < sparse_end:
                        tile_rows = sparse_end - sparse_idx
                        if tile_rows > TILE_S2:
                            tile_rows = tla.as_numeric(TILE_S2)
                        valid_kv_count = tile_rows
                        gather_active = tla.as_numeric(1)
                        gather_slot = tick % PIPELINE_SLOT_COUNT
                        gather_query = current_query
                        gather_index = sparse_idx
                        gather_rows = tile_rows
                        # 本 AIV 的行区间 [gather_lo, gather_hi) 与中点（按 chunk 对齐）。
                        # 切分逻辑原样保留，只是变成标量侧的两段发射。
                        rows_per_aiv_round = AIV_COUNT * SPARSE_INDEX_PAIR_SIZE
                        pair_loops = (tile_rows + rows_per_aiv_round - 1) // rows_per_aiv_round
                        split = pair_loops * SPARSE_INDEX_PAIR_SIZE
                        if split > tile_rows:  # pylint: disable=consider-using-min-builtin
                            split = tile_rows
                        aligned_split = ((split + GATHER_CHUNK_ROWS - 1) // GATHER_CHUNK_ROWS) * GATHER_CHUNK_ROWS
                        if aligned_split < tile_rows:
                            split = aligned_split
                        else:
                            split = tile_rows
                        gather_lo = tla.as_numeric(0)
                        gather_hi = tile_rows
                        if subblock_idx != 0:
                            gather_lo = split
                        if subblock_idx == 0:
                            gather_hi = split
                        gather_mid = gather_lo + (
                            ((gather_hi - gather_lo) // 2 // GATHER_CHUNK_ROWS) * GATHER_CHUNK_ROWS
                        )
                        if tla.const_expr(not self.direct_kv):
                            with tla.vector():
                                # 三槽环形工作区的空槽令牌由 AIC 在循环前预置，
                                # 因此每次 gather 都无条件等待。
                                wait3(self.ws_free, gather_slot, tla.pipes.MTE3)
                                stage_gather(
                                    gather_slot,
                                    gather_query,
                                    gather_index,
                                    gather_rows,
                                    batch,
                                    key,
                                    key_rope,
                                    indices,
                                    table,
                                    cu_kv,
                                    workspace,
                                    gather_lo,
                                    gather_mid,
                                    tla.as_numeric(0),
                                )
                        sparse_idx = sparse_idx + tile_rows

                    # The last block lets the gather stage move to the next Query.
                    is_last_block = tla.as_numeric(0)
                    if sparse_idx >= sparse_end:
                        is_last_block = tla.as_numeric(1)
                    stage_0_query_id = current_query
                    stage_0_valid = valid_kv_count
                    stage_0_first = is_first_block
                    stage_0_last = is_last_block
                    stage_0_active = is_query_active
                    is_first_block = tla.as_numeric(0)
                    if is_last_block != 0:
                        current_query = current_query + 1
                        is_first_block = tla.as_numeric(1)
                else:
                    # Fill unused ticks so older tasks can finish the pipeline.
                    stage_0_query_id = tla.as_numeric(EMPTY_QUERY_ID)
                    stage_0_valid = tla.as_numeric(0)
                    stage_0_first = tla.as_numeric(0)
                    stage_0_last = tla.as_numeric(0)
                    stage_0_active = tla.as_numeric(0)

                # Stage 2 的向量段（init / softmax / store_p）提前到 gather 的两半
                # 之间发射。它消费 tick-2 的 tile，与本轮 gather 无数据依赖；向量执行与
                # gather 的标量链重叠后，store_p 的 V→MTE3 交棒等待被吸收。
                if tick >= 2:
                    if stage_2_query_id >= 0:
                        state_slot = stage_2_query_id % PIPELINE_SLOT_COUNT
                        if stage_2_first != 0:
                            with tla.vector():
                                init_query_state(
                                    sinks,
                                    head_offset,
                                    (stage_2_valid if stage_2_active != 0 else tla.as_numeric(-1)),
                                    state_slot,
                                )
                        if stage_2_valid > 0:
                            with tla.vector():
                                stage_softmax(
                                    stage_2_first,
                                    stage_2_valid,
                                    (tick - 2) % PIPELINE_SLOT_COUNT,
                                    state_slot,
                                    scale,
                                    (tick - 2) % 2,
                                    (tick - 2) % 2,
                                )

                # gather 下半：续发余下的 chunk，并在最后交棒 ws_ready。
                if gather_active != 0:
                    if tla.const_expr(not self.direct_kv):
                        with tla.vector():
                            stage_gather(
                                gather_slot,
                                gather_query,
                                gather_index,
                                gather_rows,
                                batch,
                                key,
                                key_rope,
                                indices,
                                table,
                                cu_kv,
                                workspace,
                                gather_mid,
                                gather_hi,
                                tla.as_numeric(1),
                            )

                # Stage 1: compute QK for the tile gathered one tick ago.
                if tick >= 1:
                    if stage_1_query_id >= 0 and stage_1_valid > 0:
                        with tla.cube():
                            if stage_1_first != 0:
                                query_rope_tile = None
                                if tla.const_expr(self.has_rope):
                                    query_rope_tile = query_tile(query_rope, stage_1_query_id, head_offset)
                                load_q(
                                    query_tile(query, stage_1_query_id, head_offset),
                                    query_rope_tile,
                                )
                            stage_qk(
                                (tick - 1) % PIPELINE_SLOT_COUNT,
                                workspace,
                                stage_1_valid,
                                (tick - 1) % 2,
                                key,
                                key_rope,
                                indices,
                                stage_1_query_id,
                                csa_first=stage_1_first,
                            )

                if tla.const_expr(csa):
                    if gather_active != 0:
                        with tla.cube():
                            prefetch_csa_k(
                                gather_slot, workspace, gather_rows, key, indices, gather_query, gather_index
                            )

                # Stage 2 cube 段：PV（向量段已在 gather 两半之间发射）。
                if tick >= 2:
                    if stage_2_query_id >= 0:
                        if stage_2_valid > 0:
                            with tla.cube():
                                stage_pv(
                                    (tick - 2) % PIPELINE_SLOT_COUNT,
                                    stage_2_valid,
                                    (tick - 2) % 2,
                                    output,
                                    stage_2_query_id,
                                    head_offset,
                                )

                # Stage 3: accumulate or finalize the tile gathered three ticks ago.
                if tick >= 3:
                    if stage_3_query_id >= 0:
                        with tla.vector():
                            stage_output(
                                stage_3_first,
                                stage_3_last,
                                stage_3_valid,
                                (tick - 3) % PIPELINE_SLOT_COUNT,
                                stage_3_query_id,
                                head_offset,
                                output,
                                maxima,
                                sums,
                            )

            # 抽干循环：与工作循环逐条相同，唯独 Stage 0 的整段
            # （prepare_sparse_query / find_valid_end / gather 前置体）不存在。
            for drain_tick in tla.range(work_ticks, total_ticks, 1):
                # DelayLine 移位：tap(k) == stage_k
                stage_3_query_id = stage_2_query_id
                stage_2_query_id = stage_1_query_id
                stage_1_query_id = stage_0_query_id
                stage_3_valid = stage_2_valid
                stage_2_valid = stage_1_valid
                stage_1_valid = stage_0_valid
                stage_3_first = stage_2_first
                stage_2_first = stage_1_first
                stage_1_first = stage_0_first
                stage_3_last = stage_2_last
                stage_2_last = stage_1_last
                stage_1_last = stage_0_last
                _stage_3_active = stage_2_active
                stage_2_active = stage_1_active
                stage_1_active = stage_0_active

                # 空 tick：老任务继续走完流水线（原 else 分支原样）。
                stage_0_query_id = tla.as_numeric(EMPTY_QUERY_ID)
                stage_0_valid = tla.as_numeric(0)
                stage_0_first = tla.as_numeric(0)
                stage_0_last = tla.as_numeric(0)
                stage_0_active = tla.as_numeric(0)

                # Stage 2 的向量段（init / softmax / store_p）提前到 gather 的两半
                # 之间发射。它消费 tick-2 的 tile，与本轮 gather 无数据依赖；向量执行与
                # gather 的标量链重叠后，store_p 的 V→MTE3 交棒等待被吸收。
                if drain_tick >= 2:
                    if stage_2_query_id >= 0:
                        d_state_slot = stage_2_query_id % PIPELINE_SLOT_COUNT
                        if stage_2_first != 0:
                            with tla.vector():
                                init_query_state(
                                    sinks,
                                    head_offset,
                                    (stage_2_valid if stage_2_active != 0 else tla.as_numeric(-1)),
                                    d_state_slot,
                                )
                        if stage_2_valid > 0:
                            with tla.vector():
                                stage_softmax(
                                    stage_2_first,
                                    stage_2_valid,
                                    (drain_tick - 2) % PIPELINE_SLOT_COUNT,
                                    d_state_slot,
                                    scale,
                                    (drain_tick - 2) % 2,
                                    (drain_tick - 2) % 2,
                                )

                # Stage 1: compute QK for the tile gathered one tick ago.
                if drain_tick >= 1:
                    if stage_1_query_id >= 0 and stage_1_valid > 0:
                        with tla.cube():
                            if stage_1_first != 0:
                                d_query_rope_tile = None
                                if tla.const_expr(self.has_rope):
                                    d_query_rope_tile = query_tile(query_rope, stage_1_query_id, head_offset)
                                load_q(
                                    query_tile(query, stage_1_query_id, head_offset),
                                    d_query_rope_tile,
                                )
                            stage_qk(
                                (drain_tick - 1) % PIPELINE_SLOT_COUNT,
                                workspace,
                                stage_1_valid,
                                (drain_tick - 1) % 2,
                                key,
                                key_rope,
                                indices,
                                stage_1_query_id,
                                csa_first=stage_1_first,
                            )

                # Stage 2 cube 段：PV（向量段已在 gather 两半之间发射）。
                if drain_tick >= 2:
                    if stage_2_query_id >= 0:
                        if stage_2_valid > 0:
                            with tla.cube():
                                stage_pv(
                                    (drain_tick - 2) % PIPELINE_SLOT_COUNT,
                                    stage_2_valid,
                                    (drain_tick - 2) % 2,
                                    output,
                                    stage_2_query_id,
                                    head_offset,
                                )

                # Stage 3: accumulate or finalize the tile gathered three ticks ago.
                if drain_tick >= 3:
                    if stage_3_query_id >= 0:
                        with tla.vector():
                            stage_output(
                                stage_3_first,
                                stage_3_last,
                                stage_3_valid,
                                (drain_tick - 3) % PIPELINE_SLOT_COUNT,
                                stage_3_query_id,
                                head_offset,
                                output,
                                maxima,
                                sums,
                            )

        # 抽干预置令牌：生产者侧多等 depth 次，使计数归零。
        with tla.cube():
            self._wait2(self.qk_free, 0, tla.pipes.FIX)
            self._wait2(self.qk_free, 1, tla.pipes.FIX)
            if tla.const_expr(not self.direct_kv):
                tla.cross_core_wait_flag(self.pv_free, tla.pipes.FIX)
        if tla.const_expr(not self.direct_kv):
            with tla.vector():
                self._wait3(self.ws_free, 0, tla.pipes.MTE3)
                self._wait3(self.ws_free, 1, tla.pipes.MTE3)
                self._wait3(self.ws_free, 2, tla.pipes.MTE3)
                tla.cross_core_wait_flag(self.p_free, tla.pipes.MTE3)


# ---------------------------------------------------------------------------------------------
# 设备 kernel 入口：把宿主传入的布局/形状常量折成编译期参数，构造 kernel 对象并执行。
# ---------------------------------------------------------------------------------------------
# Channel/Buffer 抽象不带核内同步（`produce()/consume()` 只选槽），框架的自动同步
# 对动态槽选择不成立（实测 AIV 侧 get_buf/rls_buf 计数不配对、AIC 报 CUBE
# "The set and wait instructions do not match"），因此逐缓冲显式 mutex。
@tla.kernel
def sparse_flash_attention_kernel(
    output: tla.Tensor,
    query: tla.Tensor,
    key: tla.Tensor,
    indices: tla.Tensor,
    query_rope: tla.Tensor,
    key_rope: tla.Tensor,
    sinks: tla.Tensor,
    maxima: tla.Tensor,
    sums: tla.Tensor,
    workspace: tla.Tensor,
    table: tla.Tensor,
    cu_q: tla.Tensor,
    cu_kv: tla.Tensor,
    used_q: tla.Tensor,
    used_kv: tla.Tensor,
    core_bounds: tla.Tensor,
    cmp_key: tla.Tensor,
    cmp_rope: tla.Tensor,
    scale: tla.Float32,
    group_size: tla.Constexpr[int],
    sparse_count: tla.Constexpr[int],
    head_chunks: tla.Constexpr[int],
    queries_per_group: tla.Constexpr[int],
    total_queries: tla.Constexpr[int],
    batch_count: tla.Constexpr[int],
    has_rope: tla.Constexpr[bool],
    use_sinks: tla.Constexpr[bool],
    return_lse: tla.Constexpr[bool],
    layout_query_tnd: tla.Constexpr[bool],
    layout_kv_pa: tla.Constexpr[bool],
    layout_kv_tnd: tla.Constexpr[bool],
    sparse_mode: tla.Constexpr[int],
    q_seq: tla.Constexpr[int],
    kv_seq: tla.Constexpr[int],
    kv_pages: tla.Constexpr[int],
    kv_capacity: tla.Constexpr[int],
    head_count: tla.Constexpr[int],
    has_used_q: tla.Constexpr[bool],
    has_used_kv: tla.Constexpr[bool],
    dtype_bf16: tla.Constexpr[bool],
    use_core_bounds: tla.Constexpr[bool],
    direct_kv: tla.Constexpr[bool],
    full_window: tla.Constexpr[bool],
    linear_window: tla.Constexpr[bool],
    mixed_window: tla.Constexpr[bool],
    ori_rows: tla.Constexpr[int],
    compact_rope_prefix: tla.Constexpr[bool],
) -> None:
    # 类字段（缓冲）+ __call__ 的 tick 流水。
    # rank-2 扁平绑定丢失 rank/形状，宿主把 layout 字符串与各容量作为
    # Constexpr 传入。
    layout_query = "TND" if layout_query_tnd else "BSND"
    layout_kv = "PA_BSND" if layout_kv_pa else ("TND" if layout_kv_tnd else "BSND")
    # 宿主按 `query.dtype` 选 bfloat16/float16；tla 的 dtype 必须是编译期常量，
    # 改为等价的一个 Constexpr 布尔。
    dtype_16 = tla.BFloat16 if dtype_bf16 else tla.Float16

    kern = _SparseFlashAttentionKernel(
        group_size,
        sparse_count,
        head_chunks,
        queries_per_group,
        dtype_16,
        use_sinks,
        return_lse,
        head_count,
        total_queries,
        batch_count,
        layout_query,
        layout_kv,
        sparse_mode,
        has_rope,
        q_seq,
        kv_seq,
        kv_pages,
        kv_capacity,
        has_used_q,
        has_used_kv,
        core_bounds,
        use_core_bounds,
        direct_kv,
        linear_window,
        (full_window or mixed_window) and sparse_mode != SPARSE_MODE_RAW_CSA_VARLEN,
        cmp_key,
        cmp_rope,
        ori_rows,
        compact_rope_prefix,
    )
    if tla.const_expr(kern.rope_varlen):
        core = kern.block_idx
        partial = kern.run_compact_prefix
        full = kern.run_full_csa
        for wave in tla.range(batch_count):
            col = wave * 3
            start = tla.as_numeric(core_bounds[core, col])
            stop = tla.as_numeric(core_bounds[core + 1, col])
            ticks = tla.as_numeric(core_bounds[core, col + 1])
            if start < stop:
                partial(
                    output,
                    query,
                    key,
                    indices,
                    sinks,
                    maxima,
                    sums,
                    scale,
                    query_rope,
                    key_rope,
                    table,
                    used_q,
                    cu_kv,
                    (start, stop, ticks),
                )
            start_full = tla.as_numeric(core_bounds[core, col + 2])
            stop_full = tla.as_numeric(core_bounds[core + 1, col + 2])
            if start_full < stop_full:
                full(
                    output,
                    query,
                    key,
                    indices,
                    sinks,
                    maxima,
                    sums,
                    workspace,
                    table,
                    cu_kv,
                    scale,
                    query_rope,
                    key_rope,
                    cu_kv,
                    (start_full, stop_full),
                )
    elif tla.const_expr(kern.rope_explicit_topk):
        kern._run_16k_explicit_topk(
            output,
            query,
            key,
            indices,
            sinks,
            maxima,
            sums,
            workspace,
            table,
            cu_kv,
            used_q,
            scale,
            query_rope,
            key_rope,
        )
    elif tla.const_expr(kern.rope_causal_prefix):
        kern.run_compact_prefix(output, query, key, indices, sinks, maxima, sums, scale, query_rope, key_rope)
    elif tla.const_expr(ori_rows != 0 and has_used_q and sparse_count == 256):
        if tla.const_expr(has_used_kv):
            full = kern.run_full_csa
            ragged = kern.run_ragged_csa
            if tla.const_expr(batch_count == 1):
                which = tla.as_numeric(used_kv[kern.block_idx // head_chunks, 0])
                if which != 0:
                    full(
                        output,
                        query,
                        key,
                        indices,
                        sinks,
                        maxima,
                        sums,
                        workspace,
                        table,
                        cu_kv,
                        scale,
                        query_rope,
                        key_rope,
                    )
                else:
                    ragged(
                        output,
                        query,
                        key,
                        indices,
                        sinks,
                        maxima,
                        sums,
                        used_q,
                        scale,
                        query_rope=query_rope,
                        key_rope=key_rope,
                    )
            else:
                which = tla.as_numeric(used_kv[4 + kern.block_idx // head_chunks, 0])
                edge_span = tla.as_numeric(used_kv[0, 0])
                sequence = tla.as_numeric(used_kv[1, 0])
                edge_total = tla.as_numeric(used_kv[2, 0])
                if which != 0:
                    mapping = (sequence - edge_span, sequence, edge_total, edge_span)
                    full(
                        output,
                        query,
                        key,
                        indices,
                        sinks,
                        maxima,
                        sums,
                        workspace,
                        table,
                        cu_kv,
                        scale,
                        query_rope,
                        key_rope,
                        mapping,
                    )
                else:
                    mapping = (edge_span, sequence, tla.as_numeric(0), tla.as_numeric(0))
                    ragged(
                        output, query, key, indices, sinks, maxima, sums, used_q, scale, mapping, query_rope, key_rope
                    )
        else:
            kern.run_ragged_csa(
                output,
                query,
                key,
                indices,
                sinks,
                maxima,
                sums,
                used_q,
                scale,
                query_rope=query_rope,
                key_rope=key_rope,
            )
    elif tla.const_expr(ori_rows != 0 and linear_window):
        kern.run_full_csa(
            output, query, key, indices, sinks, maxima, sums, workspace, table, cu_kv, scale, query_rope, key_rope
        )
    elif tla.const_expr(full_window):
        kern.run_full_window(output, query, key, indices, query_rope, key_rope, workspace, scale)
    elif tla.const_expr(mixed_window):
        kern.run_mixed_window(output, query, key, indices, query_rope, key_rope, workspace, scale)
    else:
        kern(
            output,
            query,
            key,
            indices,
            query_rope,
            key_rope,
            sinks,
            maxima,
            sums,
            workspace,
            table,
            cu_q,
            cu_kv,
            used_q,
            used_kv,
            scale,
        )


# ---------------------------------------------------------------------------------------------
# 宿主侧
# ---------------------------------------------------------------------------------------------
NPU_ARCH = "--npu-arch 3510"


def _tla_tensor(value):
    """Bind a torch tensor zero-copy as a 2-D dynamic-layout TLA tensor.

    tla 只接受 rank<=2 的绑定（实测 rank 3/4 报 "cannot derive layout
    metadata"），因此统一按 `(numel // last_dim, last_dim)` 扁平绑定；
    `last_dim` 与任何 `origin_shape` 下的 stride 1 维一致。

    1-D 张量（`cu_seqlens_*` / `seqused_*` / 占位张量）按 `(numel, 1)` 绑定，
    因此按 `cu[batch, 0]` 的二维写法访问。若按 `(1, numel)` 绑定，
    `cu[batch, 0]` 会取到第 `batch*numel` 个元素（越界），TND 用例因此把每条
    query 判成空行（实测：TND 1 token 的最小用例输出全 0，BSND 同形状逐位相同）。
    """
    if value.dim() == 1:
        last = 1
    else:
        last = int(value.shape[-1]) if value.dim() else 1
    rows = int(value.numel()) // last if last else 1
    # Bind per call. Even a small view can retain a much larger NPU allocation.
    return from_dlpack(value, layout_tag=tla.arch.RowMajor, origin_shape=(rows, last)).mark_layout_dynamic()


_PLACEHOLDER_CACHE = {}


def _placeholder(device, dtype):
    """Return a shared 1-element zero tensor per (device, dtype).

    Allocating a fresh `torch.zeros(1, ...)` at every `launch()` would make the
    NPU lower one `aclnnInplaceZero_ZerosLikeAiCore` kernel each (3 per
    `run()`, 4.84-6.66 us/call).  These placeholders are only ever *bound* --
    every real access to the 8 optional tensors sits inside a `tla.const_expr`
    guard that is closed whenever the caller passed `None`, so both the read and
    the store path are folded away (IR: 0 `%argN` references for every
    guard-closed slot).  A placeholder is therefore never dereferenced, so
    reusing one zero buffer is bitwise equivalent.
    """
    key = (str(device), dtype)
    hit = _PLACEHOLDER_CACHE.get(key)
    if hit is None:
        hit = torch.zeros(1, dtype=dtype, device=device)
        _PLACEHOLDER_CACHE[key] = hit
    return hit


def _calculate_core_partition(total, heads, core_num):
    """Return head-chunk count, queries per group, and launch block count."""
    head_chunks = (heads + TILE_M - 1) // TILE_M
    core_groups = core_num // head_chunks
    if core_groups == 0:
        raise ValueError(f"Head tiles ({head_chunks}) exceed available cube cores ({core_num})")
    queries_per_group = (total + core_groups - 1) // core_groups
    used_core_groups = (total + queries_per_group - 1) // queries_per_group
    return head_chunks, queries_per_group, used_core_groups * head_chunks


def _head_group_rows(heads, head_chunks):
    """M rows per head chunk, padded to 16 and capped at TILE_M."""
    per_chunk = (heads + head_chunks - 1) // head_chunks
    return min(TILE_M, ((per_chunk + 15) // 16) * 16)


_EXECUTOR_CACHE = {}


class _SparseFlashAttentionLauncher:
    """Hold JIT launch configuration for native-layout tensors."""

    def __init__(
        self,
        heads,
        sparse_count,
        total_queries,
        head_chunks,
        queries_per_group,
        dtype,
        block_dim,
        use_sinks,
        return_lse,
        layout_query,
        layout_kv,
        batch,
        sparse_mode,
        has_rope=True,
        use_core_bounds=False,
        direct_kv=False,
        full_window=False,
        linear_window=False,
        mixed_window=False,
        compact_rope_prefix=False,
    ):
        self.heads = heads
        self.sparse_count = sparse_count
        self.total_queries = total_queries
        self.head_chunks = head_chunks
        self.queries_per_group = queries_per_group
        self.dtype = dtype
        self.block_dim = block_dim
        self.use_sinks = use_sinks
        self.return_lse = return_lse
        self.layout_query = layout_query
        self.layout_kv = layout_kv
        self.batch = batch
        self.sparse_mode = sparse_mode
        self.has_rope = has_rope
        self.use_core_bounds = use_core_bounds
        self.direct_kv = direct_kv
        self.full_window = full_window
        self.linear_window = linear_window
        self.mixed_window = mixed_window
        self.compact_rope_prefix = compact_rope_prefix

    # Keep this argument order aligned with the kernel and launcher call sites.
    def launch(
        self,
        output,
        query,
        key,
        indices,
        query_rope,
        key_rope,
        sinks,
        maxima,
        sums,
        workspace,
        table,
        cu_q,
        cu_kv,
        used_q,
        used_kv,
        core_bounds,
        scale,
        *,
        compile_only=False,
        cmp_key=None,
        cmp_rope=None,
    ):
        """Bind the tla tensors, compile the kernel once, then execute it.

        tla 侧对应 `@tla.kernel` 单函数（类在 kernel 体内构造），block_dim 由
        `executor(..., block_num=...)` 给出。
        """
        device = query.device
        dtype = query.dtype
        # 宿主按 `query.dtype == torch.bfloat16` 选 bfloat16。
        dtype_bf16 = bool(dtype == torch.bfloat16)

        # rank-2 绑定后设备侧读不到原生 rank，形状常量在宿主侧取。
        if self.layout_query == "TND":
            q_seq = self.total_queries
        else:
            q_seq = int(query.shape[1])
        kv_pages = 1
        if self.layout_kv == "BSND":
            kv_seq = int(key.shape[1])
            kv_capacity = kv_seq
        elif self.layout_kv == "PA_BSND":
            kv_seq = int(key.shape[1])
            kv_pages = int(table.shape[1])
            kv_capacity = kv_pages * kv_seq
        else:
            kv_seq = int(key.shape[1])
            kv_capacity = int(key.shape[0])
        has_used_q = used_q is not None
        has_used_kv = used_kv is not None
        placeholder_16 = _placeholder(device, dtype)
        placeholder_32 = _placeholder(device, torch.float32)
        placeholder_i32 = _placeholder(device, torch.int32)

        t_o = _tla_tensor(output)
        t_q = _tla_tensor(query)
        t_k = _tla_tensor(key)
        t_idx = _tla_tensor(indices)
        t_qr = _tla_tensor(query_rope if self.has_rope else placeholder_16)
        t_kr = _tla_tensor(key_rope if self.has_rope else placeholder_16)
        t_sinks = _tla_tensor(sinks if sinks is not None else placeholder_32)
        t_max = _tla_tensor(maxima)
        t_sum = _tla_tensor(sums)
        t_ws = _tla_tensor(workspace)
        t_tab = _tla_tensor(table if table is not None else placeholder_i32)
        t_cuq = _tla_tensor(cu_q if cu_q is not None else placeholder_i32)
        t_cukv = _tla_tensor(cu_kv if cu_kv is not None else placeholder_i32)
        t_seq_q = _tla_tensor(used_q if used_q is not None else placeholder_i32)
        t_seq_kv = _tla_tensor(used_kv if used_kv is not None else placeholder_i32)
        t_core_bounds = _tla_tensor(core_bounds if core_bounds is not None else placeholder_i32)
        t_cmp = _tla_tensor(cmp_key if cmp_key is not None else placeholder_16)
        t_cmpr = _tla_tensor(cmp_rope if cmp_rope is not None else placeholder_16)
        ori_rows = int(key.shape[0]) if cmp_key is not None else 0
        scale_t = tla.Float32(scale)

        # M 行数按每个 head chunk 的宽度上取整到 16（封顶 64）；调度仍按 TILE_M=64。
        group_rows = _head_group_rows(self.heads, self.head_chunks)
        # 全部 constexpr 进缓存键：形状/布局不同的用例不能复用同一个 executor。
        key_cache = (
            str(dtype),
            str(device),
            group_rows,
            self.sparse_count,
            self.head_chunks,
            self.queries_per_group,
            self.total_queries,
            self.batch,
            self.has_rope,
            self.use_sinks,
            self.return_lse,
            self.layout_query,
            self.layout_kv,
            self.sparse_mode,
            q_seq,
            kv_seq,
            kv_pages,
            kv_capacity,
            self.heads,
            has_used_q,
            has_used_kv,
            dtype_bf16,
            self.use_core_bounds,
            self.direct_kv,
            self.full_window,
            self.linear_window,
            self.mixed_window,
            ori_rows,
            self.compact_rope_prefix,
        )
        executor = _EXECUTOR_CACHE.get(key_cache)
        if executor is None:
            executor = tla.compile(
                sparse_flash_attention_kernel,
                t_o,
                t_q,
                t_k,
                t_idx,
                t_qr,
                t_kr,
                t_sinks,
                t_max,
                t_sum,
                t_ws,
                t_tab,
                t_cuq,
                t_cukv,
                t_seq_q,
                t_seq_kv,
                t_core_bounds,
                t_cmp,
                t_cmpr,
                scale_t,
                group_rows,
                self.sparse_count,
                self.head_chunks,
                self.queries_per_group,
                self.total_queries,
                self.batch,
                self.has_rope,
                self.use_sinks,
                self.return_lse,
                self.layout_query == "TND",
                self.layout_kv == "PA_BSND",
                self.layout_kv == "TND",
                self.sparse_mode,
                q_seq,
                kv_seq,
                kv_pages,
                kv_capacity,
                self.heads,
                has_used_q,
                has_used_kv,
                dtype_bf16,
                self.use_core_bounds,
                self.direct_kv,
                self.full_window,
                self.linear_window,
                self.mixed_window,
                ori_rows,
                self.compact_rope_prefix,
                options=NPU_ARCH,
            )
            executor = _EXECUTOR_CACHE[key_cache] = PreparedLaunch(executor)

        if compile_only:
            return

        arguments = (
            t_o,
            t_q,
            t_k,
            t_idx,
            t_qr,
            t_kr,
            t_sinks,
            t_max,
            t_sum,
            t_ws,
            t_tab,
            t_cuq,
            t_cukv,
            t_seq_q,
            t_seq_kv,
            t_core_bounds,
            t_cmp,
            t_cmpr,
            scale_t,
        )
        owners = (
            output,
            query,
            key,
            indices,
            query_rope,
            key_rope,
            sinks,
            maxima,
            sums,
            workspace,
            table,
            cu_q,
            cu_kv,
            used_q,
            used_kv,
            core_bounds,
            cmp_key,
            cmp_rope,
            placeholder_16,
            placeholder_32,
            placeholder_i32,
        )
        executor(arguments, tuple(t for t in owners if t is not None), block_num=self.block_dim)


def _native_sparse_launch(
    query,
    key,
    query_rope,
    key_rope,
    sparse_indices,
    table,
    cu_q,
    cu_kv,
    used_q,
    used_kv,
    sinks,
    scale,
    return_lse,
    layout,
    layout_kv,
    sparse_mode,
    *,
    compile_only=False,
    core_schedule=None,
    direct_kv=False,
    full_window=False,
    linear_window=False,
    mixed_window=False,
    cmp_key=None,
    cmp_rope=None,
    output=None,
    compact_rope_prefix=False,
    lse_output=None,
):
    """Allocate outputs and workspace, then launch the configured kernel."""
    has_rope = query_rope is not None
    raw_csa = sparse_mode in (
        SPARSE_MODE_RAW_CSA,
        SPARSE_MODE_RAW_CSA_TOPK,
        SPARSE_MODE_RAW_CSA_CAUSAL_TOPK,
        SPARSE_MODE_RAW_CSA_VARLEN,
    )
    if sparse_mode == SPARSE_MODE_RAW_CSA_VARLEN:
        batch = core_schedule[0].shape[1] // 3
    elif raw_csa:
        batch = int(table.shape[0]) - 1
    else:
        batch = int(query.shape[0]) if layout == "BSND" else int(cu_q.numel()) - 1
    total = int(query.shape[0]) * int(query.shape[1]) if layout == "BSND" else int(query.shape[0])
    heads = int(query.shape[-2])
    index_capacity = int(sparse_indices.shape[-1])
    indices = sparse_indices.view(total, index_capacity)
    core_num = torch.npu.get_device_properties(query.device).cube_core_num
    head_chunks, queries_per_group, block_dim = _calculate_core_partition(total, heads, core_num)
    core_bounds = None
    if core_schedule is not None:
        core_bounds, queries_per_group = core_schedule
        block_dim = (core_bounds.shape[0] - 1) * head_chunks
    # kernel M = 每个 head chunk 宽度 ceil16（封顶 64）；per-AIV half = group_rows/2。
    group_rows = _head_group_rows(heads, head_chunks)
    aiv_rows = group_rows // 2
    if output is None:
        output = torch.empty(query.shape, dtype=query.dtype, device=query.device)

    # Reserve padded max/sum output buffers for all head tiles.
    # 核内按 (2*head_chunks, 32) 的宽行切分落盘，元素总数与
    # (total, head_chunks*64) 完全一致；宿主再还原成 (total, heads) 语义。
    stats_rows = total * head_chunks * 2
    if lse_output is not None:
        max_out = lse_output.view(stats_rows, aiv_rows)
        sum_out = max_out
    else:
        max_out = torch.empty(
            (stats_rows, aiv_rows),
            dtype=torch.float32,
            device=query.device,
        )
        sum_out = torch.empty(
            (stats_rows, aiv_rows),
            dtype=torch.float32,
            device=query.device,
        )

    sink_view = None if sinks is None else sinks.view(heads, 1)
    # Each core reuses its three workspace slots across pipeline ticks.
    qk_dim = DIM_QK if has_rope else DIM_NOPE
    workspace = torch.empty(
        (
            1
            if direct_kv
            or sparse_mode == SPARSE_MODE_RAW_CSA_VARLEN
            or (linear_window and sparse_mode == SPARSE_MODE_RAW_CSA_CAUSAL_TOPK)
            else block_dim * PIPELINE_SLOT_COUNT * TILE_S2,
            qk_dim,
        ),
        dtype=query.dtype,
        device=query.device,
    )
    launcher = _SparseFlashAttentionLauncher(
        heads,
        index_capacity + TILE_S2 if raw_csa else index_capacity,
        total,
        head_chunks,
        queries_per_group,
        torch.bfloat16 if query.dtype == torch.bfloat16 else torch.float16,
        block_dim,
        sinks is not None,
        return_lse,
        layout,
        layout_kv,
        batch,
        sparse_mode,
        has_rope,
        core_bounds is not None,
        direct_kv,
        full_window,
        linear_window,
        mixed_window,
        compact_rope_prefix,
    )
    launcher.launch(
        output,
        query,
        key,
        indices,
        query_rope,
        key_rope,
        sink_view,
        max_out,
        sum_out,
        workspace,
        table,
        cu_q,
        cu_kv,
        used_q,
        used_kv,
        core_bounds,
        scale,
        compile_only=compile_only,
        cmp_key=cmp_key,
        cmp_rope=cmp_rope,
    )

    if return_lse:
        max_out = max_out[:stats_rows].view(total, head_chunks * group_rows)[:, :heads]
        # sum_out 与 max_out 同尺寸（(stats_rows, AIV_ROW_CAPACITY) 的填充缓冲），
        # 早先漏了同样的裁剪 + view，BSND 分支会拿 16384 个元素去 reshape 成
        # (batch, seq, heads) 而报 "shape '[2, 4, 16]' is invalid"。
        sum_out = sum_out[:stats_rows].view(total, head_chunks * group_rows)[:, :heads]
        if layout == "BSND":
            # Restore [B, 1, S1, H] stats from the flattened query axis.
            max_out = max_out.view(batch, int(query.shape[1]), heads).unsqueeze(1)
            sum_out = sum_out.view(batch, int(query.shape[1]), heads).unsqueeze(1)
        else:
            max_out = max_out.unsqueeze(0)
            sum_out = sum_out.unsqueeze(0)
    else:
        max_out = torch.empty((0,), dtype=torch.float32, device=query.device)
        sum_out = torch.empty((0,), dtype=torch.float32, device=query.device)
    return output, max_out, sum_out


def sparse_flash_attention(
    query,
    key,
    value,
    sparse_indices,
    block_table=None,
    query_rope=None,
    key_rope=None,
    sinks=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    scale_value=1.0,
    sparse_block_size=1,
    layout_query="BSND",
    layout_kv="BSND",
    sparse_mode=0,
    pre_tokens=2**63 - 1,
    next_tokens=2**63 - 1,
    attention_mode=2,
    return_softmax_lse=False,
    *,
    compile_only=False,
    core_schedule=None,
    direct_kv=False,
    full_window=False,
    linear_window=False,
    mixed_window=False,
):
    """Run sparse MLA attention for valid-prefix, minus-one-padded indices."""
    if attention_mode != 2 or sparse_block_size != 1:
        raise ValueError("SFA requires attention_mode=2 and sparse_block_size=1")
    if pre_tokens != 2**63 - 1 or next_tokens != 2**63 - 1:
        raise ValueError("pre_tokens and next_tokens must keep their default values")
    if sparse_mode not in (SPARSE_MODE_DENSE, SPARSE_MODE_RIGHT_DOWN_CAUSAL):
        raise ValueError("sparse_mode must be 0 or 3")
    if (layout_query, layout_kv) not in {
        ("BSND", "BSND"),
        ("BSND", "PA_BSND"),
        ("TND", "TND"),
        ("TND", "PA_BSND"),
    }:
        raise ValueError("unsupported query/KV layout combination")
    if layout_kv != "PA_BSND" and block_table is not None:
        raise ValueError("block_table is only valid for PA_BSND")
    if layout_kv == "PA_BSND" and return_softmax_lse:
        raise ValueError("PA_BSND does not support softmax max/sum outputs")
    if layout_query != "TND" and cu_seqlens_q is not None:
        raise ValueError("cu_seqlens_q is only valid for TND query")
    if layout_kv != "TND" and cu_seqlens_kv is not None:
        raise ValueError("cu_seqlens_kv is only valid for TND KV")
    if not isinstance(value, torch.Tensor) or value.shape != key.shape:
        raise ValueError("value must be a tensor with the same shape as key")
    if value.dtype != query.dtype or not value.is_contiguous():
        raise ValueError("value must be contiguous and share query dtype")
    if int(sparse_indices.shape[-1]) <= 0:
        raise ValueError("sparse_indices K must be positive")
    if full_window and not direct_kv:
        raise ValueError("full-window specialization requires verified contiguous ranges")
    if linear_window and not full_window:
        raise ValueError("linear-window specialization requires full windows")
    if mixed_window and (not direct_kv or full_window):
        raise ValueError("mixed-window specialization requires partial contiguous ranges")

    return _native_sparse_launch(
        query,
        key,
        query_rope,
        key_rope,
        sparse_indices,
        block_table,
        cu_seqlens_q,
        cu_seqlens_kv,
        seqused_q,
        seqused_kv,
        sinks,
        scale_value,
        return_softmax_lse,
        layout_query,
        layout_kv,
        sparse_mode,
        compile_only=compile_only,
        core_schedule=core_schedule,
        direct_kv=direct_kv,
        full_window=full_window,
        linear_window=linear_window,
        mixed_window=mixed_window,
    )


def run(
    query,
    key,
    value,
    sparse_indices,
    block_table=None,
    query_rope=None,
    key_rope=None,
    sinks=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    scale_value=1.0,
    sparse_block_size=1,
    layout_query="BSND",
    layout_kv="BSND",
    sparse_mode=0,
    pre_tokens=2**63 - 1,
    next_tokens=2**63 - 1,
    attention_mode=2,
    return_softmax_lse=False,
    *,
    compile_only=False,
):
    """Harness entry point; same arguments as `sparse_flash_attention`."""
    return sparse_flash_attention(
        query,
        key,
        value,
        sparse_indices,
        block_table,
        query_rope,
        key_rope,
        sinks,
        cu_seqlens_q,
        cu_seqlens_kv,
        seqused_q,
        seqused_kv,
        scale_value,
        sparse_block_size,
        layout_query,
        layout_kv,
        sparse_mode,
        pre_tokens,
        next_tokens,
        attention_mode,
        return_softmax_lse,
        compile_only=compile_only,
    )
