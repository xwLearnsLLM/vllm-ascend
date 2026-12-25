"""Device scoring stages for QLI: MXFP4 paged scoring, block priorities and schedule.

Merged from the request-dense helper, schedule and scoring modules.  All entry
points here are device kernels or their host launchers; ``kernels.py`` is the
single package-level loading facade.
"""

# pylint: disable=consider-using-min-builtin,consider-using-max-builtin

from threading import Lock

import catlass.tla as tla
from catlass.tla.runtime import from_dlpack
import torch

from .kernels import bind_metadata_kernel, metadata_device, metadata_stream
from .layout import LOGICAL_HEAD_DIM as _D, TILE_PAGE_SIZE as _PAGE, QUERY_GROUPS as _H
from .layout import ROWS_PER_REQUEST

_Q = ROWS_PER_REQUEST
_M = 2 * _H
_N = 4 * _PAGE
_S = _D // 32

# The 9.3 wheel does not expose the vector FMA. Keep this adapter local to the
# epilogue. Both the dots and the accumulator round to BF16, not just the store.
_WIDE_PAIR_SCORE = r"""
#include "kernel_operator.h"
using namespace AscendC;
using namespace AscendC::Reg;

extern "C" [aicore] __attribute__((always_inline)) void qli_dense_reduce_pair_wide(
    uint64_t dots_addr, uint64_t weight_addr, uint64_t output_addr,
    int32_t pages, int32_t swaps) {
    auto dots = reinterpret_cast<__ubuf__ bfloat16_t*>(dots_addr);
    auto weights = reinterpret_cast<__ubuf__ bfloat16_t*>(weight_addr);
    auto output = reinterpret_cast<__ubuf__ bfloat16_t*>(output_addr);
    auto all = CreateMask<bfloat16_t, MaskPattern::ALL>();
    uint16_t d0 = (swaps & 1) ? 128 : 0;
    uint16_t d1 = (swaps & 1) ? 0 : 128;
    uint16_t d2 = (swaps & 2) ? 384 : 256;
    uint16_t d3 = (swaps & 2) ? 256 : 384;
    if (pages == 15) {
        uint16_t d[4];
        d[0] = (swaps & 1) ? 128 : 0;
        d[1] = (swaps & 1) ? 0 : 128;
        d[2] = (swaps & 2) ? 384 : 256;
        d[3] = (swaps & 2) ? 256 : 384;
        RegTensor<bfloat16_t> a0, a1, a2, a3, b0, b1, b2, b3;
        Duplicate(a0, static_cast<bfloat16_t>(0.0f), all);
        a1 = a2 = a3 = b0 = b1 = b2 = b3 = a0;
        auto src0 = dots;
        auto src1 = dots + 32 * 512;
        #pragma unroll 2
        for (uint16_t head = 0; head < 32; ++head) {
            RegTensor<bfloat16_t> w0, w1, xa, xb;
            LoadAlign<bfloat16_t, LoadDist::DIST_BRC_B16>(w0, weights + head);
            LoadAlign<bfloat16_t, LoadDist::DIST_BRC_B16>(w1, weights + 32 + head);
            LoadAlign(xa, src0 + head * 512);
            LoadAlign(xb, src1 + head * 512);
            MulAddDst(a0, xa, w0, all);
            MulAddDst(b0, xb, w1, all);
            LoadAlign(xa, src0 + head * 512 + 128);
            LoadAlign(xb, src1 + head * 512 + 128);
            MulAddDst(a1, xa, w0, all);
            MulAddDst(b1, xb, w1, all);
            LoadAlign(xa, src0 + head * 512 + 256);
            LoadAlign(xb, src1 + head * 512 + 256);
            MulAddDst(a2, xa, w0, all);
            MulAddDst(b2, xb, w1, all);
            LoadAlign(xa, src0 + head * 512 + 384);
            LoadAlign(xb, src1 + head * 512 + 384);
            MulAddDst(a3, xa, w0, all);
            MulAddDst(b3, xb, w1, all);
        }
        auto out0 = output;
        auto out1 = output + 512;
        StoreAlign(out0 + d[0], a0, all);
        StoreAlign(out0 + d[1], a1, all);
        StoreAlign(out0 + d[2], a2, all);
        StoreAlign(out0 + d[3], a3, all);
        StoreAlign(out1 + d[0], b0, all);
        StoreAlign(out1 + d[1], b1, all);
        StoreAlign(out1 + d[2], b2, all);
        StoreAlign(out1 + d[3], b3, all);
    } else {
        RegTensor<bfloat16_t> inf;
        Duplicate(inf, static_cast<bfloat16_t>(-__builtin_inff()), all);
        auto q0_dots = dots;
        auto q1_dots = dots + 32 * 512;
        auto out0 = output;
        auto out1 = output + 512;
        for (uint16_t page = 0; page < 4; ++page) {
            uint16_t offset = page * 128;
            uint16_t dst_off = (page ^ ((swaps >> (page >> 1)) & 1)) * 128;
            RegTensor<bfloat16_t> acc0 = inf;
            RegTensor<bfloat16_t> acc1 = inf;
            if ((pages >> page) & 1) {
                Duplicate(acc0, static_cast<bfloat16_t>(0.0f), all);
                Duplicate(acc1, static_cast<bfloat16_t>(0.0f), all);
                #pragma unroll 2
                for (uint16_t head = 0; head < 32; ++head) {
                    RegTensor<bfloat16_t> x0, x1, w0, w1;
                    LoadAlign(x0, q0_dots + head * 512 + offset);
                    LoadAlign(x1, q1_dots + head * 512 + offset);
                    LoadAlign<bfloat16_t, LoadDist::DIST_BRC_B16>(w0, weights + head);
                    LoadAlign<bfloat16_t, LoadDist::DIST_BRC_B16>(w1, weights + 32 + head);
                    MulAddDst(acc0, x0, w0, all);
                    MulAddDst(acc1, x1, w1, all);
                }
            }
            StoreAlign(out0 + dst_off, acc0, all);
            StoreAlign(out1 + dst_off, acc1, all);
        }
    }
}
"""


@tla.extern(source=_WIDE_PAIR_SCORE)
def qli_dense_reduce_pair_wide(
    dots: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    weights: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    output: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    pages: tla.Int32,
    swaps: tla.Int32,
) -> None: ...


_WIDE_SCORE64 = r"""
#include "kernel_operator.h"
using namespace AscendC;
using namespace AscendC::Reg;

extern "C" [aicore] __attribute__((always_inline)) void qli_dense_reduce_wide64(
    uint64_t dots_addr, uint64_t weight_addr, uint64_t output_addr,
    int32_t pages, int32_t swaps, int32_t active_mask) {
    auto dots = reinterpret_cast<__ubuf__ bfloat16_t*>(dots_addr);
    auto weights = reinterpret_cast<__ubuf__ bfloat16_t*>(weight_addr);
    auto output = reinterpret_cast<__ubuf__ bfloat16_t*>(output_addr);
    auto all = CreateMask<bfloat16_t, MaskPattern::ALL>();
    auto lo_mask = CreateMask<bfloat16_t, MaskPattern::VL64>();
    MaskReg hi_mask;
    Not(hi_mask, lo_mask, all);
    RegTensor<bfloat16_t> inf;
    Duplicate(inf, static_cast<bfloat16_t>(-__builtin_inff()), all);
#define QLI_SWAP_HALVES(R)                                                                     {                                                                                              RegTensor<bfloat16_t> low, high, swapped0, swapped1;                                       Interleave(low, high, R, R);                                                               DeInterleave(swapped0, swapped1, high, low);                                               R = swapped0;                                                                          }
#define QLI_STORE64(C, A, MASK_PAGES)                                                          {                                                                                              uint16_t base = (C) * 128;                                                                 bool reversed = (swaps >> (C)) & 1;                                                        if (reversed) {                                                                                QLI_SWAP_HALVES(A)                                                                     }                                                                                          if constexpr (MASK_PAGES) {                                                                    bool valid_lo = (pages >> (2 * (C))) & 1;                                                  bool valid_hi = (pages >> (2 * (C) + 1)) & 1;                                              if (reversed) {                                                                                bool tmp = valid_lo;                                                                       valid_lo = valid_hi;                                                                       valid_hi = tmp;                                                                        }                                                                                          if (!valid_lo) {                                                                               Select(A, inf, A, lo_mask);                                                            }                                                                                          if (!valid_hi) {                                                                               Select(A, inf, A, hi_mask);                                                            }                                                                                      }                                                                                          StoreAlign(q_out + base, A, all);                                                      }
    for (uint16_t q = 0; q < 2; ++q) {
        if (!((active_mask >> q) & 1)) continue;
        auto q_dots = dots + q * 32 * 512;
        auto q_weights = weights + q * 32;
        auto q_out = output + q * 512;
        auto qp = q_dots;
        auto qw = q_weights;
        RegTensor<bfloat16_t> a0, a1, a2, a3;
        Duplicate(a0, static_cast<bfloat16_t>(0.0f), all);
        a1 = a2 = a3 = a0;
        for (uint16_t head = 0; head < 16; ++head) {
            RegTensor<bfloat16_t> x, w;
            LoadAlign<bfloat16_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_BRC_B16>(w, qw, 1);
            LoadAlign<bfloat16_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_NORM>(x, qp, 128);
            MulAddDst(a0, x, w, all);
            LoadAlign<bfloat16_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_NORM>(x, qp, 128);
            MulAddDst(a1, x, w, all);
            LoadAlign<bfloat16_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_NORM>(x, qp, 128);
            MulAddDst(a2, x, w, all);
            LoadAlign<bfloat16_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_NORM>(x, qp, 128);
            MulAddDst(a3, x, w, all);
            LoadAlign<bfloat16_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_BRC_B16>(w, qw, 1);
            LoadAlign<bfloat16_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_NORM>(x, qp, 128);
            MulAddDst(a0, x, w, all);
            LoadAlign<bfloat16_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_NORM>(x, qp, 128);
            MulAddDst(a1, x, w, all);
            LoadAlign<bfloat16_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_NORM>(x, qp, 128);
            MulAddDst(a2, x, w, all);
            LoadAlign<bfloat16_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_NORM>(x, qp, 128);
            MulAddDst(a3, x, w, all);
        }
        if (pages == 255 && swaps == 0) {
            StoreAlign(q_out, a0, all);
            StoreAlign(q_out + 128, a1, all);
            StoreAlign(q_out + 256, a2, all);
            StoreAlign(q_out + 384, a3, all);
        } else if (pages == 255) {
            QLI_STORE64(0, a0, false)
            QLI_STORE64(1, a1, false)
            QLI_STORE64(2, a2, false)
            QLI_STORE64(3, a3, false)
        } else {
            QLI_STORE64(0, a0, true)
            QLI_STORE64(1, a1, true)
            QLI_STORE64(2, a2, true)
            QLI_STORE64(3, a3, true)
        }
    }
#undef QLI_STORE64
#undef QLI_SWAP_HALVES
}
"""


@tla.extern(source=_WIDE_SCORE64)
def qli_dense_reduce_wide64(
    dots: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    weights: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    output: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    pages: tla.Int32,
    swaps: tla.Int32,
    active_mask: tla.Int32,
) -> None: ...


_BLOCK_MAX = r"""
#include "kernel_operator.h"
using namespace AscendC;
using namespace AscendC::Reg;

constexpr CastTrait qli_block_up = {RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                    MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait qli_block_down = {RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                      MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

extern "C" [aicore] __attribute__((always_inline)) void qli_block_max_2x512(
    uint64_t input_addr, uint64_t output_addr, uint64_t scratch_addr,
    int32_t final0, int32_t final1, int32_t active_mask) {
    auto input = reinterpret_cast<__ubuf__ bfloat16_t*>(input_addr);
    auto output = reinterpret_cast<__ubuf__ bfloat16_t*>(output_addr);
    auto maxima = reinterpret_cast<__ubuf__ float*>(scratch_addr);
    auto all = CreateMask<float, MaskPattern::ALL>();
    auto eight = CreateMask<float, MaskPattern::VL8>();
    auto store = CreateMask<bfloat16_t, MaskPattern::ALL>();
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    for (uint16_t q = 0; q < 2; ++q) {
        if (!((active_mask >> q) & 1)) continue;
        for (uint16_t group = 0; group < 8; ++group) {
            RegTensor<bfloat16_t> packed;
            RegTensor<float> values, block_max;
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(
                packed, input + q * 512 + group * 64);
            Cast<float, bfloat16_t, qli_block_up>(values, packed, all);
            ReduceDataBlock<ReduceType::MAX>(block_max, values, all);
            StoreAlign(maxima + q * 64 + group * 8, block_max, eight);
        }
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    RegTensor<float> inf;
    Duplicate(inf, __builtin_inff(), all);
    for (uint16_t q = 0; q < 2; ++q) {
        if (!((active_mask >> q) & 1)) continue;
        RegTensor<float> values;
        RegTensor<bfloat16_t> packed;
        LoadAlign(values, maxima + q * 64);
        int32_t final_block = q == 0 ? final0 : final1;
        if (final_block >= 0 && final_block < 64) {
            RegTensor<int32_t> lane;
            Arange(lane, static_cast<int32_t>(0));
            MaskReg tail;
            Compares<int32_t, CMPMODE::EQ>(tail, lane, final_block, all);
            Select(values, inf, values, tail);
        }
        Cast<bfloat16_t, float, qli_block_down>(packed, values, all);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(output + q * 64, packed, store);
    }
}
"""


@tla.extern(source=_BLOCK_MAX)
def qli_block_max_2x512(
    input: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    output: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    scratch: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
    final0: tla.Int32,
    final1: tla.Int32,
    active_mask: tla.Int32,
) -> None: ...


@tla.jit
def _page(table, req, logical, visible, pages, physical_pages, page_kv):
    # Do not even read the table entry for a page beyond every row's visibility.
    pid = tla.Int32(-1)
    if logical < pages and logical * page_kv < visible:
        index = table[req, logical]
        if index >= 0 and index < physical_pages:
            pid = index
    return pid


_ARTIFACTS = {}


def _bind_row(tensor):
    return from_dlpack(tensor, layout_tag=tla.arch.RowMajor)


def _launch(kernel, tensors, bind, constants, cores, device):
    # These kernels have a static GM ABI. DLPack describes the types on a
    # compile miss; a warm launch only needs the current tensor addresses.
    key = (device, id(kernel), tuple(t.dtype for t in tensors), tensors[1].shape, tensors[5].shape[1], constants)
    with metadata_device(device):
        launcher = _ARTIFACTS.get(key)
        if launcher is None:
            artifact = tla.compile(kernel, *bind(), *constants, options="--npu-arch 3510")
            launcher = bind_metadata_kernel(artifact, len(tensors))
            if len(_ARTIFACTS) >= 16:
                _ARTIFACTS.pop(next(iter(_ARTIFACTS)))
            _ARTIFACTS[key] = launcher
        launcher(*tensors, block_num=cores, stream=metadata_stream(device))


_TILE = 512
_MAX_BLOCKS = 4096
_PAIRS = ROWS_PER_REQUEST // 2
# Cost units match the scorer's tile accounting: every active pair runs one
# M=64 tile per 512-token block-tile, whether one or both of its rows are
# visible.
_PAIR_TILE_COST = (_TILE // 16) * 2
_FIXED_TILE_WEIGHT = 0
_DENSE_PREPARES = {}
_PREPARE_CACHE = 16


@tla.jit
def _block_work(lengths, request, capacity, fixed_weight):
    # Each pair scans up to the larger visible length of its two rows and pays
    # one M=64 tile per block-tile. Empty or padded pairs cost nothing.
    context, pair_tiles = tla.Int32(0), tla.Int32(0)
    for pair in tla.range_constexpr(0, _PAIRS):
        p0 = lengths[request * ROWS_PER_REQUEST + pair * 2].to(tla.Int32)
        p1 = lengths[request * ROWS_PER_REQUEST + pair * 2 + 1].to(tla.Int32)
        pair_ctx = max(p0, p1)
        if pair_ctx > 0:
            if pair_ctx > capacity:
                pair_ctx = tla.Int32(capacity)
            if pair_ctx > context:
                context = pair_ctx
            pair_tiles = pair_tiles + (pair_ctx + _TILE - 1) // _TILE
    tiles = (context + _TILE - 1) // _TILE
    cost = pair_tiles * _PAIR_TILE_COST + fixed_weight * tiles
    return context, cost


@tla.jit
def _split_prefix(lengths, request, tiles, capacity, fixed_weight):
    # Cost of the first ``tiles`` block-tiles: each active pair charges one
    # M=64 tile per block-tile.
    total = fixed_weight * tiles
    for pair in tla.range_constexpr(0, _PAIRS):
        p0 = lengths[request * ROWS_PER_REQUEST + pair * 2].to(tla.Int32)
        p1 = lengths[request * ROWS_PER_REQUEST + pair * 2 + 1].to(tla.Int32)
        pair_ctx = max(p0, p1)
        pair_tiles = tla.Int32(0)
        if pair_ctx > 0:
            if pair_ctx > capacity:
                pair_ctx = tla.Int32(capacity)
            pair_tiles = (pair_ctx + _TILE - 1) // _TILE
        total = total + tla.min(tiles, pair_tiles) * _PAIR_TILE_COST
    return total


@tla.kernel
def _block_schedule(
    lengths: tla.Tensor,
    bounds: tla.Tensor,
    requests: tla.Int32,
    fixed_weight: tla.Int32,
    capacity: tla.Constexpr[int],
    cores: tla.Constexpr[int],
):
    def scratch():
        return tla.make_tensor(
            tla.allocate(_MAX_BLOCKS, tla.Int32, tla.AddressSpace.ub, 32),
            tla.make_layout(tla.make_shape(_MAX_BLOCKS), tla.make_stride(1)),
        )

    work, prefix, contexts = scratch(), scratch(), scratch()
    real = tla.make_tensor(
        tla.allocate(1, tla.Int32, tla.AddressSpace.ub, 32),
        tla.make_layout(tla.make_shape(1), tla.make_stride(1)),
    )
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=64):
            tid, _, _ = tla.arch.thread_idx()
            for owned in tla.range(tid, requests, 64):
                context, cost = _block_work(lengths, owned, capacity, fixed_weight)
                contexts[owned] = context
                work[owned] = cost
            tla.arch.sync_threads()
            if tid == 0:
                inclusive, last = tla.Int32(0), tla.Int32(0)
                for index in tla.range(0, requests):
                    if work[index] > 0:
                        last = index + 1
                    inclusive = inclusive + work[index]
                    prefix[index] = inclusive
                real[0] = last
            tla.arch.sync_threads()
            if tid <= cores:
                total = prefix[requests - 1].to(tla.Int32)
                target = tid * (total // cores) + tla.min(tid, total % cores)
                q, kv = real[0].to(tla.Int32) * ROWS_PER_REQUEST, tla.Int32(0)
                if target < total:
                    left, right = tla.Int32(0), tla.Int32(requests)
                    for _ in tla.range_constexpr(0, 13):
                        if left < right:
                            mid = (left + right) // 2
                            if prefix[mid].to(tla.Int32) <= target:
                                left = mid + 1
                            else:
                                right = mid
                    prior = tla.Int32(0)
                    if left > 0:
                        prior = prefix[left - 1].to(tla.Int32)
                    block_context = contexts[left].to(tla.Int32)
                    block_tiles = (block_context + _TILE - 1) // _TILE
                    remainder = target - prior
                    lo, hi = tla.Int32(0), block_tiles
                    for _ in tla.range_constexpr(0, 13):
                        if lo < hi:
                            mid_tile = (lo + hi) // 2
                            if _split_prefix(lengths, left, mid_tile, capacity, fixed_weight) <= remainder:
                                lo = mid_tile + 1
                            else:
                                hi = mid_tile
                    q = left * ROWS_PER_REQUEST
                    kv = (lo - 1) * _TILE
                bounds[tid, 0] = q
                bounds[tid, 1] = kv
        tla.pipe_barrier(tla.pipes.ALL)


def _validate_dense_schedule_geometry(kvlen, cores):
    if not 1 <= cores < 64 or kvlen <= 0 or kvlen % 128:
        raise ValueError("invalid dense reference schedule geometry")


def build_dense_schedule(visible_lengths, capacity, *, cores, fixed_weight=None):
    """Return the scorer's int32 [cores+1, 2] core boundaries for 1..4096 twelve-row blocks.

    ``visible_lengths`` holds twelve row lengths per block; a block whose rows are all
    negative is padding and costs nothing.  Real blocks come first, so entry ``i``
    is core ``i``'s first ``(block_row, kv_token)`` and the last entry (the sentinel)
    is the first row after the last real block: cores never scan padding.
    """

    requests, extra = divmod(visible_lengths.numel(), ROWS_PER_REQUEST)
    if (
        visible_lengths.ndim != 1
        or not visible_lengths.is_contiguous()
        or visible_lengths.device.type != "npu"
        or visible_lengths.dtype != torch.int32
        or extra
        or not 1 <= requests <= _MAX_BLOCKS
    ):
        raise ValueError(f"expected contiguous NPU int32 visible lengths for 1-{_MAX_BLOCKS} twelve-query blocks")
    _validate_dense_schedule_geometry(capacity, cores)
    if fixed_weight is None:
        fixed_weight = _FIXED_TILE_WEIGHT
    bounds = torch.empty((cores + 1, 2), dtype=torch.int32, device=visible_lengths.device)
    args = (visible_lengths, bounds)
    device = visible_lengths.device
    key = (device, capacity, cores, int(fixed_weight))
    with metadata_device(device):
        launch = _DENSE_PREPARES.get(key)
        if launch is None:
            if len(_DENSE_PREPARES) >= _PREPARE_CACHE:
                _DENSE_PREPARES.pop(next(iter(_DENSE_PREPARES)))
            artifact = tla.compile(
                _block_schedule,
                _bind_row(torch.zeros((ROWS_PER_REQUEST * _MAX_BLOCKS,), dtype=torch.int32)),
                _bind_row(bounds),
                tla.Int32(_MAX_BLOCKS),
                tla.Int32(int(fixed_weight)),
                capacity,
                cores,
                options="--npu-arch 3510",
            )
            launch = bind_metadata_kernel(artifact, 4)
            _DENSE_PREPARES[key] = launch
        launch(*args, requests, int(fixed_weight), block_num=1, stream=metadata_stream(device))
    return bounds


_DESC_BLOCKS = 4096
_KV_STAGES = 4
_SCORE_STAGES = 3
_PAIRS = _Q // 2

_PAIR_ND2NZ = r"""
#include "kernel_operator.h"
#include "c_api/cube_datamove/cube_datamove.h"
extern "C" [aicore] __attribute__((always_inline)) void qli_pair_gm_to_l1_nd2nz(
    uint64_t dst_addr, uint64_t src_addr, int64_t page_gap, int64_t page_stride, int32_t page_kv) {
    asc_set_gm2l1_nz_para(2, 1, 512, static_cast<uint16_t>(page_kv));
    asc_copy_gm2l1_nd2nz(
        reinterpret_cast<__cbuf__ int8_t*>(dst_addr),
        reinterpret_cast<__gm__ int8_t*>(src_addr),
        64, asc_load_l2_cache_mode::NOTALLOC_KEEP,
        static_cast<uint16_t>(page_kv), 64,
        static_cast<uint64_t>(page_gap) * static_cast<uint64_t>(page_stride), false);
}
extern "C" [aicore] __attribute__((always_inline)) void qli_run_gm_to_l1_nd2nz(
    uint64_t dst_addr, uint64_t src_addr, int32_t matrix_num, int64_t page_stride, int32_t page_kv) {
    asc_set_gm2l1_nz_para(static_cast<uint16_t>(matrix_num), 1, 512, static_cast<uint16_t>(page_kv));
    asc_copy_gm2l1_nd2nz(
        reinterpret_cast<__cbuf__ int8_t*>(dst_addr),
        reinterpret_cast<__gm__ int8_t*>(src_addr),
        64, asc_load_l2_cache_mode::NOTALLOC_KEEP,
        static_cast<uint16_t>(page_kv), 64,
        static_cast<uint64_t>(page_stride), false);
}
"""


@tla.extern(source=_PAIR_ND2NZ, name="qli_pair_gm_to_l1_nd2nz")
def _pair_gm_to_l1_nd2nz(
    dst: tla.Pointer[tla.UInt8, tla.AddressSpace.l1],
    src: tla.Pointer[tla.UInt8, tla.AddressSpace.gm],
    page_gap: tla.Int64,
    page_stride: tla.Int64,
    page_kv: tla.Int32,
) -> None: ...


@tla.extern(source=_PAIR_ND2NZ, name="qli_run_gm_to_l1_nd2nz")
def _run_gm_to_l1_nd2nz(
    dst: tla.Pointer[tla.UInt8, tla.AddressSpace.l1],
    src: tla.Pointer[tla.UInt8, tla.AddressSpace.gm],
    matrix_num: tla.Int32,
    page_stride: tla.Int64,
    page_kv: tla.Int32,
) -> None: ...


_STORE_ROW = r"""
#include "kernel_operator.h"
#include "c_api/vector_datamove/vector_datamove.h"
extern "C" [aicore] __attribute__((always_inline)) void qli_store_row(
    uint64_t dst_addr, uint64_t src_addr, int32_t num_bytes) {
    asc_copy_ub2gm_align(
        reinterpret_cast<__gm__ uint16_t*>(dst_addr),
        reinterpret_cast<__ubuf__ uint16_t*>(src_addr),
        1,
        static_cast<uint32_t>(num_bytes),
        asc_store_l2_cache_mode::NOTALLOC_CLEAN,
        static_cast<uint64_t>(num_bytes),
        static_cast<uint32_t>(num_bytes));
}
"""


@tla.extern(source=_STORE_ROW, name="qli_store_row")
def _store_row(
    dst: tla.Pointer[tla.BFloat16, tla.AddressSpace.gm],
    src: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    num_bytes: tla.Int32,
) -> None: ...


_L0C2UB = r"""
#include "kernel_operator.h"
#include "c_api/cube_datamove/cube_datamove.h"
extern "C" [aicore] __attribute__((always_inline)) void qli_l0c2ub_bf16_relu(
    uint64_t dst_addr, uint64_t src_addr, int32_t owner) {
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    asc_copy_l0c2ub(
        reinterpret_cast<__ubuf__ bfloat16_t*>(dst_addr),
        reinterpret_cast<__cc__ float*>(src_addr),
        512, 64, 512, 64, static_cast<int8_t>(owner),
        asc_dual_dst_mode::DUAL_DST_DISABLE,
        asc_unit_flag_mode::ENABLE_UPDATE,
        asc_quant_mode::F322BF16,
        asc_relu_pre_mode::NORMAL,
        false, true, false, false);
}
"""


@tla.extern(source=_L0C2UB, name="qli_l0c2ub_bf16_relu")
def _l0c2ub_bf16_relu(
    dst: tla.Pointer[tla.BFloat16, tla.AddressSpace.ub],
    src: tla.Pointer[tla.Float32, tla.AddressSpace.l0c],
    owner: tla.Int32,
) -> None: ...


_MMAD_MX = r"""
#include "kernel_operator.h"
#include "c_api/cube_compute/cube_compute.h"
extern "C" [aicore] __attribute__((always_inline)) void qli_set_mmad_direction_n() {
    asc_set_mmad_direction_n();
}
extern "C" [aicore] __attribute__((always_inline)) void qli_mmad_mx(
    uint64_t c_addr, uint64_t a_addr, uint64_t b_addr) {
    asc_mmad_mx(
        reinterpret_cast<__cc__ float*>(c_addr),
        reinterpret_cast<__ca__ fp4x2_e2m1_t*>(a_addr),
        reinterpret_cast<__cb__ fp4x2_e2m1_t*>(b_addr),
        64, 128, 512,
        asc_unit_flag_mode::ENABLE_UPDATE,
        true, false, true);
}
"""


@tla.extern(source=_MMAD_MX, name="qli_set_mmad_direction_n")
def _set_mmad_direction_n() -> None: ...


@tla.extern(source=_MMAD_MX, name="qli_mmad_mx")
def _mmad_mx(
    c: tla.Pointer[tla.Float32, tla.AddressSpace.l0c],
    a: tla.Pointer[tla.Float4E2M1, tla.AddressSpace.l0a],
    b: tla.Pointer[tla.Float4E2M1, tla.AddressSpace.l0b],
) -> None: ...


@tla.jit
def _tag(ptr, m, n, dtype, tag):
    return tla.make_tensor(ptr, tla.make_layout_with_tag((m, n), dtype, tag))


@tla.jit
def _linear(ptr, count):
    return tla.make_tensor(
        ptr, tla.make_layout(tla.make_shape(count), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
    )


@tla.jit
def _score_visible(meta, row):
    return meta[row].to(tla.Int32)


@tla.jit
def _local_final_block(meta, row, token, cap):
    visible = _score_visible(meta, row)
    limit = min(visible, cap)
    final = tla.Int32(-1)
    if token < limit:
        local = (limit - 1) // 8 - token // 8
        if local >= 0 and local < _N // 8:
            final = local
    return final


@tla.jit
def _score_context(meta, request, capacity):
    context = tla.Int32(0)
    for row_off in tla.range_constexpr(0, _Q):
        v = _score_visible(meta, request * _Q + row_off)
        context = max(context, v)
    if context > capacity:
        context = tla.Int32(capacity)
    return context


@tla.jit
def _pair_contexts(meta, request):
    return (
        max(_score_visible(meta, request * _Q + 0), _score_visible(meta, request * _Q + 1)),
        max(_score_visible(meta, request * _Q + 2), _score_visible(meta, request * _Q + 3)),
        max(_score_visible(meta, request * _Q + 4), _score_visible(meta, request * _Q + 5)),
        max(_score_visible(meta, request * _Q + 6), _score_visible(meta, request * _Q + 7)),
        max(_score_visible(meta, request * _Q + 8), _score_visible(meta, request * _Q + 9)),
        max(_score_visible(meta, request * _Q + 10), _score_visible(meta, request * _Q + 11)),
    )


@tla.jit
def _local_final_limit(limit, token):
    final = tla.Int32(-1)
    if token < limit:
        local = (limit - 1) // 8 - token // 8
        if local >= 0 and local < _N // 8:
            final = local
    return final


@tla.jit
def _score_interval(meta, bounds, core, capacity, requests, cores):
    return (
        bounds[core, 0].to(tla.Int32),
        bounds[core, 1].to(tla.Int32),
        bounds[core + 1, 0].to(tla.Int32),
        bounds[core + 1, 1].to(tla.Int32),
    )


@tla.jit
def _request_interval(meta, interval, req, capacity):
    begin_q, begin_kv, end_q, end_kv = interval
    context = _score_context(meta, req, capacity)
    first = begin_kv if req * _Q == begin_q else tla.Int32(0)
    end = end_kv if req * _Q == end_q else context
    return first, end, context


@tla.jit
def _next_interval(meta, interval, req, token, capacity, num_requests):
    _, _, stop_q, _ = interval
    found_req, found_token, context = tla.Int32(num_requests), tla.Int32(0), tla.Int32(0)
    for request in tla.range(req, min(stop_q // _Q + 1, num_requests)):
        if found_req == num_requests:
            low, high, req_context = _request_interval(meta, interval, request, capacity)
            start = max(token, low) if request == req else low
            if start < high:
                found_req, found_token, context = request, start, req_context
    return found_req, found_token, context


@tla.jit
def _page_pair_rows(ptr, width, row_stride):
    return tla.make_tensor(
        ptr, tla.make_layout(tla.make_shape(2, width), tla.make_stride(row_stride, 1), layoutTag=tla.arch.RowMajor)
    )


@tla.jit
def _page_rows(ptr, nrows, width, row_stride):
    return tla.make_tensor(
        ptr, tla.make_layout(tla.make_shape(nrows, width), tla.make_stride(row_stride, 1), layoutTag=tla.arch.RowMajor)
    )


@tla.jit
def _pages4(table, req, base, context, pages, physical_pages, page_kv):
    return (
        _page(table, req, base, context, pages, physical_pages, page_kv),
        _page(table, req, base + 1, context, pages, physical_pages, page_kv),
        _page(table, req, base + 2, context, pages, physical_pages, page_kv),
        _page(table, req, base + 3, context, pages, physical_pages, page_kv),
    )


@tla.jit
def _pages8(table, req, base, context, pages, physical_pages, page_kv):
    return (
        _page(table, req, base, context, pages, physical_pages, page_kv),
        _page(table, req, base + 1, context, pages, physical_pages, page_kv),
        _page(table, req, base + 2, context, pages, physical_pages, page_kv),
        _page(table, req, base + 3, context, pages, physical_pages, page_kv),
        _page(table, req, base + 4, context, pages, physical_pages, page_kv),
        _page(table, req, base + 5, context, pages, physical_pages, page_kv),
        _page(table, req, base + 6, context, pages, physical_pages, page_kv),
        _page(table, req, base + 7, context, pages, physical_pages, page_kv),
    )


@tla.jit
def _masks_from_pages(ps, npages):
    valid = tla.Int32(0)
    for i in tla.range_constexpr(0, npages):
        if ps[i] >= 0:
            valid = valid | (1 << i)
    # Page copies below always preserve logical order, so no output swap is needed.
    return valid, tla.Int32(0)


@tla.jit
def _page_masks(table, req, token, context, pages, physical_pages, page_kv, npages):
    base = token // page_kv
    if tla.const_expr(npages == 8):
        valid, reversed_pairs = _masks_from_pages(_pages8(table, req, base, context, pages, physical_pages, page_kv), 8)
    else:
        valid, reversed_pairs = _masks_from_pages(_pages4(table, req, base, context, pages, physical_pages, page_kv), 4)
    return valid, reversed_pairs


@tla.jit
def _cube_copy_tile(kl_slot, kb, k_base, ps, npages, page_kv, page_stride_bytes):
    contiguous = tla.Int32(1)
    if ps[0] < 0:
        contiguous = tla.Int32(0)
    for i in tla.range_constexpr(1, npages):
        if ps[i] < 0:
            contiguous = tla.Int32(0)
        if ps[i] != ps[i - 1] + 1:
            contiguous = tla.Int32(0)
    if contiguous != 0:
        src = k_base + ps[0] * page_stride_bytes
        dst = tla.recast_ptr(kl_slot, dtype=tla.UInt8)
        _run_gm_to_l1_nd2nz(dst, src, tla.Int32(npages), tla.Int64(page_stride_bytes), tla.Int32(page_kv))
    else:
        for pair in tla.range_constexpr(0, npages // 2):
            p0 = ps[2 * pair]
            p1 = ps[2 * pair + 1]
            if p0 >= 0 and p1 >= 0 and p0 < p1:
                src = k_base + p0 * page_stride_bytes
                dst = tla.recast_ptr(kl_slot, dtype=tla.UInt8) + pair * (2 * page_kv * 32)
                _pair_gm_to_l1_nd2nz(
                    dst,
                    src,
                    (p1 - p0).to(tla.Int64),
                    tla.Int64(page_stride_bytes),
                    tla.Int32(page_kv),
                )
            else:
                if p0 >= 0:
                    dst = tla.tile_view(kb, tla.make_shape(_D, page_kv), tla.make_coord(0, 2 * pair))
                    src = _tag(
                        tla.recast_ptr(k_base + p0 * page_stride_bytes, dtype=tla.Float4E2M1),
                        _D,
                        page_kv,
                        tla.Float4E2M1,
                        tla.arch.ColumnMajor,
                    )
                    tla.copy(dst, src)
                if p1 >= 0:
                    dst1 = tla.tile_view(kb, tla.make_shape(_D, page_kv), tla.make_coord(0, 2 * pair + 1))
                    src1 = _tag(
                        tla.recast_ptr(k_base + p1 * page_stride_bytes, dtype=tla.Float4E2M1),
                        _D,
                        page_kv,
                        tla.Float4E2M1,
                        tla.arch.ColumnMajor,
                    )
                    tla.copy(dst1, src1)


@tla.jit
def _scale_copy_pages(scales_ptr, raw, ps, npages, scale_stride_words, page_kv):
    contiguous = tla.Int32(1)
    if ps[0] < 0:
        contiguous = tla.Int32(0)
    for i in tla.range_constexpr(1, npages):
        if ps[i] < 0:
            contiguous = tla.Int32(0)
        if ps[i] != ps[i - 1] + 1:
            contiguous = tla.Int32(0)
    if contiguous != 0:
        src = _page_rows(scales_ptr + ps[0] * scale_stride_words, npages, page_kv, scale_stride_words)
        dst = _page_rows(raw, npages, page_kv, page_kv)
        tla.copy(dst, src)
    else:
        for pair in tla.range_constexpr(0, npages // 2):
            p0 = ps[2 * pair]
            p1 = ps[2 * pair + 1]
            if p0 >= 0 and p1 >= 0 and p0 < p1:
                src = _page_pair_rows(scales_ptr + p0 * scale_stride_words, page_kv, (p1 - p0) * scale_stride_words)
                dst = _page_pair_rows(raw + 2 * pair * page_kv, page_kv, page_kv)
                tla.copy(dst, src)
            else:
                if p0 >= 0:
                    dst = _tag(raw + (2 * pair) * page_kv, 1, page_kv, tla.Int32, tla.arch.RowMajor)
                    src = _tag(scales_ptr + p0 * scale_stride_words, 1, page_kv, tla.Int32, tla.arch.RowMajor)
                    tla.copy(dst, src)
                if p1 >= 0:
                    dst1 = _tag(raw + (2 * pair + 1) * page_kv, 1, page_kv, tla.Int32, tla.arch.RowMajor)
                    src1 = _tag(scales_ptr + p1 * scale_stride_words, 1, page_kv, tla.Int32, tla.arch.RowMajor)
                    tla.copy(dst1, src1)


@tla.jit
def _scale_load(
    scales_ptr,
    raw,
    table,
    req,
    token,
    context,
    pages,
    physical_pages,
    scale_stride_words,
    page_kv,
    npages,
    row_map,
):
    req = row_map[req * _Q].to(tla.Int32)
    base_page = token // page_kv
    if tla.const_expr(npages == 8):
        _scale_copy_pages(
            scales_ptr,
            raw,
            _pages8(table, req, base_page, context, pages, physical_pages, page_kv),
            8,
            scale_stride_words,
            page_kv,
        )
    else:
        _scale_copy_pages(
            scales_ptr,
            raw,
            _pages4(table, req, base_page, context, pages, physical_pages, page_kv),
            4,
            scale_stride_words,
            page_kv,
        )


_SCALE_PACK = r"""
#include "kernel_operator.h"
using namespace AscendC;
using namespace AscendC::Reg;

extern "C" [aicore] __attribute__((always_inline)) void qli_pack_scales(
    uint64_t raw_addr, int32_t count) {
    auto scales = reinterpret_cast<__ubuf__ int16_t*>(raw_addr);
    auto all = CreateMask<int16_t, MaskPattern::ALL>();
    RegTensor<int16_t> lane, low, pair, bits, high;
    Arange(lane, static_cast<int16_t>(0));
    Duplicate(bits, static_cast<int16_t>(15), all);
    And(low, lane, bits, all);
    ShiftLefts(low, low, static_cast<int16_t>(1), all);
    Duplicate(bits, static_cast<int16_t>(16), all);
    And(pair, lane, bits, all);
    ShiftRights(pair, pair, static_cast<int16_t>(4), all);
    Duplicate(bits, static_cast<int16_t>(-32), all);
    And(high, lane, bits, all);
    Add(low, low, pair, all);
    Add(low, low, high, all);
    auto offsets = reinterpret_cast<RegTensor<uint16_t>&>(low);
    for (uint32_t offset = 0; offset < static_cast<uint32_t>(count); offset += 128) {
        RegTensor<int16_t> src, dst;
        LoadAlign(src, scales + offset);
        Gather(dst, src, offsets);
        StoreAlign(scales + offset, dst, all);
    }
}
"""


@tla.extern(source=_SCALE_PACK, name="qli_pack_scales")
def _pack_scales(raw: tla.Pointer[tla.UInt8, tla.AddressSpace.ub], count: tla.Int32) -> None: ...


@tla.jit
def _scale_pack(raw):
    with tla.vec.func(mode="simd"):
        _pack_scales(tla.recast_ptr(raw, dtype=tla.UInt8), tla.Int32(2 * _N))


@tla.jit
def _copy_fix(c, target_ptr, owner, handoff, stage):
    if owner == 0:
        if stage == 0:
            tla.cross_core_wait_flag(handoff, tla.pipes.FIX, aiv_id=0)
        _l0c2ub_bf16_relu(target_ptr, c.ptr, tla.Int32(0))
        tla.cross_core_set_flag(handoff, tla.pipes.FIX, aiv_id=0)
    else:
        if stage == 0:
            tla.cross_core_wait_flag(handoff, tla.pipes.FIX, aiv_id=1)
        _l0c2ub_bf16_relu(target_ptr, c.ptr, tla.Int32(1))
        tla.cross_core_set_flag(handoff, tla.pipes.FIX, aiv_id=1)


@tla.jit
def _wait_score(flag, lane):
    if lane == 0:
        tla.cross_core_wait_flag(flag, tla.pipes.VECTOR, aiv_id=0)
    else:
        tla.cross_core_wait_flag(flag, tla.pipes.VECTOR, aiv_id=1)


@tla.jit
def _return_score(flag, lane):
    if lane == 0:
        tla.cross_core_set_flag(flag, tla.pipes.VECTOR, aiv_id=0)
    else:
        tla.cross_core_set_flag(flag, tla.pipes.VECTOR, aiv_id=1)


@tla.jit
def _reduce_batch(
    weights,
    dots,
    reduced,
    block_reduced,
    block_scratch,
    meta,
    cap,
    weights_ub,
    desc,
    batch,
    weight_rows,
    score,
    lane,
    loaded,
    weights_free,
    npages,
    page_kv,
    row_map,
):
    # MTE2 must not replace the previous batch's weights while SIMD reads them.
    tla.wait_flag(weights_free)
    # weight_rows mirrors the pinned consumer's per-slot query memory; a slot that already holds this pair skips the reload.
    for i in tla.range_constexpr(0, _SCORE_STAGES):
        if i < batch:
            row = desc[i][0]
            if weight_rows[i] != row:
                for row_off in tla.range_constexpr(0, 2):
                    source = row_map[row + row_off].to(tla.Int32) * _H
                    wg = tla.make_tensor(
                        weights.ptr + source,
                        tla.make_layout(tla.make_shape(1, _H), tla.make_stride(_H, 1)),
                    )
                    wu = tla.make_tensor(
                        weights_ub + i * _M + row_off * _H,
                        tla.make_layout(tla.make_shape(1, _H), tla.make_stride(_H, 1)),
                    )
                    tla.copy(wu, wg)
                weight_rows[i] = row
    tla.set_flag(loaded)
    tla.wait_flag(loaded)
    for i in tla.range_constexpr(0, _SCORE_STAGES):
        if i < batch:
            _wait_score(score, lane)
    for i in tla.range_constexpr(0, _SCORE_STAGES):
        if i < batch:
            row, token, valid, swaps = desc[i]
            scorebuf = dots + i * _M * _N
            line = reduced + i * 2 * _N
            bline = block_reduced + i * 2 * (_N // 8)
            wptr = weights_ub + i * _M
            limit0 = min(_score_visible(meta, row), cap)
            limit1 = min(_score_visible(meta, row + 1), cap)
            final0 = _local_final_limit(limit0, token)
            final1 = _local_final_limit(limit1, token)
            active_mask = tla.Int32(0)
            if token < limit0:
                active_mask = active_mask | 1
            if token < limit1:
                active_mask = active_mask | 2
            # Reduce each query in the epilogue VF (page64 processes one query at a
            # time to stay register-resident), restore logical page order on store,
            # and fuse the 8-token block maximum into the same VF.
            if tla.const_expr(page_kv == 64):
                with tla.vec.func(mode="simd"):
                    qli_dense_reduce_wide64(scorebuf, wptr, line, valid, swaps, active_mask)
                    qli_block_max_2x512(line, bline, block_scratch, final0, final1, active_mask)
            else:
                with tla.vec.func(mode="simd"):
                    qli_dense_reduce_pair_wide(scorebuf, wptr, line, valid, swaps)
                    qli_block_max_2x512(line, bline, block_scratch, final0, final1, active_mask)
    tla.set_flag(weights_free)


@tla.jit
def _write_batch(logits, blocks, meta, reduced, block_reduced, desc, batch, row_map):
    cap = logits.origin_shape[1]
    block_cap = cap // 8
    for i in tla.range_constexpr(0, _SCORE_STAGES):
        if i < batch:
            row, token, valid, swaps = desc[i]
            for query_row in tla.range_constexpr(0, 2):
                visible = _score_visible(meta, row + query_row)
                limit = min(visible, cap)
                if token < limit:
                    width = min(_N, limit - token)
                    target = row_map[row + query_row].to(tla.Int64)
                    ptr = logits.ptr + target * tla.Int64(cap) + token.to(tla.Int64)
                    _store_row(ptr, reduced + (i * 2 + query_row) * _N, width * 2)
                    block_width = min(_N // 8, (min(limit, token + _N) + 7) // 8 - token // 8)
                    block_ptr = blocks.ptr + target * tla.Int64(block_cap) + (token // 8).to(tla.Int64)
                    _store_row(
                        block_ptr,
                        block_reduced + (i * 2 + query_row) * (_N // 8),
                        block_width * 2,
                    )


@tla.jit
def _consume_batch(
    out,
    blocks,
    meta,
    w,
    dots,
    reduced,
    block_reduced,
    block_scratch,
    cap,
    weights_ub,
    desc,
    count,
    previous,
    pending,
    weight_rows,
    bank,
    score,
    lane,
    wr,
    wf,
    lr,
    lr2,
    saved,
    npages,
    page_kv,
    row_map,
):
    stride = _SCORE_STAGES * 2 * _N
    block_stride = _SCORE_STAGES * 2 * (_N // 8)
    tla.wait_flag(saved)
    tla.set_flag(lr)
    _reduce_batch(
        w,
        dots,
        reduced + bank * stride,
        block_reduced + bank * block_stride,
        block_scratch,
        meta,
        cap,
        weights_ub,
        desc,
        count,
        weight_rows,
        score,
        lane,
        wr,
        wf,
        npages,
        page_kv,
        row_map,
    )
    # The score buffer is free as soon as the VF has consumed it; return its
    # credit on the VECTOR pipe so AIC's next FIX does not wait for MTE3 stores.
    _return_score(score, lane)
    tla.wait_flag(lr)
    if pending != 0:
        _write_batch(
            out,
            blocks,
            meta,
            reduced + (bank ^ 1) * stride,
            block_reduced + (bank ^ 1) * block_stride,
            previous,
            pending,
            row_map,
        )
    tla.set_flag(saved)


@tla.kernel
def _dense_score(
    q: tla.Tensor,
    k: tla.Tensor,
    w: tla.Tensor,
    qs: tla.Tensor,
    ks: tla.Tensor,
    table: tla.Tensor,
    lengths: tla.Tensor,
    bounds: tla.Tensor,
    row_map: tla.Tensor,
    out: tla.Tensor,
    blocks: tla.Tensor,
    cores: tla.Constexpr[int],
    physical_pages: tla.Constexpr[int],
    page_stride_words: tla.Constexpr[int],
    scale_offset_words: tla.Constexpr[int],
    scale_stride_words: tla.Constexpr[int],
    fused_kv: tla.Constexpr[bool],
    page_kv: tla.Constexpr[int],
):
    num_requests, pages = table.origin_shape
    num_requests = bounds[cores, 0].to(tla.Int32) // _Q
    npages = _N // page_kv
    capacity = pages * page_kv
    page_stride_bytes = page_stride_words * 4
    k_base = tla.recast_ptr(k.ptr, dtype=tla.UInt8)
    if tla.const_expr(fused_kv):
        scales_ptr = tla.recast_ptr(k.ptr, dtype=tla.Int32) + scale_offset_words
    else:
        scales_ptr = tla.recast_ptr(ks.ptr, dtype=tla.Int32)
    core = tla.arch.block_idx()
    fp4, sf, f32, bf16 = tla.Float4E2M1, tla.Float8E8M0, tla.Float32, tla.BFloat16
    ql = (
        tla.allocate(_Q * _H * _D, fp4, tla.AddressSpace.l1, 512),
        tla.allocate(_Q * _H * _D, fp4, tla.AddressSpace.l1, 512),
    )
    sl = (
        tla.allocate(_Q * _H * _S, sf, tla.AddressSpace.l1, 512),
        tla.allocate(_Q * _H * _S, sf, tla.AddressSpace.l1, 512),
    )
    # Each twelve-row block holds six two-row Q tiles in each of two L0A banks.
    a = tuple(tla.allocate(_M * _D, fp4, tla.AddressSpace.l0a, 512) for _ in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11))
    resident = tuple(_tag(ptr, _M, _D, fp4, tla.arch.zN) for ptr in a)
    kl = (
        tla.allocate(_N * _D, fp4, tla.AddressSpace.l1, 512),
        tla.allocate(_N * _D, fp4, tla.AddressSpace.l1, 512),
        tla.allocate(_N * _D, fp4, tla.AddressSpace.l1, 512),
        tla.allocate(_N * _D, fp4, tla.AddressSpace.l1, 512),
    )
    scales = tla.allocate(_KV_STAGES * _N, tla.Int32, tla.AddressSpace.l1, 512)
    raw = tla.allocate(2 * _N, tla.Int32, tla.AddressSpace.ub, 256)
    bs = (
        _tag(tla.allocate(_N * _D, fp4, tla.AddressSpace.l0b, 512), _D, _N, fp4, tla.arch.nZ),
        _tag(tla.allocate(_N * _D, fp4, tla.AddressSpace.l0b, 512), _D, _N, fp4, tla.arch.nZ),
    )
    c0 = _tag(tla.allocate(_M * _N, f32, tla.AddressSpace.l0c, 1024), _M, _N, f32, tla.arch.L0Clayout)
    c1 = _tag(tla.allocate(_M * _N, f32, tla.AddressSpace.l0c, 1024), _M, _N, f32, tla.arch.L0Clayout)
    dots = tla.allocate(_SCORE_STAGES * _M * _N, bf16, tla.AddressSpace.ub, 256)
    reduced = tla.allocate(2 * _SCORE_STAGES * 2 * _N, bf16, tla.AddressSpace.ub, 256)
    block_reduced = tla.allocate(2 * _SCORE_STAGES * 2 * (_N // 8), bf16, tla.AddressSpace.ub, 256)
    block_scratch = tla.allocate(2 * (_N // 8), f32, tla.AddressSpace.ub, 256)
    weights_ub = tla.allocate(_SCORE_STAGES * _M, bf16, tla.AddressSpace.ub, 32)
    weight_rows = tla.make_tensor(
        tla.allocate(_SCORE_STAGES, tla.Int32, tla.AddressSpace.ub, 32),
        tla.make_layout(tla.make_shape(_SCORE_STAGES), tla.make_stride(1)),
    )
    sf0 = tla.cross_flag("sf0", mode=4)
    sf1 = tla.cross_flag("sf1", mode=4)
    sf2 = tla.cross_flag("sf2", mode=4)
    sf3 = tla.cross_flag("sf3", mode=4)
    sf_slots = (sf0, sf1, sf2, sf3)
    score = tla.cross_flag("score", mode=4)
    qr = tuple(tla.flag(f"q_ready{i}", tla.pipes.MTE2, tla.pipes.MTE1) for i in (0, 1))
    qf = tuple(tla.flag(f"q_free{i}", tla.pipes.MTE1, tla.pipes.MTE2) for i in (0, 1))
    ar = tuple(tla.flag(f"a_ready{i}", tla.pipes.MTE1, tla.pipes.CUBE) for i in (0, 1))
    af = tuple(tla.flag(f"a_free{i}", tla.pipes.CUBE, tla.pipes.MTE1) for i in (0, 1, 2, 3))
    kr = tuple(tla.flag(f"k_ready{i}", tla.pipes.MTE2, tla.pipes.MTE1) for i in (0, 1, 2, 3))
    kf = tuple(tla.flag(f"k_free{i}", tla.pipes.MTE1, tla.pipes.MTE2) for i in (0, 1, 2, 3))
    br = tuple(tla.flag(f"b_ready{i}", tla.pipes.MTE1, tla.pipes.CUBE) for i in (0, 1))
    bf = tuple(tla.flag(f"b_free{i}", tla.pipes.CUBE, tla.pipes.MTE1) for i in (0, 1))
    sr0 = tla.flag("sf_raw0", tla.pipes.MTE2, tla.pipes.VECTOR)
    sr1 = tla.flag("sf_raw1", tla.pipes.MTE2, tla.pipes.VECTOR)
    sc0 = tla.flag("sf_pack0", tla.pipes.VECTOR, tla.pipes.MTE3)
    sc1 = tla.flag("sf_pack1", tla.pipes.VECTOR, tla.pipes.MTE3)
    sd0 = tla.flag("sf_done0", tla.pipes.MTE3, tla.pipes.MTE2)
    sd1 = tla.flag("sf_done1", tla.pipes.MTE3, tla.pipes.MTE2)
    sr, sc, sd = (sr0, sr1), (sc0, sc1), (sd0, sd1)
    wr = tla.flag("weights", tla.pipes.MTE2, tla.pipes.VECTOR)
    wf = tla.flag("weights_free", tla.pipes.VECTOR, tla.pipes.MTE2)
    lr = tla.flag("logits", tla.pipes.VECTOR, tla.pipes.MTE3)
    lr2 = tla.flag("logits_done", tla.pipes.VECTOR, tla.pipes.MTE3)
    saved = tla.flag("logits_saved", tla.pipes.MTE3, tla.pipes.VECTOR)
    meta = lengths
    cap = out.origin_shape[1]
    interval = _score_interval(meta, bounds, core, capacity, num_requests, cores)
    start_q, start_kv, stop_q, _ = interval
    stop_req = min(stop_q // _Q + 1, num_requests)

    with tla.cube():
        _set_mmad_direction_n()
        q_heads = table.origin_shape[0] * _Q * _H
        zero = core - core
        qscales = tla.make_tensor(
            qs.ptr,
            tla.make_layout(
                tla.make_shape((1, q_heads), (2, 2)),
                tla.make_stride((zero, _S), (1, 2)),
                origin_shape=tla.make_shape(q_heads, _S),
                layoutTag=tla.arch.RowMajorMxScaleA,
            ),
        )
        for slot in tla.range_constexpr(0, _KV_STAGES):
            tla.cross_core_set_flag(sf_slots[slot], tla.pipes.MTE1, aiv_id=(slot ^ 1) & 1)
        for a_slot in tla.range_constexpr(0, 4):
            tla.set_flag(af[a_slot])
        for q_slot in tla.range_constexpr(0, 2):
            tla.set_flag(qf[q_slot])
        for k_slot in tla.range_constexpr(0, _KV_STAGES):
            tla.set_flag(kf[k_slot])
        for b_slot in tla.range_constexpr(0, 2):
            tla.set_flag(bf[b_slot])
        q_stage, kv_stage, active = tla.Int32(0), tla.Int32(0), tla.Int32(0)
        for req in tla.range(start_q // _Q, stop_req):
            low, high, context = _request_interval(meta, interval, req, capacity)
            if low < high:
                c_pvs = _pair_contexts(meta, req)
                table_row = row_map[req * _Q].to(tla.Int32)
                for bank in tla.range_constexpr(0, 2):
                    if bank == q_stage:
                        tla.wait_flag(qf[bank])
                        qb = _tag(ql[bank], _Q * _H, _D, fp4, tla.arch.zN)
                        sb = _tag(sl[bank], _Q * _H, _S, sf, tla.arch.zZMxScale)
                        for pair in tla.range_constexpr(0, _PAIRS):
                            if c_pvs[pair] > low:
                                for row_off in tla.range_constexpr(0, 2):
                                    row_index = 2 * pair + row_off
                                    source = row_map[req * _Q + row_index].to(tla.Int32)
                                    q_src = tla.tile_view(q, tla.make_shape(_H, _D), tla.make_coord(source, 0))
                                    s_src = tla.tile_view(qscales, tla.make_shape(_H, _S), tla.make_coord(source, 0))
                                    q_dst = tla.tile_view(qb, tla.make_shape(_H, _D), tla.make_coord(row_index, 0))
                                    s_dst = tla.tile_view(sb, tla.make_shape(_H, _S), tla.make_coord(row_index, 0))
                                    tla.copy(q_dst, q_src)
                                    tla.copy(s_dst, s_src)
                        tla.set_flag(qr[bank])
                        tla.wait_flag(qr[bank])
                        tla.wait_flag(af[bank * 2])
                        tla.wait_flag(af[bank * 2 + 1])
                        for pair in tla.range_constexpr(0, _PAIRS):
                            if c_pvs[pair] > low:
                                aq = resident[bank * _PAIRS + pair]
                                q_tile = tla.tile_view(qb, tla.make_shape(_M, _D), tla.make_coord(pair, 0))
                                s_tile = tla.tile_view(sb, tla.make_shape(_M, _S), tla.make_coord(pair, 0))
                                tla.copy(aq, q_tile, scale=s_tile)
                        tla.set_flag(ar[bank])
                        tla.wait_flag(ar[bank])
                for token in tla.range(low, high, _N):
                    for slot in tla.range_constexpr(0, _KV_STAGES):
                        if slot == kv_stage:
                            tla.wait_flag(kf[slot])
                            kb = _tag(kl[slot], _D, _N, fp4, tla.arch.nZ)
                            base_page = token // page_kv
                            if tla.const_expr(npages == 8):
                                _cube_copy_tile(
                                    kl[slot],
                                    kb,
                                    k_base,
                                    _pages8(table, table_row, base_page, context, pages, physical_pages, page_kv),
                                    8,
                                    page_kv,
                                    page_stride_bytes,
                                )
                            else:
                                _cube_copy_tile(
                                    kl[slot],
                                    kb,
                                    k_base,
                                    _pages4(table, table_row, base_page, context, pages, physical_pages, page_kv),
                                    4,
                                    page_kv,
                                    page_stride_bytes,
                                )
                            tla.set_flag(kr[slot])
                            tla.wait_flag(kr[slot])
                            tla.wait_flag(bf[slot & 1])
                            tla.cross_core_wait_flag(sf_slots[slot], tla.pipes.MTE1, aiv_id=(slot ^ 1) & 1)
                            sb = _tag(tla.recast_ptr(scales + slot * _N, dtype=sf), _S, _N, sf, tla.arch.nNMxScale)
                            tla.copy(bs[slot & 1], kb, scale=sb)
                            tla.cross_core_set_flag(sf_slots[slot], tla.pipes.MTE1, aiv_id=(slot ^ 1) & 1)
                            tla.set_flag(br[slot & 1])
                            tla.wait_flag(br[slot & 1])
                    for pair_index in tla.range_constexpr(0, _PAIRS):
                        if token < c_pvs[pair_index]:
                            owner = ((active + _SCORE_STAGES - 1) // _SCORE_STAGES) & 1
                            stage = max(active - 1, 0) % _SCORE_STAGES
                            target = dots + stage * _M * _N
                            for q_bank in tla.range_constexpr(0, 2):
                                if q_bank == q_stage:
                                    aq = resident[q_bank * _PAIRS + pair_index]
                                    for b_idx in tla.range_constexpr(0, 2):
                                        if (kv_stage & 1) == b_idx:
                                            if active % 2 == 0:
                                                _mmad_mx(c0.ptr, aq.ptr, bs[b_idx].ptr)
                                                _copy_fix(c0, target, owner, score, stage)
                                            else:
                                                _mmad_mx(c1.ptr, aq.ptr, bs[b_idx].ptr)
                                                _copy_fix(c1, target, owner, score, stage)
                            active += 1
                    for retire in tla.range_constexpr(0, _KV_STAGES):
                        if retire == kv_stage:
                            tla.set_flag(bf[retire & 1])
                            tla.set_flag(kf[retire])
                    kv_stage = (kv_stage + 1) % _KV_STAGES
                for q_done in tla.range_constexpr(0, 2):
                    if q_done == q_stage:
                        tla.set_flag(af[q_done * 2])
                        tla.set_flag(af[q_done * 2 + 1])
                        tla.set_flag(qf[q_done])
                q_stage = q_stage ^ 1
        for a_drain in tla.range_constexpr(0, 4):
            tla.wait_flag(af[a_drain])
        for q_drain in tla.range_constexpr(0, 2):
            tla.wait_flag(qf[q_drain])
        for k_drain in tla.range_constexpr(0, _KV_STAGES):
            tla.wait_flag(kf[k_drain])
        for b_drain in tla.range_constexpr(0, 2):
            tla.wait_flag(bf[b_drain])
        tla.cross_core_wait_flag(score, tla.pipes.FIX, aiv_id=0)
        tla.cross_core_wait_flag(score, tla.pipes.FIX, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        lane = tla.arch.sub_block_idx()
        _return_score(score, lane)
        sf_req = start_q // _Q
        sf_token = start_kv
        sf_context = tla.Int32(0)
        # Begin by filling the four scale slots using the independent cursor.
        for seed in tla.range_constexpr(0, _KV_STAGES):
            sf_req, sf_token, sf_context = _next_interval(meta, interval, sf_req, sf_token, capacity, num_requests)
            if sf_req < num_requests and lane == ((seed ^ 1) & 1):
                ptr = raw + (seed // 2) * _N
                _scale_load(
                    scales_ptr,
                    ptr,
                    table,
                    sf_req,
                    sf_token,
                    sf_context,
                    pages,
                    physical_pages,
                    scale_stride_words,
                    page_kv,
                    npages,
                    row_map,
                )
                tla.set_flag(sr[seed // 2])
            sf_token += _N
        for prime in tla.range_constexpr(0, _KV_STAGES):
            if lane == ((prime ^ 1) & 1):
                # Empty slots are identified from the same core boundaries.
                p_req = start_q // _Q
                p_token = start_kv
                for step in tla.range_constexpr(0, prime + 1):
                    p_req, p_token, p_ctx = _next_interval(meta, interval, p_req, p_token, capacity, num_requests)
                    p_token += _N
                if p_req < num_requests:
                    _publish_scale(raw, scales, prime, sf_slots, sr, sc, sd)
                else:
                    tla.set_flag(sd[prime // 2])
        active_tiles, stage, count = tla.Int32(0), tla.Int32(0), tla.Int32(0)
        r0, r1, r2 = tla.Int32(0), tla.Int32(0), tla.Int32(0)
        t0, t1, t2 = tla.Int32(0), tla.Int32(0), tla.Int32(0)
        v0, v1, v2 = tla.Int32(0), tla.Int32(0), tla.Int32(0)
        x0, x1, x2 = tla.Int32(0), tla.Int32(0), tla.Int32(0)
        p0, p1, p2 = tla.Int32(0), tla.Int32(0), tla.Int32(0)
        for slot in tla.range_constexpr(0, _SCORE_STAGES):
            weight_rows[slot] = tla.Int32(-1)
        k0, k1, k2 = tla.Int32(0), tla.Int32(0), tla.Int32(0)
        xq0, xq1, xq2 = tla.Int32(0), tla.Int32(0), tla.Int32(0)
        u0r, u0t, u0v, u0x = tla.Int32(0), tla.Int32(0), tla.Int32(0), tla.Int32(0)
        u1r, u1t, u1v, u1x = tla.Int32(0), tla.Int32(0), tla.Int32(0), tla.Int32(0)
        do_flush, flush_count = tla.Int32(0), tla.Int32(0)
        pending, bank = tla.Int32(0), tla.Int32(0)
        tla.set_flag(saved)
        tla.set_flag(wf)
        for request in tla.range(start_q // _Q, stop_req):
            first, end, ctx = _request_interval(meta, interval, request, capacity)
            v_pvs = _pair_contexts(meta, request)
            req_table_row = row_map[request * _Q].to(tla.Int32)
            for kv in tla.range(first, end, _N):
                sf_req, sf_token, sf_context = _next_interval(meta, interval, sf_req, sf_token, capacity, num_requests)
                if sf_req < num_requests:
                    for fetch in tla.range_constexpr(0, _KV_STAGES):
                        if stage == fetch and lane == ((fetch ^ 1) & 1):
                            tla.wait_flag(sd[fetch // 2])
                            _scale_load(
                                scales_ptr,
                                raw + fetch // 2 * _N,
                                table,
                                sf_req,
                                sf_token,
                                sf_context,
                                pages,
                                physical_pages,
                                scale_stride_words,
                                page_kv,
                                npages,
                                row_map,
                            )
                            tla.set_flag(sr[fetch // 2])
                valid, swaps = _page_masks(table, req_table_row, kv, ctx, pages, physical_pages, page_kv, npages)
                for tile in tla.range_constexpr(0, _PAIRS):
                    row0 = request * _Q + tile * 2
                    if kv < v_pvs[tile]:
                        who = ((active_tiles + _SCORE_STAGES - 1) // _SCORE_STAGES) & 1
                        if who == lane:
                            if do_flush == 0:
                                if count == 0:
                                    r0, t0, v0, x0 = row0, kv, valid, swaps
                                elif count == 1:
                                    r1, t1, v1, x1 = row0, kv, valid, swaps
                                else:
                                    r2, t2, v2, x2 = row0, kv, valid, swaps
                                count += 1
                                if count == _SCORE_STAGES or active_tiles == 0:
                                    do_flush = tla.Int32(1)
                                    flush_count = count
                                    count = tla.Int32(0)
                            else:
                                if count == 0:
                                    u0r, u0t, u0v, u0x = row0, kv, valid, swaps
                                else:
                                    u1r, u1t, u1v, u1x = row0, kv, valid, swaps
                                count += 1
                        active_tiles += 1
                if do_flush != 0:
                    _consume_batch(
                        out,
                        blocks,
                        meta,
                        w,
                        dots,
                        reduced,
                        block_reduced,
                        block_scratch,
                        cap,
                        weights_ub,
                        ((r0, t0, v0, x0), (r1, t1, v1, x1), (r2, t2, v2, x2)),
                        flush_count,
                        ((p0, k0, v0, xq0), (p1, k1, v1, xq1), (p2, k2, v2, xq2)),
                        pending,
                        weight_rows,
                        bank,
                        score,
                        lane,
                        wr,
                        wf,
                        lr,
                        lr2,
                        saved,
                        npages,
                        page_kv,
                        row_map,
                    )
                    p0, p1, p2 = r0, r1, r2
                    k0, k1, k2 = t0, t1, t2
                    xq0, xq1, xq2 = x0, x1, x2
                    pending = flush_count
                    bank = bank ^ 1
                    if count == 1:
                        r0, t0, v0, x0 = u0r, u0t, u0v, u0x
                    elif count == 2:
                        r0, t0, v0, x0 = u0r, u0t, u0v, u0x
                        r1, t1, v1, x1 = u1r, u1t, u1v, u1x
                    do_flush = tla.Int32(0)
                    flush_count = tla.Int32(0)
                if sf_req < num_requests:
                    for publish in tla.range_constexpr(0, _KV_STAGES):
                        if stage == publish and lane == ((publish ^ 1) & 1):
                            _publish_scale(raw, scales, publish, sf_slots, sr, sc, sd)
                sf_token += _N
                stage = (stage + 1) % _KV_STAGES
        if count != 0:
            _consume_batch(
                out,
                blocks,
                meta,
                w,
                dots,
                reduced,
                block_reduced,
                block_scratch,
                cap,
                weights_ub,
                ((r0, t0, v0, x0), (r1, t1, v1, x1), (r2, t2, v2, x2)),
                count,
                ((p0, k0, v0, xq0), (p1, k1, v1, xq1), (p2, k2, v2, xq2)),
                pending,
                weight_rows,
                bank,
                score,
                lane,
                wr,
                wf,
                lr,
                lr2,
                saved,
                npages,
                page_kv,
                row_map,
            )
            p0, p1, p2 = r0, r1, r2
            k0, k1, k2 = t0, t1, t2
            xq0, xq1, xq2 = x0, x1, x2
            pending, bank = count, bank ^ 1
        tla.wait_flag(wf)
        tla.wait_flag(saved)
        if pending != 0:
            tla.set_flag(lr)
            tla.wait_flag(lr)
            _write_batch(
                out,
                blocks,
                meta,
                reduced + (bank ^ 1) * _SCORE_STAGES * 2 * _N,
                block_reduced + (bank ^ 1) * _SCORE_STAGES * 2 * (_N // 8),
                ((p0, k0, v0, xq0), (p1, k1, v1, xq1), (p2, k2, v2, xq2)),
                pending,
                row_map,
            )
        for drain in tla.range_constexpr(0, _KV_STAGES):
            if lane == ((drain ^ 1) & 1):
                tla.cross_core_wait_flag(sf_slots[drain], tla.pipes.MTE3, aiv_id=(drain ^ 1) & 1)
                tla.wait_flag(sd[drain // 2])
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _publish_scale(raw, l1, slot, sf_slots, ready, packed, done):
    bank = slot // 2
    ptr = raw + bank * _N
    tla.wait_flag(ready[bank])
    _scale_pack(ptr)
    tla.set_flag(packed[bank])
    tla.wait_flag(packed[bank])
    tla.cross_core_wait_flag(sf_slots[slot], tla.pipes.MTE3, aiv_id=(slot ^ 1) & 1)
    # Both operands describe the already packed E8M0 bytes; the DMA does not apply a layout conversion.
    src = _tag(tla.recast_ptr(ptr, dtype=tla.Float8E8M0), _S, _N, tla.Float8E8M0, tla.arch.nNMxScale)
    dst = _tag(tla.recast_ptr(l1 + slot * _N, dtype=tla.Float8E8M0), _S, _N, tla.Float8E8M0, tla.arch.nNMxScale)
    tla.copy(dst, src)
    tla.cross_core_set_flag(sf_slots[slot], tla.pipes.MTE3, aiv_id=(slot ^ 1) & 1)
    tla.set_flag(done[bank])


def launch_dense_fused(q, kv_cache, w, sq, table, lengths, bounds, out, row_map, blocks=None):
    """Score scheduled prefixes from page-major fused kv_cache.

    ``lengths`` and ``row_map`` hold twelve padded rows per scheduled block; ``q``, ``w``, ``sq``, ``table`` and ``out`` keep one row per original query row. Block ``b`` reads query/weights/table row ``row_map[12*b + off]`` and writes logits of padded row ``r`` to output row ``row_map[r]``, so the host never gathers or reorders the query tensors. ``blocks`` optionally receives per-row eight-token block priorities ``[T, kvlen // 8]``.

    ``kv_cache`` must be uint8 [P, page_kv, 1, 68] with page_kv in {64, 128} and stride(0) >= page_kv*68, stride(0)%4==0 (0-axis padding supported; no copy).  Data page p starts at p*stride(0); scale page starts at p*stride(0) + page_kv*64.
    """
    page_kv = int(kv_cache.shape[1])
    if page_kv not in (64, 128):
        raise NotImplementedError("page_kv must be 64 or 128")
    padded_rows = lengths.shape[0]
    rows = table.shape[0]
    if (
        rows < 1
        or padded_rows < _Q
        or padded_rows % _Q
        or row_map.shape[0] != padded_rows
        or q.shape[0] != rows
        or w.shape[0] != rows
        or sq.shape[0] != rows
        or out.shape[0] != rows
    ):
        raise ValueError(
            "expected twelve padded rows per block for lengths and row_map, "
            "one row per original query for q/w/sq/table/out"
        )
    if blocks is None:
        blocks = out.new_empty((rows, out.shape[1] // 8))
    _launch_dense_fused(q, kv_cache, w, sq, table, lengths, bounds, out, row_map, blocks, bounds.shape[0] - 1, page_kv)


_FUSED_LAUNCHERS = {}
_FUSED_LAUNCHERS_LOCK = Lock()


def _launch_dense_fused(q, kv_cache, w, sq, table, lengths, bounds, out, row_map, blocks, cores, page_kv):
    page_stride_words = int(kv_cache.stride(0)) // 4
    scale_offset_words = (page_kv * 64) // 4
    physical_pages = int(kv_cache.shape[0])
    device = q.device
    key = (device, page_kv, out.shape[1], table.shape[1], physical_pages, page_stride_words, cores)

    def bind():
        def descriptor(t, n):
            return t.new_empty((n, *t.shape[1:]))

        base = torch.as_strided(kv_cache, (1,), (1,))
        q8 = q.view(torch.uint8)
        sq8 = sq.view(torch.uint8)
        heads = (_DESC_BLOCKS * _Q) * _H
        return (
            from_dlpack(
                descriptor(q8, _DESC_BLOCKS * _Q).view(-1, _D // 2),
                origin_shape=(heads, _D),
                layout_tag=tla.arch.RowMajor,
                element_type=tla.Float4E2M1,
            ),
            _bind_row(base),
            _bind_row(descriptor(w, _DESC_BLOCKS * _Q)),
            from_dlpack(
                descriptor(sq8, _DESC_BLOCKS * _Q).view(-1, _S),
                origin_shape=(heads, _S),
                layout_tag=tla.arch.RowMajor,
                element_type=tla.Float8E8M0,
            ),
            _bind_row(base),
            _bind_row(descriptor(table, _DESC_BLOCKS)),
            _bind_row(descriptor(lengths, _DESC_BLOCKS * _Q)),
            _bind_row(bounds),
            _bind_row(descriptor(row_map, _DESC_BLOCKS * _Q).to(torch.int32)),
            tla.make_fake_tensor(tla.BFloat16, (_DESC_BLOCKS * _Q, out.shape[1]), (out.shape[1], 1)),
            tla.make_fake_tensor(tla.BFloat16, (_DESC_BLOCKS * _Q, out.shape[1] // 8), (out.shape[1] // 8, 1)),
        )

    constants = (cores, physical_pages, page_stride_words, scale_offset_words, page_stride_words, True, page_kv)
    with metadata_device(device):
        with _FUSED_LAUNCHERS_LOCK:
            launcher = _FUSED_LAUNCHERS.get(key)
        if launcher is None:
            artifact = tla.compile(_dense_score, *bind(), *constants, options="--npu-arch 3510")
            launcher = bind_metadata_kernel(artifact, 11)
            with _FUSED_LAUNCHERS_LOCK:
                if len(_FUSED_LAUNCHERS) >= 16:
                    _FUSED_LAUNCHERS.pop(next(iter(_FUSED_LAUNCHERS)))
                _FUSED_LAUNCHERS[key] = launcher
        if getattr(launcher, "_qli_pointer_only", False):
            launcher(
                q,
                kv_cache,
                w,
                sq,
                kv_cache,
                table,
                lengths,
                bounds,
                row_map,
                out,
                blocks,
                block_num=cores,
                stream=metadata_stream(device),
            )
        else:
            base = torch.as_strided(kv_cache, (1,), (1,))
            launcher(
                q,
                base,
                w,
                sq,
                base,
                table,
                lengths,
                bounds,
                row_map,
                out,
                blocks,
                block_num=cores,
                stream=metadata_stream(device),
            )
