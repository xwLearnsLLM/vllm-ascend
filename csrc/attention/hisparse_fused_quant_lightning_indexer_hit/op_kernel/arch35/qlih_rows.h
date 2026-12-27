#pragma once
#include "qlih_parallel.h"

namespace qlih {
constexpr int ROW_TOTAL = TOPK + 2 * (TOPK / WARP) + WARPS + 1;
constexpr int KEY_START = 2304;
constexpr int ROW_SRC = KEY_START + 4 * TOPK;
constexpr int ROW_DST = ROW_SRC + TOPK;
static_assert(ROW_TOTAL < KEY_START);

// SortAll returns interleaved (key, source ID) pairs. Deinterleave the
// payloads in SIMD and leave the already-staged hit suffix untouched.
__simd_vf__ inline void EmitMisses(__ubuf__ uint32_t *pairs, __ubuf__ uint32_t *src, uint32_t n)
{
    using namespace AscendC::MicroAPI;
    auto all = CreateMask<uint32_t, MaskPattern::ALL>();
    RegTensor<uint32_t> limit;
    Duplicate(limit, n);
    for (uint32_t base = 0; base < n; base += VECTOR_U32_LANES) {
        RegTensor<uint32_t> left, right, keys, payload;
        LoadAlign<uint32_t>(left, pairs + 2 * base);
        LoadAlign<uint32_t>(right, pairs + 2 * base + VECTOR_U32_LANES);
        DeInterleave(keys, payload, left, right);
        RegTensor<int32_t> positions;
        Arange(positions, static_cast<int32_t>(base));
        MaskReg valid;
        Compare<uint32_t, AscendC::CMPMODE::LT>(valid,
            reinterpret_cast<RegTensor<uint32_t> &>(positions), limit, all);
        StoreAlign<uint32_t>(src + base, payload, valid);
    }
}
} // namespace qlih
