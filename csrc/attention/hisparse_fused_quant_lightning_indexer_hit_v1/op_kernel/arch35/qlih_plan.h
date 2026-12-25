#pragma once
#include "qlih_parallel.h"

namespace qlih_v1 {
// Configuration is written by Kernel::Configure, then consumed by SIMT.
// The first four metadata words mirror the persistent row state.
enum PlanConfig {
    CFG_ROW, CFG_EPOCH, CFG_ROUTES, CFG_LENGTH, CFG_FIRST, CFG_KV_BLOCK,
    CFG_NULL_BLOCK, CFG_HOT_BLOCKS, CFG_BITMAP_WORDS, CFG_SCORE_MASK, CFG_HOT_FLAG, CFG_PREPARED,
    CFG_LAYOUT_STAGED, CFG_LAYOUT_HOT_OFFSET
};
static_assert(CFG_LAYOUT_HOT_OFFSET < 16);
enum PlanMetadata {
    META_EPOCH, META_VALID, META_FILLED, META_CURSOR, META_CANDIDATES,
    META_MODE, META_CAPACITY, META_OFFLOADED
};
enum PlanMode {
    MODE_SKIP = 0, MODE_CLEAR = 1, MODE_FILL = 2, MODE_APPEND = 3, MODE_REBUILD = 4, MODE_STEADY = 5
};

// uint16 ranks store merged positions (at most 14 * TOPK), never source ids.
// TEMP first holds source prefixes and merged pairs. After rank creation,
// reuse it for candidate positions; STAGED_DST becomes the remapped prefixes.
constexpr int CONFIG = UB_BYTES / sizeof(int) - 64;
constexpr int TEMP = CAP / 2 + 2 * CAP;
constexpr int CANDIDATES = TEMP + 2 * CAP;
constexpr int STAGED_DST = TEMP + 3 * CAP;  // Packed per-route masks + one error word.
static_assert(SMALL_ROUTES * ((BIT_WORDS + 8) & ~7) <= CAP);
static_assert(STAGED_DST + CAP <= TEMP + PLAN);
constexpr int PROTECTED = TEMP + PLAN;
constexpr int MASKS = PROTECTED + BIT_WORDS;
constexpr int OFFSETS = MASKS + CAP / WARP;
constexpr int SUMS = OFFSETS + CAP / WARP;
constexpr int ERROR_FLAG = SUMS + WARPS + 1;
constexpr int ROUTE_LENGTHS = ERROR_FLAG + 1;
constexpr int METADATA = ROUTE_LENGTHS + SMALL_ROUTES;
constexpr int PREVIOUS = CANDIDATES + CANDIDATE_COUNT;
constexpr int CHOSEN = PREVIOUS + LANES;
static_assert(CHOSEN + 8 * LANES <= STAGED_DST);
// Only short unions with <= 16K slots are staged. One lane owns a
// whole 32-slot word in PREVIOUS and the matching 32 bytes in CHOSEN.
static_assert(2 * CAP / WARP <= LANES);
static_assert(PREVIOUS + 2 * CAP / WARP <= CHOSEN);
static_assert(2 * CAP <= TEMP);
static_assert(METADATA + 8 <= CONFIG && CAP <= 65535);

__simt_callee__ inline bool Marked(__ubuf__ const int *bits, int slot)
{
    return (static_cast<uint32_t>(bits[slot >> 5]) >> (slot & 31)) & 1U;
}

__simt_callee__ inline void Mark(__ubuf__ int *bits, int slot)
{
    asc_atomic_or(bits + (slot >> 5), static_cast<int>(1U << (slot & 31)));
}

__simt_callee__ inline void BallotTo(__ubuf__ uint32_t *masks, int i, bool keep)
{
    const uint32_t mask = asc_ballot(int(keep));
    if (!(i & 31)) masks[i >> 5] = mask;
}

__simt_callee__ inline void FilterPrepared(__ubuf__ int *work, int count, int &lo, int &hi)
{
    const int tid = threadIdx.x;
    auto masks = reinterpret_cast<__ubuf__ uint32_t *>(work + MASKS);
    auto bits = work + PROTECTED;
    // Preparation removed invalid slots and later duplicates. Exactly
    // 32 ballot words preserve the complete 1024-entry FE ordering.
    static_assert(LANES * 2 == CANDIDATE_COUNT);
    lo = tid < count ? work[CANDIDATES + tid] : -1;
    hi = tid + LANES < count ? work[CANDIDATES + tid + LANES] : -1;
    if (lo >= 0 && Marked(bits, lo)) lo = -1;
    if (hi >= 0 && Marked(bits, hi)) hi = -1;
    BallotTo(masks, tid, lo >= 0);
    BallotTo(masks, tid + LANES, hi >= 0);
}

__simt_callee__ inline void ScanPrepared(__ubuf__ int *work, int tid)
{
    auto masks = reinterpret_cast<__ubuf__ uint32_t *>(work + MASKS);
    if (tid < WARP) {
        int n = __popc(masks[tid]), sum = n;
        for (int d = 1; d < WARP; d <<= 1) {
            int left = asc_shfl_up(sum, d, WARP);
            if (tid >= d) sum += left;
        }
        work[OFFSETS + tid] = sum - n;
        if (tid == WARP - 1) work[SUMS + WARPS] = sum;
    }
}

__simt_callee__ inline void AssignPrepared(__ubuf__ int *work, __ubuf__ int *dst, int need, int lo, int hi)
{
    const int tid = threadIdx.x;
    auto masks = reinterpret_cast<__ubuf__ uint32_t *>(work + MASKS);
    // Each valid slot occurs once. One byte per slot avoids a contended
    // atomic OR when several selected slots share the same bitmap word.
    auto chosen = reinterpret_cast<__ubuf__ uint8_t *>(work + CHOSEN);
    if (lo >= 0) {
        int j = MaskRank(masks, work + OFFSETS, tid);
        if (j < need) {
            dst[j] = lo;
            chosen[lo] = 1;
        }
    }
    if (hi >= 0) {
        int j = MaskRank(masks, work + OFFSETS, tid + LANES);
        if (j < need) {
            dst[j] = hi;
            chosen[hi] = 1;
        }
    }
}

__simt_callee__ inline void ProtectPrepared(__ubuf__ int *work)
{
    const int tid = threadIdx.x;
    auto bits = work + PROTECTED;
    if (tid < work[CONFIG + CFG_BITMAP_WORDS]) {
        uint32_t mask = 0;
        for (int j = 0; j < 8; ++j) {
            uint32_t bytes = work[CHOSEN + tid * 8 + j];
            mask |= ((bytes * 0x01020408U) >> 24) << (4 * j);
        }
        bits[tid] |= static_cast<int>(mask);
    }
}

// Bound the early candidate staging and tiled Hot Key path to 128K sources.
constexpr int UNION_WORDS = 4096;
// Wide UB phases: SortAll scratch -> staged hit maps -> uint16 ranks.
// The source rows and the interleaved sorted pairs remain live across phases.
constexpr int WIDE_RAW = 2 * CAP;
constexpr int WIDE_PAIRS = WIDE_RAW + MAX_ROUTES * TOPK;
constexpr int WIDE_WORDS = (MAX_ROUTES * TOPK + WARP - 1) / WARP;
// The gap below the wide sources survives both the hit-map load and rank
// generation. Stage metadata and candidates there without growing UB.
constexpr int WIDE_LAYOUT = MAX_ROUTES * ((BIT_WORDS + 8) & ~7);
constexpr int WIDE_CANDIDATES = WIDE_RAW - CANDIDATE_COUNT;
constexpr int WIDE_LAYOUT_WORDS = WIDE_CANDIDATES - WIDE_LAYOUT;
// Compact steady unions retain their sources in WIDE_RAW. The candidate
// scratch at TEMP becomes the destination list after TakeCandidates.
constexpr int WIDE_DMA_DST = WIDE_RAW + COMPACT_MISSES;
constexpr int WIDE_DMA_PREFIX = WIDE_PAIRS;
static_assert(WIDE_LAYOUT >= (MAX_ROUTES * TOPK + 1) / 2);
static_assert(WIDE_LAYOUT_WORDS > 0 && WIDE_LAYOUT % 8 == 0);
static_assert(WIDE_DMA_DST == TEMP);
static_assert(WIDE_DMA_DST + COMPACT_MISSES <= WIDE_DMA_PREFIX);
static_assert(WIDE_DMA_PREFIX + COMPACT_MISSES + 7 * MAX_ROUTES <= PROTECTED);
constexpr int STAGED_LENGTHS = CONFIG - WARP;
constexpr int STAGED_TOTAL = STAGED_LENGTHS + WARP / 2;
static_assert(METADATA + 8 <= STAGED_LENGTHS && STAGED_LENGTHS + MAX_ROUTES <= STAGED_TOTAL);
static_assert(MAX_ROUTES * ((BIT_WORDS + 8) & ~7) <= WIDE_RAW);
static_assert(MAX_ROUTES * TOPK <= 2 * WIDE_RAW && MAX_ROUTES * TOPK <= 65535);
static_assert(WIDE_WORDS <= 2 * LANES && WIDE_PAIRS + 2 * WIDE_WORDS <= PROTECTED);
static_assert(WIDE_PAIRS + 2 * COMPACT_MISSES <= PROTECTED && 2 * COMPACT_MISSES <= WIDE_RAW);
static_assert(COMPACT_MISSES <= CAP && WIDE_RAW + PLAN <= PROTECTED && WIDE_RAW + CANDIDATE_COUNT <= TEMP);

// The narrow MrgSort input uses the dead rank/ID area; its output reuses
// the raw prefixes and the old bitset scratch. Prepared candidates survive.
// Both Plan paths publish their completed mode and copy count here.
constexpr int NARROW_PAIRS = TEMP;
constexpr int PLAN_DMA_MODE = STAGED_TOTAL + 1;
constexpr int PLAN_DMA_COPIES = PLAN_DMA_MODE + 1;
constexpr int NARROW_UNIQUE = PLAN_DMA_COPIES + 1;
constexpr int NARROW_HEADS = CAP / 2 + CAP;
static_assert(2 * CAP <= TEMP && NARROW_PAIRS + 2 * CAP == CANDIDATES);
static_assert(NARROW_HEADS + CAP == TEMP && NARROW_UNIQUE < CONFIG);

__simt_vf__ __launch_bounds__(LANES) inline void PackNarrowPairs(__ubuf__ int *work, int q)
{
    auto keys = reinterpret_cast<__ubuf__ float *>(work);
    const int tid = threadIdx.x;
    for (int r = 0; r < q; ++r) {
        for (int i = tid; i < work[ROUTE_LENGTHS + r]; i += LANES) {
            const int j = r * TOPK + i;
            keys[2 * j] = -static_cast<float>(work[TEMP + j]) - 1.0F;
            work[2 * j + 1] = j;
        }
    }
}

// As in LIM's DeduplicateSortedPairs, compare adjacent keys and squeeze
// the run heads in SIMD. Store positions so the original occurrence ranks
// can be recovered without binary searching the deduplicated source list.
#ifndef QLIH_HOST_TEST
__simd_vf__ inline void CollectNarrowHeads(__ubuf__ uint32_t *heads,
    __ubuf__ uint32_t *pairs, uint32_t total)
{
    using namespace AscendC::MicroAPI;
    auto all = CreateMask<uint32_t, MaskPattern::ALL>();
    RegTensor<uint32_t> zero, one, limit, sentinel;
    Duplicate(zero, 0U);
    Duplicate(one, 1U);
    Duplicate(limit, total);
    Duplicate(sentinel, 0xffffffffU);
    ClearSpr<AscendC::SpecialPurposeReg::AR>();
    UnalignRegForStore cursor;
    for (uint32_t base = 0; base < total; base += VECTOR_U32_LANES) {
        RegTensor<int32_t> positions;
        Arange(positions, static_cast<int32_t>(base));
        auto &position = reinterpret_cast<RegTensor<uint32_t> &>(positions);
        MaskReg valid, first, hasPrevious;
        Compare<uint32_t, AscendC::CMPMODE::LT>(valid, position, limit, all);
        Compare<uint32_t, AscendC::CMPMODE::EQ>(first, position, zero, all);
        Compare<uint32_t, AscendC::CMPMODE::GT>(hasPrevious, position, zero, all);
        And(hasPrevious, hasPrevious, valid, all);
        RegTensor<uint32_t> offset, previousOffset, current, previous;
        Select(offset, position, zero, valid);
        Sub(previousOffset, position, one, all);
        Select(previousOffset, previousOffset, zero, hasPrevious);
        ShiftLefts(offset, offset, static_cast<int16_t>(1), all);
        ShiftLefts(previousOffset, previousOffset, static_cast<int16_t>(1), all);
        Gather(current, pairs, offset, all);
        Gather(previous, pairs, previousOffset, all);
        Select(previous, sentinel, previous, first);
        MaskReg keep;
        Compare<uint32_t, AscendC::CMPMODE::NE>(keep, current, previous, all);
        And(keep, keep, valid, all);
        RegTensor<uint32_t> compact;
        Squeeze<uint32_t, GatherMaskMode::STORE_REG>(compact, position, keep);
        StoreUnAlign<uint32_t, PostLiteral::POST_MODE_UPDATE>(heads, compact, cursor);
    }
    StoreUnAlignPost(heads, cursor);
}
#endif

// One SIMT lane owns an equal-key run, whose length is at most Q. Preserve
// the original route position as the index into the rank array.
__simt_callee__ inline int CompactNarrow(__ubuf__ int *work, int total)
{
    const int tid = threadIdx.x;
    auto pairs = work + NARROW_PAIRS;
    auto keys = reinterpret_cast<__ubuf__ float *>(pairs);
    auto ids = work + CAP / 2;
    auto rank = reinterpret_cast<__ubuf__ uint16_t *>(work);
    auto heads = work + NARROW_HEADS;
    const int n = work[NARROW_UNIQUE];
    if (n <= 0 || n > total) return -1;
    for (int i = tid; i < n; i += LANES) {
        const int begin = heads[i];
        const int end = i + 1 == n ? total : heads[i + 1];
        ids[i] = -static_cast<int>(keys[2 * begin]) - 1;
        for (int j = begin; j < end; ++j) {
            rank[pairs[2 * j + 1]] = static_cast<uint16_t>(i);
        }
    }
    asc_syncthreads();
    return n;
}

// With zero or one nonempty route, the prefix is already ordered and unique.
__simt_callee__ inline int SingleNarrow(__ubuf__ int *work, int q)
{
    const int tid = threadIdx.x;
    auto ids = work + CAP / 2;
    auto rank = reinterpret_cast<__ubuf__ uint16_t *>(work);
    int total = 0;
    for (int r = 0; r < q; ++r) {
        int len = work[ROUTE_LENGTHS + r];
        if (len < 0 || len > TOPK) {
            asc_atomic_or(work + ERROR_FLAG, 1);
            continue;
        }
        for (int i = tid; i < len; i += LANES) {
            ids[i] = work[TEMP + r * TOPK + i];
            rank[r * TOPK + i] = static_cast<uint16_t>(i);
        }
        total += len;
    }
    asc_syncthreads();
    return total;
}

__simt_callee__ inline int TakePrepared(__ubuf__ int *work, __ubuf__ int *dst, int need, int count)
{
    int lo, hi;
    FilterPrepared(work, count, lo, hi);
    asc_syncthreads();
    ScanPrepared(work, threadIdx.x);
    asc_syncthreads();
    int ok = work[SUMS + WARPS];
    AssignPrepared(work, dst, need, lo, hi);
    asc_syncthreads();
    ProtectPrepared(work);
    asc_syncthreads();
    return ok < need ? ok : need;
}

// Preserve FE order even for a malformed list with duplicate or stale slots.
// The bitmap is the union of hits from *all* routes, not just the first one.
__simt_callee__ inline int TakeCandidates(__ubuf__ int *work, __ubuf__ int *dst, int need,
    int c, __gm__ const int *candidates, int count)
{
    if (count <= 0 || count > CANDIDATE_COUNT || !need) return 0;
    if (work[CONFIG + CFG_PREPARED]) return TakePrepared(work, dst, need, count);
    int tid = threadIdx.x;
    auto first = reinterpret_cast<__ubuf__ uint32_t *>(work + TEMP);
    auto masks = reinterpret_cast<__ubuf__ uint32_t *>(work + MASKS);
    auto bits = work + PROTECTED;
    const bool wide = work[CONFIG + CFG_ROUTES] > SMALL_ROUTES;
    bool staged = wide || (work[CONFIG + CFG_LENGTH] <= 32 * UNION_WORDS &&
                  work[CONFIG + CFG_BITMAP_WORDS] <= 2 * CAP / WARP);
    const int candidateBase = wide ? WIDE_CANDIDATES : CANDIDATES;
    // Initialize only positions named by FE. Duplicate slots may be
    // reset by multiple lanes, so the reset itself is atomic.
    int lo = tid < count ? (staged ? work[candidateBase + tid] : L2Load(candidates + tid)) : -1;
    int hi = tid + LANES < count
        ? (staged ? work[candidateBase + tid + LANES] : L2Load(candidates + tid + LANES)) : -1;
    if (lo < 0 || lo >= c || Marked(bits, lo)) lo = -1;
    if (hi < 0 || hi >= c || Marked(bits, hi)) hi = -1;
    if (lo >= 0) asc_atomic_or(work + TEMP + lo, -1);
    if (hi >= 0) asc_atomic_or(work + TEMP + hi, -1);
    asc_syncthreads();
    if (lo >= 0) asc_atomic_min(first + lo, uint32_t(tid));
    if (hi >= 0) asc_atomic_min(first + hi, uint32_t(tid + LANES));
    asc_syncthreads();
    const bool keepLo = lo >= 0 && first[lo] == uint32_t(tid);
    const bool keepHi = hi >= 0 && first[hi] == uint32_t(tid + LANES);
    BallotTo(masks, tid, keepLo);
    BallotTo(masks, tid + LANES, keepHi);
    asc_syncthreads();
    int ok = ScanMasks(masks, work + OFFSETS, (count + WARP - 1) / WARP, work + SUMS);
    if (keepLo) {
        const int j = MaskRank(masks, work + OFFSETS, tid);
        if (j < need) {
            dst[j] = lo;
            Mark(bits, lo);
        }
    }
    if (keepHi) {
        const int j = MaskRank(masks, work + OFFSETS, tid + LANES);
        if (j < need) {
            dst[j] = hi;
            Mark(bits, hi);
        }
    }
    asc_syncthreads();
    return ok < need ? ok : need;
}

// Rotate whole bitmap words in logical order. Only the first and last
// words of the circular stream can be partial. Each lane scans one word,
// keeping previous-usage traffic proportional to C/32 even on a full miss.
__simt_callee__ inline int Supplement(__ubuf__ int *work, __ubuf__ int *dst, int need, int got,
    int c, int cursor, __gm__ const int *previous)
{
    if (got >= need) return got;
    int tid = threadIdx.x;
    auto bits = work + PROTECTED;
    const int words = (c + 31) >> 5;
    const int offset = cursor & 31;
    const int first = cursor >> 5;
    const int count = words + (offset != 0);
    for (int phase = 0; phase < 2 && got < need; ++phase) {
        for (int base = 0; base < count && got < need; base += LANES) {
            int i = base + tid;
            int ix = first + i;
            if (ix >= words) ix -= words;
            uint32_t word = 0;
            if (i < count) {
                uint32_t old = static_cast<uint32_t>(work[CONFIG + CFG_PREPARED] ? work[PREVIOUS + ix] : L2Load(previous + ix));
                word = (phase ? old : ~old) & ~static_cast<uint32_t>(bits[ix]);
                if (ix == words - 1 && (c & 31)) word &= (1U << (c & 31)) - 1U;
                if (i == 0) word &= ~0U << offset;
                if (i == words) word &= (1U << offset) - 1U;
            }
            int ok = 0;
            int j = got + Prefix(__popc(word), work + SUMS, ok);
            uint32_t claimed = 0;
            while (word && j < need) {
                uint32_t bit = word & (0U - word);
                dst[j++] = ix * 32 + __popc(bit - 1U);
                claimed |= bit;
                word &= word - 1U;
            }
            if (claimed) asc_atomic_or(bits + ix, static_cast<int>(claimed));
            got += ok;
            asc_syncthreads();
        }
    }
    return got;
}

// Cold paths. A rebuild emits selected ids first, then unselected fillers.
// Append emits only absent ids. Filler destinations do not set protection bits.
template<bool Wide = false>
__simt_callee__ inline int Fill(__ubuf__ int *work, int mode, int n, int filled,
    int a, int kv, int nullBlock, int want, __gm__ const int *resident, __gm__ const int *pool,
    __gm__ int *copySrc, __gm__ int *copyDst)
{
    int tid = threadIdx.x;
    auto ids = work + (Wide ? WIDE_RAW : CAP / 2);
    auto dst = ids + CAP;
    auto masks = reinterpret_cast<__ubuf__ uint32_t *>(work + MASKS);
    // Both layouts retain the staged page table through fill/append.
    // Reuse it for token enumeration instead of rereading GM per token.
    const bool stagedLayout = work[CONFIG + CFG_LAYOUT_STAGED];
    const int residentBase = Wide ? WIDE_LAYOUT : PREVIOUS;
    int count = mode == MODE_REBUILD ? n : 0;
    for (int i = tid; i < n; i += LANES) {
        if constexpr (!Wide) dst[i] = mode == MODE_REBUILD ? i : -1;
        if (mode == MODE_REBUILD) {
            L2Store(copySrc + i, ids[i]);
            L2Store(copyDst + i, i);
        }
    }
    asc_syncthreads();
    for (int start = 0; start < a && count < want; start += CAP) {
        int span = a - start < CAP ? a - start : CAP;
        for (int base = 0; base < span; base += LANES) {
            int i = base + tid;
            int x = start + i;
            bool take = i < span &&
                (stagedLayout ? work[residentBase + x / kv] : L2Load(resident + x / kv)) == nullBlock;
            if (take && mode == MODE_APPEND) take = L2Load(pool + x) == EMPTY;
            if (take && mode == MODE_REBUILD) {
                int j = LowerBound(ids, n, x);
                take = j == n || ids[j] != x;
            }
            BallotTo(masks, i, take);
        }
        asc_syncthreads();
        int size = ScanMasks(masks, work + OFFSETS, (span + 31) / 32, work + SUMS);
        for (int i = tid; i < span; i += LANES) {
            if ((masks[i >> 5] >> (i & 31)) & 1U) {
                int j = count + MaskRank(masks, work + OFFSETS, i);
                if (j >= want) continue;
                int x = start + i;
                L2Store(copySrc + j, x);
                L2Store(copyDst + j, filled + j);
                if (mode != MODE_REBUILD) {
                    int k = LowerBound(ids, n, x);
                    if (k < n && ids[k] == x) dst[k] = filled + j;
                }
            }
        }
        count += size;
        asc_syncthreads();
    }
    for (int i = tid; i < n; i += LANES) {
        if constexpr (Wide) Mark(work + PROTECTED, i);
        else if (dst[i] < 0) asc_atomic_or(work + ERROR_FLAG, 1);
        else Mark(work + PROTECTED, dst[i]);
    }
    asc_syncthreads();
    return count >= want && !work[ERROR_FLAG] ? want : -1;
}

// Independent of this step's TopK. The phase before the second SyncAll
// may call this on the same AIV that will consume the metadata in Plan.
__simt_callee__ inline void SetupPlan(
    __ubuf__ int *work, __gm__ const int *resident, __gm__ const int *hot,
    __gm__ const int *state, __gm__ const int *candidateCount, __gm__ int *snap, __gm__ int *copyCount)
{
    const int tid = threadIdx.x;
    auto cfg = work + CONFIG;
    const int row = cfg[CFG_ROW], epoch = cfg[CFG_EPOCH], q = cfg[CFG_ROUTES], a = cfg[CFG_LENGTH], first = cfg[CFG_FIRST];
    const int kv = cfg[CFG_KV_BLOCK], nullBlock = cfg[CFG_NULL_BLOCK], blocks = cfg[CFG_HOT_BLOCKS], words = cfg[CFG_BITMAP_WORDS];
    const bool stagedLayout = cfg[CFG_LAYOUT_STAGED] != 0;
    auto residentLocal = work + (q > SMALL_ROUTES ? WIDE_LAYOUT : PREVIOUS);
    auto hotLocal = work + cfg[CFG_LAYOUT_HOT_OFFSET];
    if (!tid) {
        work[ERROR_FLAG] = 0;
        work[METADATA + META_MODE] = -1;
        L2Store(copyCount, 0);
        L2Store(snap, -1);
        L2Store(snap + 1, row);
        L2Store(snap + 2, epoch);
        L2Store(snap + 3, q);
        L2Store(snap + 4, a);
        L2Store(snap + 6, cfg[CFG_SCORE_MASK]);
        asc_threadfence();
    }
    auto meta = work + METADATA;
    if (!first) {
        if (tid < 4) meta[tid] = L2Load(state + tid);
        if (tid == 4) meta[META_CANDIDATES] = L2Load(candidateCount);
    }
    for (int i = tid; i < words; i += LANES) work[PROTECTED + i] = 0;
    int pages = 0, offloaded = 0;
    for (int base = 0; base < a / kv; base += LANES) {
        int i = base + tid;
        pages += __popc(asc_ballot(int(i < a / kv &&
            (stagedLayout ? residentLocal[i] : L2Load(resident + i)) == nullBlock)));
    }
    // The active hot entries must be a prefix. Every warp contributes
    // one count per tile. Count full ballots instead of scanning 32 lanes.
    int active = 0, gap = 0;
    for (int base = 0; base < blocks; base += LANES) {
        int i = base + tid;
        bool used = i < blocks && (stagedLayout ? hotLocal[i] : L2Load(hot + i)) != nullBlock;
        if (used && i && (stagedLayout ? hotLocal[i - 1] : L2Load(hot + i - 1)) == nullBlock) gap = 1;
        active += __popc(asc_ballot(int(used)));
    }
    auto sums = cfg + 16;
    static_assert(CONFIG + 16 + 2 * WARPS <= UB_BYTES / sizeof(int));
    const int lane = tid & 31;
    bool invalid = asc_ballot(gap) != 0;
    if (lane == 31) {
        sums[tid >> 5] = pages;
        sums[WARPS + (tid >> 5)] = invalid ? -1 : active;
    }
    asc_syncthreads();
    if (a % kv && (stagedLayout ? residentLocal[a / kv] : L2Load(resident + a / kv)) == nullBlock) return;
    int c = 0;
    for (int i = 0; i < WARPS; ++i) {
        offloaded += sums[i];
        int part = sums[WARPS + i];
        if (part < 0) invalid = true;
        else c += part;
    }
    offloaded *= kv;
    if (!offloaded) c = 0;
    else {
        if (invalid || c > MAX_HOT_TOKENS / kv) return;
        c *= kv;
        if (c <= 0 || c > words * 32 ||
            (offloaded >= c && (offloaded < TOPK || (c < offloaded && c < q * TOPK)))) return;
    }
    int mode = !offloaded ? (first ? MODE_CLEAR : MODE_SKIP) :
               (offloaded < c ? (first ? MODE_FILL : MODE_APPEND) : (first ? MODE_REBUILD : MODE_STEADY));
    if (!tid) {
        L2Store(snap + 5, c);
        L2Store(snap + 7, offloaded);
        if (!offloaded) L2Store(snap + 6, 0);
    }
    int filled = 0, cursor = 0;
    if (offloaded && !first) {
        filled = meta[META_FILLED];
        cursor = meta[META_CURSOR];
        if (meta[META_EPOCH] != epoch || meta[META_VALID] != 1 || filled < 0 ||
            (mode == MODE_STEADY ? filled != c : filled > offloaded) || cursor < 0 || cursor >= c) return;
    }
    if (!tid) {
        meta[META_MODE] = mode;
        meta[META_CAPACITY] = c;
        meta[META_OFFLOADED] = offloaded;
    }
}

__simt_vf__ __launch_bounds__(LANES) inline void PreparePlan(
    __ubuf__ int *work, __gm__ const int *resident, __gm__ const int *hot,
    __gm__ const int *state, __gm__ const int *candidateCount,
    __gm__ const int *bitmap, __gm__ int *snap, __gm__ int *copyCount)
{
    // The short union and <=16K slots leave the candidate and previous
    // bitmap region unused throughout the later scratch reuse.
    int i = threadIdx.x;
    if (i < work[CONFIG + CFG_BITMAP_WORDS]) work[PREVIOUS + i] = L2Load(bitmap + i);
    for (int j = i; j < work[CONFIG + CFG_BITMAP_WORDS] * 8; j += LANES) work[CHOSEN + j] = 0;
    SetupPlan(work, resident, hot, state, candidateCount, snap, copyCount);
    asc_syncthreads();
    // All duplicates have the same protection bit. Resolve them before the
    // bit is available and keep the first occurrence. The low scratch words
    // are idle until the following AIV barrier and never alias the inputs.
    auto meta = work + METADATA;
    if (meta[META_MODE] == MODE_STEADY && meta[META_CANDIDATES] > 0 && meta[META_CANDIDATES] <= CANDIDATE_COUNT) {
        const int n = meta[META_CANDIDATES], c = meta[META_CAPACITY];
        auto first = reinterpret_cast<__ubuf__ uint32_t *>(work);
        for (int j = i; j < n; j += LANES) {
            int slot = work[CANDIDATES + j];
            if (slot >= 0 && slot < c) asc_atomic_or(work + slot, -1);
        }
        asc_syncthreads();
        for (int j = i; j < n; j += LANES) {
            int slot = work[CANDIDATES + j];
            if (slot >= 0 && slot < c) asc_atomic_min(first + slot, uint32_t(j));
        }
        asc_syncthreads();
        for (int j = i; j < n; j += LANES) {
            int slot = work[CANDIDATES + j];
            if (slot < 0 || slot >= c || first[slot] != uint32_t(j)) work[CANDIDATES + j] = -1;
        }
    }
    asc_syncthreads();
    asc_threadfence();
}

// Copy-SFA dispatches the entire graph bucket and determines validity from
// TopK source IDs. Never publish stale queries on padding or a failed plan.
__simt_callee__ inline void ClearQueries(__gm__ int *src, __gm__ int *dst, __gm__ int *counts, int q)
{
    for (int i = threadIdx.x; i < q; i += LANES) L2Store(counts + i, 0);
    for (int i = threadIdx.x; i < q * TOPK; i += LANES) {
        L2Store(src + i, -1);
        L2Store(dst + i, -1);
    }
    asc_threadfence();
}

// LIM's threshold counts occurrences before deduplication. Pack the
// original (route, offset) position as the payload for slot publication.
__simt_vf__ __launch_bounds__(LANES) inline void PackWideMisses(
    __ubuf__ int *work, int q, int total, int bucket)
{
    const int tid = threadIdx.x;
    auto keys = reinterpret_cast<__ubuf__ float *>(work + WIDE_PAIRS);
    auto payload = work + WIDE_PAIRS + bucket;
    for (int i = total + tid; i < bucket; i += LANES) {
        keys[i] = -1.0e30F;
        payload[i] = 0;
    }
    int begin = 0;
    for (int r = 0; r < q; ++r) {
        int len = work[STAGED_LENGTHS + r];
        for (int i = tid; i < len; i += LANES) {
            int j = r * TOPK + i;
            // Source IDs are at most 21 bits, exact in fp32. SortAll is descending.
            keys[begin + i] = -static_cast<float>(work[WIDE_RAW + j]) - 1.0F;
            payload[begin + i] = j;
        }
        begin += len;
    }
}

__simt_callee__ inline int CompactWide(__ubuf__ int *work, int total, int c, __gm__ int *copySrc,
    bool stage)
{
    const int tid = threadIdx.x;
    auto pairs = work + WIDE_PAIRS;
    auto keys = reinterpret_cast<__ubuf__ float *>(pairs);
    auto rank = reinterpret_cast<__ubuf__ uint16_t *>(work);
    auto masks = reinterpret_cast<__ubuf__ uint32_t *>(work + MASKS);
    for (int base = 0; base < total; base += LANES) {
        int i = base + tid;
        BallotTo(masks, i, i < total && (!i || keys[2 * i] != keys[2 * i - 2]));
    }
    asc_syncthreads();
    int n = ScanMasks(masks, work + OFFSETS, (total + WARP - 1) / WARP, work + SUMS);
    if (n > c) return -1;
    for (int i = tid; i < total; i += LANES) {
        bool head = !i || keys[2 * i] != keys[2 * i - 2];
        int before = MaskRank(masks, work + OFFSETS, i);
        if (head) {
            int source = -static_cast<int>(keys[2 * i]) - 1;
            if (stage) work[WIDE_RAW + before] = source;
            else L2Store(copySrc + before, source);
        }
        rank[pairs[2 * i + 1]] = static_cast<uint16_t>(before + int(head) - 1);
    }
    asc_syncthreads();
    return n;
}

// Ordered k-way merge over the sorted prefixes. As in Merge, break ties
// by route. Record only run heads, so no second Q*TOPK source array is needed.
__simt_callee__ inline int MergeWide(__ubuf__ int *work, int q, int total, int c, __gm__ int *copySrc)
{
    const int tid = threadIdx.x;
    auto raw = work + WIDE_RAW;
    auto rank = reinterpret_cast<__ubuf__ uint16_t *>(work);
    auto bits = work + WIDE_PAIRS;
    auto masks = reinterpret_cast<__ubuf__ uint32_t *>(bits);
    auto offsets = bits + WIDE_WORDS;
    auto lengths = work + STAGED_LENGTHS;
    int words = (total + WARP - 1) / WARP;
    for (int j = tid; j < words; j += LANES) bits[j] = 0;
    asc_syncthreads();
    for (int r = 0; r < q; ++r) {
        for (int i = tid; i < lengths[r]; i += LANES) {
            int j = r * TOPK + i, x = raw[j], pos = i;
            bool head = true;
            for (int other = 0; other < q; ++other) {
                if (other == r) continue;
                auto row = raw + other * TOPK;
                int p = LowerBound(row, lengths[other], x + (other < r));
                if (other < r && p && row[p - 1] == x) head = false;
                pos += p;
            }
            rank[j] = static_cast<uint16_t>(pos);
            if (head) Mark(bits, pos);
        }
    }
    asc_syncthreads();
    // A 14-route union needs up to 896 words. Scan two adjacent words per lane.
    int j = 2 * tid;
    int left = j < words ? __popc(masks[j]) : 0;
    int right = j + 1 < words ? __popc(masks[j + 1]) : 0;
    int n;
    int before = Prefix(left + right, work + SUMS, n);
    if (n > c) return -1;
    if (j < words) offsets[j] = before;
    if (j + 1 < words) offsets[j + 1] = before + left;
    asc_syncthreads();
    for (int r = 0; r < q; ++r) {
        for (int i = tid; i < lengths[r]; i += LANES) {
            int k = r * TOPK + i, pos = rank[k];
            bool head = Marked(bits, pos);
            int offset = MaskRank(masks, offsets, pos);
            if (head) L2Store(copySrc + offset, raw[k]);
            rank[k] = static_cast<uint16_t>(offset + int(head) - 1);
        }
    }
    asc_syncthreads();
    return n;
}

__simt_callee__ inline int WidePlan(__ubuf__ int *work, int mode, int q, int a, int c,
    int filled, int offloaded, int cursor, __gm__ const int *resident, __gm__ const int *pool,
    __gm__ const int *candidates, __gm__ const int *bitmap, __gm__ int *copySrc,
    __gm__ int *copyDst, __gm__ const int *topSrc, __gm__ int *topDst)
{
    const int tid = threadIdx.x;
    auto cfg = work + CONFIG;
    auto raw = work + WIDE_RAW;
    auto rank = reinterpret_cast<__ubuf__ uint16_t *>(work);
    int total = work[STAGED_TOTAL];
    if (total < 0) return -1;
    const bool dma = mode == MODE_STEADY && total <= COMPACT_MISSES;
    // One warp per route visits only the valid prefix, including on sparse steps.
    static_assert(MAX_ROUTES <= WARPS);
    const int route = tid / WARP;
    const int len = route < q ? work[STAGED_LENGTHS + route] : 0;
    for (int i = tid % WARP; i < len; i += WARP) {
        int j = route * TOPK + i;
        if (unsigned(raw[j]) >= unsigned(a) || (i && raw[j - 1] >= raw[j])) {
            asc_atomic_or(work + ERROR_FLAG, 1);
        }
    }
    asc_syncthreads();
    if (work[ERROR_FLAG]) return -1;

    // Partial fills already enumerate all missing tokens in ascending order.
    // Their copy list doubles as the index for mapping each query's misses.
    int n = 0;
    if (mode >= MODE_REBUILD && total) {
        n = total <= COMPACT_MISSES ? CompactWide(work, total, c, copySrc, dma)
                                    : MergeWide(work, q, total, c, copySrc);
    }
    if (n < 0) return -1;
    int copies = n;
    if (mode == MODE_STEADY && !n) return 0;
    auto dst = dma ? work + WIDE_DMA_DST : raw;
    if (mode == MODE_STEADY) {
        auto candidateDst = dma ? work + WIDE_CANDIDATES : dst;
        int got = TakeCandidates(work, candidateDst, n, c, candidates, work[METADATA + META_CANDIDATES]);
        if (dma) {
            // The candidate position table is dead; retain the ordered
            // selection in its scratch before Supplement adds missing slots.
            for (int i = tid; i < got; i += LANES) dst[i] = candidateDst[i];
            asc_syncthreads();
        }
        if (Supplement(work, dst, n, got, c, cursor, bitmap) < n) return -1;
        if (!dma) {
            for (int i = tid; i < n; i += LANES) L2Store(copyDst + i, dst[i]);
        }
    } else {
        if (mode == MODE_REBUILD) {
            asc_threadfence();
            asc_syncthreads();
            for (int i = tid; i < n; i += LANES) raw[i] = L2Load(copySrc + i);
            asc_syncthreads();
        }
        copies = Fill<true>(work, mode, n, filled, a, cfg[CFG_KV_BLOCK], cfg[CFG_NULL_BLOCK],
            mode == MODE_REBUILD ? c : offloaded - filled, resident, pool, copySrc, copyDst);
        if (copies < 0) return -1;
        if (mode != MODE_REBUILD) {
            asc_threadfence();
            asc_syncthreads();
            for (int i = tid; i < copies; i += LANES) raw[i] = L2Load(copySrc + i);
            asc_syncthreads();
        }
    }
    int prefix = 0;
    if (dma && route < q) {
        for (int r = 0; r < route; ++r) prefix += (work[STAGED_LENGTHS + r] + 7) & ~7;
    }
    for (int index = tid % WARP; index < len; index += WARP) {
        int j = route * TOPK + index;
        int slot;
        if (mode >= MODE_REBUILD) {
            slot = mode == MODE_REBUILD ? int(rank[j]) : dst[rank[j]];
        } else {
            int x = L2Load(topSrc + j);
            int i = LowerBound(raw, copies, x);
            if (i == copies || raw[i] != x) {
                asc_atomic_or(work + ERROR_FLAG, 1);
                continue;
            }
            slot = filled + i;
            Mark(work + PROTECTED, slot);
        }
        if (dma) work[WIDE_DMA_PREFIX + prefix + index] = slot;
        else L2Store(topDst + j, slot);
    }
    asc_syncthreads();
    return work[ERROR_FLAG] ? -1 : copies;
}

__simt_vf__ __launch_bounds__(LANES) inline void Plan(
    __ubuf__ int *work, __gm__ const int *resident, __gm__ const int *hot,
    __gm__ const int *pool, __gm__ const int *state, __gm__ const int *candidates,
    __gm__ const int *candidateCount, __gm__ int *bitmap, __gm__ int *snap,
    __gm__ int *topDst, __gm__ int *topCounts,
    __gm__ int *copySrc, __gm__ int *copyDst, __gm__ int *copyCount, __gm__ int *topSrc)
{
    const int tid = threadIdx.x;
    auto cfg = work + CONFIG;
    const int q = cfg[CFG_ROUTES], a = cfg[CFG_LENGTH], first = cfg[CFG_FIRST];
    const int kv = cfg[CFG_KV_BLOCK], nullBlock = cfg[CFG_NULL_BLOCK], words = cfg[CFG_BITMAP_WORDS];
    auto meta = work + METADATA;
    if (!tid) {
        work[PLAN_DMA_MODE] = -1;
    }
    if (!cfg[CFG_PREPARED]) SetupPlan(work, resident, hot, state, candidateCount, snap, copyCount);
    asc_syncthreads();
    const int mode = meta[META_MODE];
    if (mode < 0) return ClearQueries(topSrc, topDst, topCounts, q);
    const int c = meta[META_CAPACITY], offloaded = meta[META_OFFLOADED];
    const int filled = first || !offloaded ? 0 : meta[META_FILLED];
    const int cursor = first || !offloaded ? 0 : meta[META_CURSOR];
    int copies = 0;
    if (offloaded) {
        // The word following each hit mask records an invalid map entry.
        int pitch = (words + 8) & ~7;
        auto staged = work + (q <= SMALL_ROUTES ? STAGED_DST : 0);
        for (int i = tid; i <= words; i += LANES) {
            uint32_t hits = staged[i];
            if (q <= SMALL_ROUTES) {
                for (int route = 1; route < q; ++route) hits |= staged[i + route * pitch];
            }
            if (i == words || filled <= i * 32) {
                if (hits) asc_atomic_or(work + ERROR_FLAG, 1);
            } else {
                if (filled - i * 32 < 32 && (hits >> (filled & 31))) asc_atomic_or(work + ERROR_FLAG, 1);
                work[PROTECTED + i] = static_cast<int>(hits);
            }
        }
        if (q > SMALL_ROUTES) {
            copies = WidePlan(work, mode, q, a, c, filled, offloaded, cursor, resident, pool,
                              candidates, bitmap, copySrc, copyDst, topSrc, topDst);
            if (copies < 0) return ClearQueries(topSrc, topDst, topCounts, q);
        } else {
            const int total = work[STAGED_TOTAL];
            if (total < 0) return ClearQueries(topSrc, topDst, topCounts, q);
            const int n = total ? CompactNarrow(work, total) : SingleNarrow(work, q);
            if (work[ERROR_FLAG] || n < 0 || n > c) return ClearQueries(topSrc, topDst, topCounts, q);
            auto ids = work + CAP / 2;
            auto dst = ids + CAP;
            if (mode == MODE_STEADY) {
                int got = TakeCandidates(work, dst, n, c, candidates, meta[META_CANDIDATES]);
                if (Supplement(work, dst, n, got, c, cursor, bitmap) < n) return ClearQueries(topSrc, topDst, topCounts, q);
                copies = n;
                // Allocate publishes the two contiguous UB lists by DMA.
            } else {
                int want = mode == MODE_REBUILD ? c : offloaded - filled;
                if (n > want) return ClearQueries(topSrc, topDst, topCounts, q);
                copies = Fill(work, mode, n, filled, a, kv, nullBlock, want, resident, pool, copySrc, copyDst);
                if (copies < 0) return ClearQueries(topSrc, topDst, topCounts, q);
            }
            auto rank = reinterpret_cast<__ubuf__ uint16_t *>(work);
            const int lanes = q == 1 ? LANES : q == 2 ? LANES / 2 : LANES / SMALL_ROUTES;
            const int route = q == 1 ? 0 : q == 2 ? tid >> 8 : tid >> 7;
            if (route < q) {
                int count = work[ROUTE_LENGTHS + route];
                for (int i = tid & (lanes - 1); i < count; i += lanes) {
                    int j = route * TOPK + i;
                    work[STAGED_DST + j] = dst[rank[j]];
                }
            }
        }
    }
    // Previous bitmap is no longer needed. Publish the current protection set
    // even on a zero-miss step, without mutating either map here.
    if (!tid) {
        work[PLAN_DMA_MODE] = mode;
        work[PLAN_DMA_COPIES] = copies;
        L2Store(copyCount, copies);
        // Only a valid, committed plan may advertise a usable score suffix.
        if (mode == MODE_STEADY && cfg[CFG_HOT_FLAG]) L2Store(snap + 6, cfg[CFG_SCORE_MASK] | cfg[CFG_HOT_FLAG]);
        L2Store(snap, mode);
    }
    asc_threadfence();
}
} // namespace qlih_v1
