#pragma once

namespace pki_general {
using namespace AscendC;

using Layout = storage::General;
constexpr uint32_t Window = Layout::window, MaxKeep = Layout::keepPitch;
template <class T>
__aicore__ inline __ubuf__ T* Ptr(LocalTensor<T> x)
{
    return reinterpret_cast<__ubuf__ T*>(x.GetPhyAddr());
}

__simd_vf__ inline void Pick(__ubuf__ uint16_t* keys, __ubuf__ uint16_t* ids, __ubuf__ uint16_t* list,
                             __ubuf__ uint16_t* out, uint16_t keep)
{
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint16_t> idx, x, y, zero;
    Reg::Duplicate(zero, uint16_t(0));
    uint32_t left = keep;
    for (uint16_t j = 0; j < keep; j += 128) {
        auto active = Reg::UpdateMask<uint16_t>(left);
        Reg::LoadAlign(idx, list + j);
        Reg::Gather(x, keys, idx, active);
        Reg::Gather(y, ids, idx, active);
        Reg::Select(x, x, zero, active);
        Reg::StoreAlign(out + j, x, all);
        Reg::StoreAlign(out + MaxKeep + j, y, all);
    }
}

// ceil(2^18/P) has error <1/128 over [0,2047], so this integer
// quotient is exact even for non-power-of-two pool sizes.
__simd_vf__ inline void Emit(__ubuf__ int32_t* dst, __ubuf__ int32_t* ids, int32_t p, int32_t inv, int32_t count,
                             int32_t delta, int32_t end, uint16_t n)
{
    auto m = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<int32_t> lane, group, id, x, pad, last;
    Reg::Arange(lane, int32_t(0));
    Reg::Duplicate(pad, int32_t(-1), m);
    for (uint16_t j = 0; j < n; j += 64) {
        Reg::MaskReg before, valid;
        Reg::Compares<int32_t, CMPMODE::LT>(before, lane, count, m);
        Reg::Compares<int32_t, CMPMODE::LT>(valid, lane, end, m);
        Reg::Muls(group, lane, inv, m);
        Reg::ShiftRights(group, group, int16_t(18), m);
        Reg::Gather(id, ids, reinterpret_cast<Reg::RegTensor<uint32_t>&>(group), before);
        Reg::Sub(x, id, group, m);
        Reg::Muls(x, x, p, m);
        Reg::Add(x, x, lane, m);
        Reg::Adds(last, lane, delta, m);
        Reg::Select(x, x, last, before);
        Reg::Select(x, x, pad, valid);
        Reg::StoreAlign(dst + j, x, m);
        Reg::Adds(lane, lane, int32_t(64), m);
    }
}

struct Selector {
    // Short rows carry keys and u16 IDs in keep. Long rows carry keys in
    // keep and alternate 32-bit logical IDs between ids and wide.
    LocalTensor<uint16_t> keys{TPosition::VECCALC, Layout::Keys::offset, Layout::Keys::count};
    LocalTensor<uint16_t> ids{TPosition::VECCALC, Layout::Ids::offset, Layout::Ids::count};
    LocalTensor<uint16_t> list{TPosition::VECCALC, Layout::List::offset, Layout::List::count};
    LocalTensor<uint16_t> keep{TPosition::VECCALC, Layout::Keep::offset, Layout::Keep::count};
    LocalTensor<uint32_t> state{TPosition::VECCALC, Layout::State::offset, Layout::State::count};
    LocalTensor<uint32_t> wide{TPosition::VECCALC, Layout::Wide::offset, Layout::Wide::count};
    LocalTensor<int32_t> dst{TPosition::VECCALC, Layout::Output::offset, Layout::Output::count};

    __aicore__ inline void Select(uint32_t live, uint32_t budget, uint32_t base = 0, uint32_t prefix = 0,
                                  uint32_t wideRemaining = 0)
    {
        uint32_t scan = (live + storage::ScanKeys - 1) & ~(storage::ScanKeys - 1);
        if (live < scan) {
            PipeBarrier<PIPE_V>();
            PadScan(Ptr(keys) + scan - storage::ScanKeys, live % storage::ScanKeys);
        }
        PipeBarrier<PIPE_V>();
        Quantile<false>(Ptr(keys), Ptr(state), scan, budget);
        PipeBarrier<PIPE_V>();
        Quantile<true>(Ptr(keys), Ptr(state), scan);
        PipeBarrier<PIPE_V>();
        SelectStable(Ptr(keys), Ptr(list), scan, Ptr(state));
        PipeBarrier<PIPE_V>();
        if (wideRemaining) {
            // Count backwards so the final visible window always writes wide.
            auto other = reinterpret_cast<__ubuf__ uint32_t*>(Ptr(ids));
            auto result = Ptr(wide);
            const bool odd = ((wideRemaining - 1) / Window) & 1;
            CarryWide(Ptr(keys), Ptr(list), Ptr(keep), odd ? result : other, odd ? other : result, base, prefix,
                      budget);
        } else {
            Pick(Ptr(keys), Ptr(ids), Ptr(list), Ptr(keep), budget);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Write(GlobalTensor<int32_t> out, uint32_t top, uint32_t p, uint32_t pos, bool valid)
    {
        uint32_t count = 0, delta = 0, end = 0;
        if (valid) {
            uint32_t budget = top / p - 1, history = pos / p;
            if (history > budget) {
                if (history <= wire::LegacyMaxPools) {
                    Widen511(Ptr(keep) + MaxKeep, Ptr(wide), budget);
                    PipeBarrier<PIPE_V>();
                }
                count = budget * p;
                delta = pos - pos % p - count;
            }
            end = pos + 1 - delta;
        }
        Emit(Ptr(dst), reinterpret_cast<__ubuf__ int32_t*>(Ptr(wide)), p, (262144 + p - 1) / p, count, delta, end, top);
        Fence<HardEvent::V_MTE3>();
        DataCopy(out, dst, top);
        Fence<HardEvent::MTE3_V>();
    }

    __aicore__ inline void Merge(GlobalTensor<uint16_t> src, uint32_t parts, uint32_t stride, uint32_t budget)
    {
        for (uint32_t i = 0; i < parts; ++i) {
            DataCopy(keys[i * stride], src[2 * i * stride], stride);
            DataCopy(ids[i * stride], src[(2 * i + 1) * stride], stride);
        }
        Fence<HardEvent::MTE2_V>();
        Select(parts * stride, budget);
    }
};

__aicore__ inline void CopyFloats(LocalTensor<float> dst, GlobalTensor<float> src, uint32_t n)
{
    DataCopyExtParams copy{1, n * 4, 0, 0, 0};
    DataCopyPadExtParams<float> pad{};
    DataCopyPad(dst, src, copy, pad);
}

template <bool Pair = false>
__aicore__ inline void VectorRow(Selector& sel, GlobalTensor<float> w, GlobalTensor<float> qs, GlobalTensor<float> ks,
                                 __gm__ int32_t* pages, uint32_t page, uint32_t heads, uint32_t origin, uint32_t n,
                                 uint32_t budget, uint32_t visible = 0)
{
    LocalTensor<float> params(TPosition::VECCALC, Layout::Params::offset, Layout::Params::count);
    LocalTensor<float> scales(TPosition::VECCALC, Layout::Scales::offset, Layout::Scales::count);
    CrossCoreSetFlag<4, PIPE_V>(0);
    CrossCoreSetFlag<4, PIPE_V>(1);
    CopyFloats(params, w, heads);
    CopyFloats(params[Layout::headPitch], qs, heads);
    Fence<HardEvent::MTE2_V>();
    Mul(params, params, params[Layout::headPitch], Layout::headPitch);
    PipeBarrier<PIPE_V>();
    const uint32_t history = Pair ? visible : n;
    const bool wide = history > wire::LegacyMaxPools;
    uint32_t prefix = 0;
    for (uint32_t base = 0; base < n; base += Window) {
        uint32_t size = n - base < Window ? n - base : Window;
        if (base) {
            prefix = (budget + 127) & ~127U;
            Adds(sel.keys.ReinterpretCast<int16_t>(), sel.keep.ReinterpretCast<int16_t>(), int16_t(0), prefix);
            if (!wide)
                Adds(sel.ids.ReinterpretCast<int16_t>(), sel.keep[MaxKeep].ReinterpretCast<int16_t>(), int16_t(0),
                     prefix);
            Fence<HardEvent::V_MTE2>();
        }
        if (!wide)
            ArithProgression<int16_t>(sel.ids[prefix].ReinterpretCast<int16_t>(), int16_t(origin + base), int16_t(1),
                                      (size + 127) & ~127U);
        if (!pages) {
            CopyFloats(scales, ks[origin + base], size);
            Fence<HardEvent::MTE2_V>();
        }
        for (uint32_t j = 0; j < size; j += 128) {
            uint16_t slot = (j / 128) & 1;
            if (pages) {
                for (uint32_t x = j; x < j + 128 && x < size;) {
                    uint32_t col = origin + base + x, off = col % page;
                    uint32_t len = size - x < j + 128 - x ? size - x : j + 128 - x;
                    if (len > page - off) len = page - off;
                    CopyFloats(scales[x], ks[uint64_t(pages[col / page]) * page + off], len);
                    x += len;
                }
                Fence<HardEvent::MTE2_V>();
            }
            constexpr uint32_t elements = storage::CubeLayout<2, !Pair>::dots;
            LocalTensor<float> dots(TPosition::VECCALC, slot * sizeof(float) * elements, elements);
            CrossCoreWaitFlag<4, PIPE_V>(slot);
            auto dst = Ptr(sel.keys) + prefix + j;
#define SCORE(H) Score128<1, Window, H>(dst, Ptr(dots), Ptr(params), Ptr(scales) + j)
            if (heads == 4)
                SCORE(4);
            else if (heads == 8)
                SCORE(8);
            else if (heads == 16)
                SCORE(16);
            else if (heads == 32)
                SCORE(32);
            else
                SCORE(64);
#undef SCORE
            CrossCoreSetFlag<4, PIPE_V>(slot);
        }
        if (history > base) {
            const uint32_t remaining = history - base;
            const uint32_t live = prefix + (remaining < size ? remaining : size);
            sel.Select(live, budget, origin + base, prefix, wide ? remaining : 0);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

// Check version, mode and launch width before decoding any overlaid payload.
// v5 encodes C in RowAdvance; v6 compact is the only fast layout where
// Cores counts working slots instead of the actual launch width.
__aicore__ inline bool KnownPlanMode(__gm__ uint32_t* plan, uint32_t version)
{
    if (wire::IsGeneralVersion(version)) return plan[wire::Flags] & wire::General;
    if (version == wire::WideDenseVersion) return plan[wire::DirectDecode] == 0 && plan[wire::Batches] == 1;
    if (version == wire::BlockVersion)
        return plan[wire::BlockMode] == wire::DenseBlocks || plan[wire::BlockMode] == wire::PagedBlocks;
    return version == wire::FastVersion && plan[wire::DirectDecode] <= wire::BalancedDecode &&
           (plan[wire::DirectDecode] || plan[wire::Batches] != 1 || plan[wire::RowTile] >= wire::LaunchRows);
}

__aicore__ inline bool FastPaged(__gm__ uint32_t* plan, uint32_t version)
{
    if (version == wire::BlockVersion) return plan[wire::BlockMode] == wire::PagedBlocks;
    return version == wire::FastVersion && (plan[wire::Batches] != 1 || plan[wire::DirectDecode] != 0);
}

__aicore__ inline bool ValidPlanCores(__gm__ uint32_t* plan, uint32_t version, uint32_t cores, bool paged)
{
    if (!cores || cores > wire::MaxCoreGroups) return false;
    if (wire::IsGeneralVersion(version)) {
        const uint32_t advance = plan[wire::RowAdvance];
        return version == wire::GeneralVersionForCores(cores) &&
               plan[wire::GeneralCores] == (version == wire::WideGeneralVersion ? cores : 0) &&
               (advance == cores || advance == 2 * cores);
    }
    if (version == wire::BlockVersion) return plan[wire::Cores] == cores;
    if (!paged) return version == wire::DenseVersionForCores(cores) && plan[wire::Cores] == cores;
    if (version != wire::FastVersion) return false;
    if (!plan[wire::DirectDecode] && plan[wire::RowTile] == wire::DecodeTile)
        return cores >= wire::DecodeCores && plan[wire::Cores] == wire::DecodeCores;
    return plan[wire::Cores] == cores;
}

template <class T>
__aicore__ inline bool FastStale(const T& t, __gm__ uint32_t* plan, bool pa, uint32_t version)
{
    const uint32_t physical = t.emptyKey ? 0 : t.capacity;
    if (version == wire::BlockVersion) {
        const uint32_t limit = plan[wire::BlockRowLimit], cap = plan[wire::BlockCapacity];
        return (limit && limit != t.rows) || (pa ? cap > physical + 1 : (cap && cap != physical + 1));
    }
    if (!pa) {
        const auto fields = plan + wire::DenseBase(version);
        const uint32_t limit = fields[wire::DenseRowLimit], cap = fields[wire::DenseCapacity];
        return plan[wire::RowsLow] > t.rows || (limit && limit != t.rows) ||
               plan[wire::HeaderWords + wire::FastPools] > physical || (cap && cap != physical + 1);
    }
    const uint32_t limit = plan[wire::DecodeRowLimit];
    const uint32_t field = plan[wire::DirectDecode] != 0
                               ? wire::FullCapacity
                               : (t.batches == wire::LargeBatch ? wire::LargeCapacity : wire::DecodeCapacity);
    return t.rows < wire::DecodeRows || (limit && limit != t.rows) || plan[field] > physical + 1;
}

template <class T>
__aicore__ inline int32_t PlanError(const T& t, __gm__ uint32_t* plan, uint32_t version)
{
    if (plan[wire::Status] || !KnownPlanMode(plan, version)) return -2;
    const bool general = wire::IsGeneralVersion(version), pa = t.mode & wire::ModePaged;
    const auto flags = plan[wire::Flags];
    if ((general ? bool(flags & wire::Paged) : FastPaged(plan, version)) != pa) return -5;
    const bool packed = t.mode & wire::ModePacked;
    if (general ? bool(flags & wire::Packed) != packed : packed) return -2;
    const uint32_t batches = plan[wire::Batches];
    if (!batches || batches > wire::MaxBatch || (!(packed && !pa) && batches != t.batches)) return -2;
    return ValidPlanCores(plan, version, t.cores, pa) ? 0 : -2;
}

template <class T>
__aicore__ inline void RejectRows(const T& t, GM_ADDR indices, __gm__ int32_t* status, int32_t code, uint32_t first,
                                  uint32_t total, uint32_t step, uint32_t group = 1)
{
    if ASCEND_IS_AIV {
        if (!GetSubBlockIdx()) {
            status[0] = code;
            GlobalTensor<int32_t> output;
            output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
            LocalTensor<int32_t> dst(TPosition::VECCALC, Layout::Output::offset, t.topk);
            Duplicate(dst, int32_t(-1), t.topk);
            Fence<HardEvent::V_MTE3>();
            for (uint32_t r = first; r < total; r += step) {
                for (uint32_t i = 0; i < group; ++i) DataCopy(output[uint64_t(r + i) * t.topk], dst, t.topk);
            }
            Fence<HardEvent::MTE3_V>();
        }
    }
}

template <class T>
__aicore__ inline void Reject(const T& t, GM_ADDR indices, __gm__ int32_t* status, uint32_t core, int32_t code)
{
    const uint32_t total = t.mode & wire::ModePacked ? t.rows : t.batches * t.rows;
    RejectRows(t, indices, status, code, core, total, t.cores);
}

__aicore__ inline bool UsedJob(__gm__ uint32_t* jobs, uint32_t core)
{
    const auto job = jobs + core * wire::JobWords;
    return job[wire::FirstRow] || job[wire::Part] || job[wire::MergeCount];
}

// Small-row splits have at most one job per group. Validate the complete
// table once per lane before any shard can publish into a shared output row.
__aicore__ inline bool ValidJobs(__gm__ uint32_t* jobs, __gm__ uint32_t* records, uint32_t cores, uint32_t total,
                                 uint32_t batches, bool packed, uint32_t rows, uint32_t needsMerge)
{
    if (needsMerge > 1 || (needsMerge && (!total || total > cores / 2))) return false;
    if (total && total <= cores / 2) {
        bool merge = false;
        uint32_t b = 0;
        for (uint32_t c = 0; c < cores; ++c) {
            const uint32_t row = c % total, part = c / total;
            if (packed) {
                if (!row) b = 0;
                while (b + 1 < batches && row >= records[(b + 1) * wire::BatchWords + wire::QueryBase]) ++b;
            } else {
                b = row / rows;
            }
            const auto doc = records + b * wire::BatchWords;
            const uint32_t local = row - (packed ? doc[wire::QueryBase] : b * rows);
            const uint32_t parts = local < doc[wire::Rows] ? doc[wire::Parts] : 1;
            const uint32_t count = !part && parts > 1 ? parts : 0;
            const auto job = jobs + c * wire::JobWords;
            if (job[wire::FirstRow] != (part < parts ? row : total) || job[wire::Part] != part ||
                job[wire::MergeCount] != count)
                return false;
            merge |= count != 0;
        }
        return merge == bool(needsMerge);
    }
    return true;
}

template <class T>
__aicore__ inline void Run(const T& t, GM_ADDR q, GM_ADDR k, GM_ADDR weights, GM_ADDR qs, GM_ADDR ks, GM_ADDR table,
                           __gm__ uint32_t* plan, GM_ADDR indices, __gm__ int32_t* status, uint32_t core,
                           uint32_t version)
{
    bool packed = t.mode & wire::ModePacked, pa = t.mode & wire::ModePaged;
    uint32_t p = t.mode & wire::PoolMask, budget = t.topk / p - 1;
    uint32_t total = packed ? t.rows : t.batches * t.rows;
    uint32_t batches = plan[wire::Batches], capacity = t.emptyKey ? 0 : t.capacity;
    const auto flags = plan[wire::Flags];
    const auto expected = (p << wire::PoolShift) | ((budget + 1) << wire::SlotShift);
    const auto rowLimit = plan[wire::RowLimit], poolLimit = plan[wire::PoolLimitPlusOne];
    if (plan[wire::Heads] != t.heads || (flags >> wire::PoolShift) != (expected >> wire::PoolShift)) {
        Reject(t, indices, status, core, -2);
        return;
    }
    if ((!packed && rowLimit && rowLimit != t.rows) ||
        (pa ? poolLimit > capacity + 1 : (!packed && poolLimit && poolLimit != capacity + 1)) ||
        (packed && (plan[wire::TotalRows] != total || (!pa && plan[wire::TotalPools] != capacity)))) {
        Reject(t, indices, status, core, -4);
        return;
    }
    const auto records = plan + wire::HeaderWords;
    const uint32_t advance = plan[wire::RowAdvance], needsMerge = plan[wire::NeedsMerge];
    const bool pair = advance == 2 * t.cores;
    const uint32_t planRows = rowLimit ? rowLimit : wire::MaxRows;
    const uint32_t planTotal = packed ? total : batches * planRows;
    if ((pair &&
         ((flags & wire::HasQ) || packed || pa || (t.rows & 1) || t.heads > wire::MaxPairHeads || total < advance)) ||
        (needsMerge && !t.canMerge)) {
        Reject(t, indices, status, core, -2);
        return;
    }
    constexpr uint32_t rowsField = wire::Rows, poolsField = wire::Pools, startField = wire::StartToken;
    uint32_t qEnd = 0, kEnd = 0;
    for (uint32_t b = 0; b < batches; ++b) {
        const auto d = records + wire::BatchWords * b;
        const uint32_t rows = d[rowsField], pools = d[poolsField], start = d[startField];
        if (rows > t.rows || pools > capacity ||
            (packed && (rows > total - qEnd || (!pa && pools > capacity - kEnd)))) {
            Reject(t, indices, status, core, -4);
            return;
        }
        const uint32_t tokens = pools * p, stride = d[wire::ListStride], parts = d[wire::Parts];
        const uint32_t step = d[wire::ShardPools];
        if ((!packed && !rows) || rows > wire::MaxRows || pools > wire::MaxPools || d[wire::QueryBase] != qEnd ||
            d[wire::KeyBase] != kEnd || start > tokens + p - 1 || start + rows - tokens >= p ||
            (rowLimit && rows > rowLimit) || (poolLimit && pools >= poolLimit) || !parts ||
            parts > wire::MaxWaveParts || (parts & (parts - 1))) {
            Reject(t, indices, status, core, -2);
            return;
        }
        if (parts > 1 && (planTotal > t.cores / parts || pools > wire::LegacyMaxPools || !budget || stride < budget ||
                          stride > MaxKeep || stride % (storage::Block / sizeof(uint16_t)) || parts * stride > t.topk ||
                          step < budget || step > pools / parts || step % wire::ShardAlignment ||
                          start / p < (parts - 1) * step + budget)) {
            Reject(t, indices, status, core, -2);
            return;
        }
        qEnd += rows;
        kEnd += pools;
    }
    // No job pointer is formed until PlanError has accepted the version/C.
    auto jobs = plan + wire::GeneralJobBase(version);
    auto job = jobs + wire::JobWords * core;
    // A v5 RowAdvance can also match a paired plan of half the width. The
    // zeroed unused slots disambiguate without touching beyond its 32 jobs.
    const bool wrongWidth =
        version == wire::GeneralVersion &&
        ((t.cores > 1 && !UsedJob(jobs, t.cores - 1)) || (t.cores < wire::LegacyCoreGroups && UsedJob(jobs, t.cores)));
    if (wrongWidth || qEnd != plan[wire::TotalRows] || kEnd != plan[wire::TotalPools] ||
        !ValidJobs(jobs, records, t.cores, planTotal, batches, packed, planRows, needsMerge)) {
        Reject(t, indices, status, core, -2);
        return;
    }
    const uint32_t group = pair ? 2 : 1;
    if (planTotal > t.cores / 2 && (job[wire::FirstRow] != core * group || job[wire::Part] || job[wire::MergeCount])) {
        RejectRows(t, indices, status, -2, core * group, total, advance, group);
        return;
    }
    GlobalTensor<F8> query, key;
    GlobalTensor<float> w, dq, dk;
    GlobalTensor<int32_t> output;
    query.SetGlobalBuffer(reinterpret_cast<__gm__ F8*>(q));
    key.SetGlobalBuffer(reinterpret_cast<__gm__ F8*>(k));
    w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weights));
    dq.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qs));
    dk.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ks));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
    Selector sel;
    uint32_t first = job[wire::FirstRow], part = job[wire::Part], b = 0;
    uint32_t merge = 0, mergePos = 0, stride = 0;
    bool failed = false;
    GlobalTensor<uint16_t> partial;
    uint32_t sub = 0;
    if ASCEND_IS_AIV {
        if (pair)
            sub = GetSubBlockIdx();
        else if (GetSubBlockIdx())
            first = total;
    }
    for (uint32_t row = first; row < total; row += advance) {
        if (!packed) b = row / t.rows;
        auto doc = plan + wire::HeaderWords + wire::BatchWords * b;
        if (packed) {
            while (b + 1 < batches && row >= doc[wire::BatchWords + wire::QueryBase]) {
                ++b;
                doc += wire::BatchWords;
            }
        }
        uint32_t j = row - (packed ? doc[wire::QueryBase] : b * t.rows);
        uint32_t pos = doc[startField] + j, history = pos / p, pools = doc[poolsField];
        uint64_t base = pa ? 0 : (packed ? doc[wire::KeyBase] : uint64_t(b) * t.block);
        const auto activeRows = doc[rowsField];
        bool ok = j < activeRows;
        uint32_t parts = doc[wire::Parts], step = doc[wire::ShardPools];
        stride = doc[wire::ListStride];
        auto pages = pa ? reinterpret_cast<__gm__ int32_t*>(table) + b * t.width : nullptr;
        if (ok && pa) {
            for (uint32_t m = 0; m < (pools + t.block - 1) / t.block; ++m) ok &= uint32_t(pages[m]) < t.pages;
        }
        uint32_t lo = part * step, n = part + 1 == parts ? history - lo : step;
        uint64_t a = uint64_t(row) * t.heads, offset = uint64_t(row) * t.topk;
        if (pair) {
            uint32_t longer = (pos + 1) / p;
            bool both = ok && j + 1 < activeRows && longer <= pools && history > budget;
            if (both) {
                if ASCEND_IS_AIC {
                    Cube<2, false, true>(query[a * 128], key[base * 128], nullptr, longer, t.heads);
                } else {
                    a += sub * t.heads;
                    VectorRow<true>(sel, w[a], dq[a], dk[base], nullptr, t.block, t.heads, 0, longer, budget,
                                    (pos + sub) / p);
                    sel.Write(output[offset + sub * t.topk], t.topk, p, pos + sub, true);
                }
                if (row + advance < total) AckHandoff();
                continue;
            }
            // A short, stale or direct pair cannot enter the shared handoff.
            if ASCEND_IS_AIV {
                if (sub) continue;
            }
            for (uint32_t r = 0; r < 2; ++r) {
                bool active = ok && j + r < activeRows;
                if (active && (pos + r) / p > budget) {
                    if ASCEND_IS_AIC {
                        Cube<2, true>(query[(a + r * t.heads) * 128], key[base * 128], nullptr, (pos + r) / p, t.heads);
                    } else {
                        VectorRow(sel, w[a + r * t.heads], dq[a + r * t.heads], dk[base], nullptr, t.block, t.heads, 0,
                                  (pos + r) / p, budget);
                    }
                }
                if ASCEND_IS_AIV {
                    failed |= !active && j + r < activeRows;
                    sel.Write(output[offset + r * t.topk], t.topk, p, pos + r, active);
                }
                if (active && (pos + r) / p > budget &&
                    (row + advance < total || (!r && j + 1 < activeRows && longer > budget)))
                    AckHandoff(true);
            }
            continue;
        }
        if (ok && history > budget) {
            if ASCEND_IS_AIC {
                Cube<2, true>(query[a * 128], key[base * 128], pages, n, t.heads, t.block, lo);
            } else {
                VectorRow(sel, w[a], dq[a], dk[base], pages, t.block, t.heads, lo, n, budget);
            }
        }
        if ASCEND_IS_AIV {
            failed |= !ok && j < activeRows;
            if (ok && parts > 1) {
                partial.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(indices) + offset * 2);
                Fence<HardEvent::V_MTE3>();
                DataCopy(partial[2 * part * stride], sel.keep, stride);
                DataCopy(partial[(2 * part + 1) * stride], sel.keep[MaxKeep], stride);
                merge = job[wire::MergeCount];
                mergePos = pos;
            } else if (!part)
                sel.Write(output[offset], t.topk, p, pos, ok);
        }
        if (ok && history > budget && row + advance < total) AckHandoff(true);
    }
    if ASCEND_IS_AIV {
        if (needsMerge) {
            SyncSelection(t, status, core);
            if (merge) {
                sel.Merge(partial, merge, stride, budget);
                sel.Write(output[uint64_t(first) * t.topk], t.topk, p, mergePos, true);
            }
        }
        if (failed) status[0] = -3;
    }
}
}  // namespace pki_general
