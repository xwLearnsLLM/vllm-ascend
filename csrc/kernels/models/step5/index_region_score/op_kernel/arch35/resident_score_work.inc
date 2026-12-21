// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Shared resident work geometry and tile traversal. Each policy keeps its own request cursor.
namespace Scheduling = SparseIndexer::Common::Block;

struct Band {
    uint32_t firstQuery;
    uint32_t endQuery;
    int64_t firstPosition;
};

struct WorkCoord {
    uint32_t request;
    Band band;
    uint32_t firstMacro;
    uint32_t endMacro;
};

#if IRS_ADAPTIVE_RESIDENT_WORK
enum class Residency { Query, Key, Rotate };

template <Residency Mode>
struct TaskPolicy {
#else
struct Tasks {
#endif
    using Coord = WorkCoord;

    struct State {
        const PagedTilingData *tiling;
        __gm__ const int32_t *cu;
        __gm__ const int32_t *kv;
        uint32_t request;
        uint32_t nextQuery;
        uint64_t prefix;
        uint64_t first;
        uint64_t end;
#if !IRS_ADAPTIVE_RESIDENT_WORK
        uint32_t uniformMacros = 0U;
        int64_t uniformPosition = 0;
#if IRS_QUERY_RESIDENT_GUARDED
        uint32_t maxBandRows = 0U;
        uint64_t fullMacroCount = 0U;
#endif
#endif
    };

    __aicore__ static inline uint32_t BatchEnd(const PagedTilingData &t)
    {
        return t.batchTokens == 0U ? t.totalTokens : t.batchBegin + t.batchCount;
    }

    __aicore__ static inline bool NextBand(State &s, Band &band)
    {
        const auto &t = *s.tiling;
        while (s.request < t.numRequests) {
            const int32_t start = s.cu[s.request];
            const int32_t stop = s.cu[s.request + 1U];
            if (start < 0 || stop <= start || static_cast<uint32_t>(stop) > t.totalTokens) {
                ++s.request;
                continue;
            }
            const uint32_t lower = static_cast<uint32_t>(start);
            const uint32_t begin = PagedMax(PagedMax(s.nextQuery, lower), t.batchBegin);
            const uint32_t end = PagedMin(static_cast<uint32_t>(stop), BatchEnd(t));
            if (begin >= end) {
                ++s.request;
                continue;
            }
            uint32_t bandRows = kQueryBand;
#if IRS_ADAPTIVE_RESIDENT_WORK
            if constexpr (Mode == Residency::Key) {
                bandRows = 2U * kQueryBand;
            } else
#endif
            if (t.numRequests == 1U && end - lower > kQueryBand && t.qShardCount != 0U) {
                const uint32_t rowsPerPairGroup = (BatchEnd(t) - t.batchBegin - 1U) / t.qShardCount + 1U;
                bandRows = PagedMin(kPlanBandMax, PagedAlignUp(rowsPerPairGroup, kRowsPerCube));
            }
            const int64_t firstPosition =
                static_cast<int64_t>(s.kv[s.request]) - (stop - start) + (begin - lower);
            band = {begin, begin + PagedMin(bandRows, end - begin), firstPosition};
            s.nextQuery = band.endQuery;
            return true;
        }
        return false;
    }

    __aicore__ static inline uint32_t MacroCount(const PagedTilingData &t, const Band &b)
    {
        const uint32_t visible = ResidentVisible(t, b.firstPosition + b.endQuery - b.firstQuery - 1U);
        return (visible + kMacroColumns - 1U) / kMacroColumns;
    }

#if IRS_ADAPTIVE_RESIDENT_WORK
    __aicore__ static inline uint32_t MacroCost(const Band &band)
    {
        if constexpr (Mode == Residency::Key) {
            constexpr uint32_t keyLoadCost = kDimension / kPagedInputC0;
            const uint32_t panels = (band.endQuery - band.firstQuery + kRowsPerCube - 1U) / kRowsPerCube;
            return keyLoadCost + panels * (kMacroColumns / kColumns);
        }
        return 1U;
    }

    __aicore__ static inline State Own(const PagedTilingData &t, GM_ADDR cu, GM_ADDR kv, uint32_t pair)
    {
        State state{&t, reinterpret_cast<__gm__ const int32_t *>(cu),
            reinterpret_cast<__gm__ const int32_t *>(kv), 0U, 0U, 0U, 0U, 0U};
        State scan = state;
        Band band;
        uint64_t total = 0U;
        while (NextBand(scan, band)) {
            total += static_cast<uint64_t>(MacroCount(t, band)) * MacroCost(band);
#else
#if IRS_QUERY_RESIDENT_GUARDED
    struct Q4CostPrefix {
        static constexpr uint32_t kCapacity = kQueryBand / kDecodeRows;
        uint32_t macros[kCapacity + 1U];
        uint32_t weight[kCapacity + 1U];
        uint32_t regions[kCapacity + 1U];
        uint32_t shared[kCapacity + 1U];
        uint32_t active[kCapacity + 1U];

        struct Cost { uint32_t bands, cube, vector, work; };
        static constexpr uint32_t kQuerySetup = 1U, kReductionSetup = 1U;

        // Scheduling units count macros, direct-Key surcharges and stage setup.
        __aicore__ static inline uint32_t Work(uint32_t count, uint32_t packed, uint32_t bands)
        {
            return count + (count - packed) + bands * (kQuerySetup + kReductionSetup);
        }

        __aicore__ inline void Add(uint32_t request, uint32_t visible, bool aligned = false)
        {
            const uint32_t count = (visible + kMacroColumns - 1U) / kMacroColumns;
            macros[request + 1U] = macros[request] + count;
            if (aligned) {
                weight[request + 1U] = weight[request] + 2U * Work(count, count - PagedMin(count, 2U), 1U);
                return;
            }
            const uint32_t full = visible / kMacroColumns;
            weight[request + 1U] = weight[request] + (visible == 0U ? 0U : visible + 3U * kMacroColumns);
            regions[request + 1U] = regions[request] + visible;
            shared[request + 1U] = shared[request] + (full > 1U ? full - 1U : 0U);
            active[request + 1U] = active[request] + (count != 0U);
        }

        __aicore__ inline void InitUniform(uint32_t count, uint32_t visible, bool aligned = false)
        {
            macros[0] = weight[0] = regions[0] = shared[0] = active[0] = 0U;
            for (uint32_t request = 0U; request < count; ++request) Add(request, visible, aligned);
        }

        __aicore__ inline uint32_t RequestAt(uint32_t requests, uint32_t macro) const
        {
            return Scheduling::FindScoreWorkItem(macros, requests, macro);
        }

        __aicore__ inline uint32_t Cut(uint32_t requests, uint32_t pairs, uint32_t boundary) const
        {
            if (boundary == pairs) return macros[requests];
            const uint32_t target = Scheduling::ScoreWorkTarget(weight[requests], pairs, boundary);
            const uint32_t low = Scheduling::FindScoreWorkItem(weight, requests, target);
            if (low == requests) return macros[requests];
            const uint32_t residual = target - weight[low];
            const uint32_t local = residual > 3U * kMacroColumns ?
                (residual - 3U * kMacroColumns) / kMacroColumns : 0U;
            return macros[low] + PagedMin(local, macros[low + 1U] - macros[low] - 1U);
        }

        __aicore__ inline uint32_t CutAlignedTails(uint32_t requests, uint32_t pairs,
            uint32_t boundary, uint32_t &request) const
        {
            const uint32_t target = Scheduling::ScoreWorkTarget(weight[requests], pairs, boundary);
            request = Scheduling::FindScoreWorkItem(weight, requests, target);
            if (request == requests) return macros[requests];
            const uint32_t count = macros[request + 1U] - macros[request];
            const uint32_t residual = target - weight[request];
            // A full-macro split adds one direct load and two stage setups.
            constexpr uint32_t splitSetup = 1U + kQuerySetup + kReductionSetup;
            uint32_t offset = PagedMin(residual > splitSetup ? (residual - splitSetup) / 2U : 0U, count - 1U);
            // A tail-only suffix already used direct DMA before the split.
            if (offset != 0U && offset + 1U == count &&
                residual < 2U * (offset + kQuerySetup + kReductionSetup)) --offset;
            return macros[request] + offset;
        }

        __aicore__ static inline Cost AddCost(Cost a, Cost b)
        {
            return {a.bands + b.bands, a.cube + b.cube, a.vector + b.vector, a.work + b.work};
        }

        __aicore__ inline Cost Whole(uint32_t first, uint32_t stop) const
        {
            const uint32_t count = macros[stop] - macros[first];
            const uint32_t packed = shared[stop] - shared[first];
            const uint32_t bands = active[stop] - active[first];
            return {bands, regions[stop] - regions[first] - packed * 256U,
                packed * 256U, Work(count, packed, bands)};
        }

        __aicore__ inline Cost Partial(uint32_t request, uint32_t first, uint32_t stop) const
        {
            const uint32_t visible = regions[request + 1U] - regions[request];
            const uint32_t begin = first - macros[request], high = stop - macros[request];
            const uint32_t fullStop = PagedMin(high, visible / kMacroColumns);
            const uint32_t packed = fullStop > begin + 1U ? fullStop - begin - 1U : 0U;
            const uint32_t valid = PagedMin(high * kMacroColumns, visible) - begin * kMacroColumns;
            const uint32_t count = high - begin;
            return {1U, valid - packed * 256U, packed * 256U, Work(count, packed, 1U)};
        }

        __aicore__ inline Cost Interval(uint32_t requests, uint32_t first, uint32_t stop) const
        {
            if (first >= stop) return {};
            const uint32_t a = RequestAt(requests, first), b = RequestAt(requests, stop - 1U);
            if (a == b) return Partial(a, first, stop);
            return AddCost(AddCost(Partial(a, first, macros[a + 1U]), Whole(a + 1U, b)),
                Partial(b, macros[b], stop));
        }

        __aicore__ inline uint32_t Refine(uint32_t requests, uint32_t first,
            uint32_t original, uint32_t stop) const
        {
            const auto left = Interval(requests, first, original), right = Interval(requests, original, stop);
            uint32_t peakWork = PagedMax(left.work, right.work), peakCube = PagedMax(left.cube, right.cube);
            uint32_t chosen = original;
            constexpr int32_t radius = 2;
            bool incremental = false;
            if (original - first > radius && stop - original > radius) {
                const uint32_t request = RequestAt(requests, original);
                const uint32_t begin = macros[request];
                const uint32_t fullStop = begin + (regions[request + 1U] - regions[request]) / kMacroColumns;
                incremental = original - begin > radius && original + radius < fullStop;
            }
            for (int32_t shift = -radius; shift <= radius; ++shift) {
                const int64_t point = static_cast<int64_t>(original) + shift;
                if (shift == 0 || point < first || point > stop) continue;
                uint32_t work, cube;
                if (incremental) {
                    // Both ranges retain their request segment and its direct first macro. Each
                    // moved macro exchanges one Packed macro, leaving the combined costs unchanged.
                    const uint32_t workDelta = static_cast<uint32_t>(shift);
                    const uint32_t cubeDelta = workDelta * (kMacroColumns / 2U);
                    work = PagedMax(left.work + workDelta, right.work - workDelta);
                    cube = PagedMax(left.cube + cubeDelta, right.cube - cubeDelta);
                } else {
                    const auto a = Interval(requests, first, point), b = Interval(requests, point, stop);
                    if (a.cube + b.cube > left.cube + right.cube || a.bands + b.bands > left.bands + right.bands ||
                        a.vector + b.vector < left.vector + right.vector) continue;
                    work = PagedMax(a.work, b.work);
                    cube = PagedMax(a.cube, b.cube);
                }
                if (work <= peakWork && cube <= peakCube && (work < peakWork || cube < peakCube)) {
                    chosen = static_cast<uint32_t>(point);
                    peakWork = work;
                    peakCube = cube;
                }
            }
            return chosen;
        }
    };

    __aicore__ static inline uint32_t DecodeVisible(const PagedTilingData &t, int32_t length,
        bool shiftRegions, uint32_t regionShift)
    {
        const uint32_t last = length > 1 ? static_cast<uint32_t>(length - 1) : 0U;
        const uint32_t regions = shiftRegions ? last >> regionShift : last / t.regionSize;
        const uint32_t visible = regions;
        return visible < t.seqK ? visible : t.seqK;
    }

    __aicore__ static inline bool TryOwnShortQ4(const PagedTilingData &t, GM_ADDR cu, GM_ADDR kv,
        uint32_t pair, State &owner, TopKRequestCosts *topk)
    {
        constexpr uint32_t maxRequests = kQueryBand / kDecodeRows;
        // Q4 requests fit one band, so keep exact local metadata prefixes.
        if (t.numRequests == 0U || t.numRequests > maxRequests ||
            t.totalTokens != kDecodeRows * t.numRequests || t.batchBegin != 0U || t.regionSize == 0U ||
            BatchEnd(t) != t.totalTokens || t.usedCubeCores == 0U ||
            t.seqK > UINT32_MAX / maxRequests - 3U * kMacroColumns ||
            t.cacheStridePage <= static_cast<uint64_t>(t.summariesPerPage) * kDimension ||
            t.cacheStrideRegion != kDimension) {
            return false;
        }
        const auto *bounds = reinterpret_cast<__gm__ const int32_t *>(cu);
        const auto *lengths = reinterpret_cast<__gm__ const int32_t *>(kv);
        if (bounds[0] != 0) {
            return false;
        }
        owner = State{&t, bounds, lengths, 0U, 0U, 0U, 0U, 0U};
        const int32_t firstLength = lengths[0];
        const bool shiftRegions = (t.regionSize & (t.regionSize - 1U)) == 0U;
        const uint32_t regionShift = static_cast<uint32_t>(__builtin_ctz(t.regionSize));
        const uint32_t firstVisible = DecodeVisible(t, firstLength, shiftRegions, regionShift);
        const uint32_t firstMacros = (firstVisible + kMacroColumns - 1U) / kMacroColumns;
        const uint32_t firstFull = firstVisible / kMacroColumns;
        uint64_t total = 0U;
        uint32_t uniformRequests = t.numRequests;
        Q4CostPrefix geometry;
        bool alignedTails = firstVisible % kMacroColumns == kMacroColumns - 1U;
        uint32_t minVisible = firstVisible, maxVisible = firstVisible, previousVisible = firstVisible;
        bool increasing = true, decreasing = true;
        for (uint32_t request = 0U; request < t.numRequests; ++request) {
            if (bounds[request + 1U] != static_cast<int32_t>(kDecodeRows * (request + 1U))) {
                return false;
            }
            if (request == 0U) {
                continue;
            }
            const int32_t length = lengths[request];
            if (uniformRequests == t.numRequests && length == firstLength) {
                continue;
            }
            if (uniformRequests == t.numRequests) {
                uniformRequests = request;
                total = static_cast<uint64_t>(firstMacros) * request;
                owner.fullMacroCount = static_cast<uint64_t>(firstFull) * request;
                geometry.InitUniform(request, firstVisible, alignedTails);
            }
            const uint32_t visible = DecodeVisible(t, length, shiftRegions, regionShift);
            increasing = increasing && visible >= previousVisible;
            decreasing = decreasing && visible <= previousVisible;
            previousVisible = visible;
            const uint32_t macros = (visible + kMacroColumns - 1U) / kMacroColumns;
            if (alignedTails && visible % kMacroColumns != kMacroColumns - 1U) {
                // Materialize the original cost prefixes only when a partial
                // geometry needs them. The preceding tail lengths are exact.
                geometry.weight[0] = geometry.regions[0] = geometry.shared[0] = geometry.active[0] = 0U;
                for (uint32_t i = 0U; i < request; ++i) {
                    const uint32_t previous = geometry.macros[i + 1U] - geometry.macros[i];
                    geometry.Add(i, previous * kMacroColumns - 1U);
                }
                alignedTails = false;
            }
            geometry.Add(request, visible, alignedTails);
            minVisible = PagedMin(minVisible, visible);
            maxVisible = PagedMax(maxVisible, visible);
            if (topk != nullptr) {
                // Uniform requests retain the original no-capture fast path.
                for (uint32_t previous = topk->count; previous < uniformRequests; ++previous) {
                    topk->Observe(previous, kDecodeRows * previous, kDecodeRows * (previous + 1U), firstVisible);
                }
                topk->Observe(request, kDecodeRows * request, kDecodeRows * (request + 1U), visible);
            }
            total += macros;
            owner.fullMacroCount += visible / kMacroColumns;
        }
        if (uniformRequests == t.numRequests) {
            total = static_cast<uint64_t>(firstMacros) * t.numRequests;
            owner.fullMacroCount = static_cast<uint64_t>(firstFull) * t.numRequests;
        }
        const auto range = Scheduling::SplitScoreWork(total, t.usedCubeCores, pair);
        owner.first = range.first;
        owner.end = range.end;
        owner.maxBandRows = kDecodeRows;
        if (uniformRequests == t.numRequests || total == 0U) {
            if (firstMacros != 0U && uniformRequests == t.numRequests) {
                owner.uniformMacros = firstMacros;
                owner.uniformPosition = static_cast<int64_t>(firstLength) - kDecodeRows;
            }
            return true;
        }
        const bool rebalance = t.groups == 1U && t.headsPerGroup == kHeadCount &&
            t.summariesPerPage == 16U && t.usedCubeCores % 2U == 0U &&
            maxVisible - minVisible > kMacroColumns &&
            // Monotone dense requests retain equal quotas when each covers half a core's work.
            (alignedTails || !(increasing || decreasing) ||
                2U * static_cast<uint64_t>(minVisible / kMacroColumns) * t.usedCubeCores < total) &&
            owner.fullMacroCount >= static_cast<uint64_t>(kMinFullMacrosPerPair) * t.usedCubeCores;
        if (rebalance) {
            if (alignedTails) {
                uint32_t nextRequest;
                owner.first = geometry.CutAlignedTails(t.numRequests, t.usedCubeCores, pair, owner.request);
                owner.end = geometry.CutAlignedTails(t.numRequests, t.usedCubeCores, pair + 1U, nextRequest);
                owner.prefix = geometry.macros[owner.request];
                owner.nextQuery = kDecodeRows * owner.request;
                return true;
            }
            const uint32_t group = pair / 2U * 2U;
            const uint32_t first = geometry.Cut(t.numRequests, t.usedCubeCores, group);
            const uint32_t stop = geometry.Cut(t.numRequests, t.usedCubeCores, group + 2U);
            const uint32_t middle = geometry.Refine(t.numRequests, first,
                geometry.Cut(t.numRequests, t.usedCubeCores, group + 1U), stop);
            owner.first = pair % 2U == 0U ? first : middle;
            owner.end = pair % 2U == 0U ? middle : stop;
        }
        const uint32_t uniformTotal = firstMacros * uniformRequests;
        if (owner.first < uniformTotal) {
            owner.request = static_cast<uint32_t>(owner.first / firstMacros);
            owner.prefix = static_cast<uint64_t>(owner.request) * firstMacros;
        } else {
            owner.request = uniformRequests;
            while (owner.request < t.numRequests && geometry.macros[owner.request + 1U] <= owner.first) {
                ++owner.request;
            }
            owner.prefix = geometry.macros[owner.request];
        }
        owner.nextQuery = kDecodeRows * owner.request;
        return true;
    }

    template <bool DirectFast = false>
    __aicore__ static inline State Own(const PagedTilingData &t, GM_ADDR cu, GM_ADDR kv, uint32_t pair,
        TopKRequestCosts *topk = nullptr)
    {
        if constexpr (DirectFast) {
            State shortOwner;
            if (TryOwnShortQ4(t, cu, kv, pair, shortOwner, topk)) {
                return shortOwner;
            }
            if (topk != nullptr) *topk = TopKRequestCosts{};
        }
#else
    __aicore__ static inline State Own(const PagedTilingData &t, GM_ADDR cu, GM_ADDR kv, uint32_t pair,
        TopKRequestCosts *topk = nullptr)
    {
#endif
        State state{&t, reinterpret_cast<__gm__ const int32_t *>(cu),
            reinterpret_cast<__gm__ const int32_t *>(kv), 0U, 0U, 0U, 0U, 0U};
        const uint32_t batchEnd = BatchEnd(t);
        if (t.numRequests != 0U && t.totalTokens / kDecodeRows == t.numRequests &&
            t.totalTokens % kDecodeRows == 0U && t.batchBegin % kDecodeRows == 0U &&
            batchEnd % kDecodeRows == 0U && batchEnd > t.batchBegin) {
            const uint32_t req0 = t.batchBegin / kDecodeRows;
            const uint32_t req1 = batchEnd / kDecodeRows;
            const int32_t length = state.kv[req0];
            bool uniform = state.cu[req0] == static_cast<int32_t>(t.batchBegin);
            for (uint32_t request = req0; uniform && request < req1; ++request) {
                uniform = state.cu[request + 1U] == static_cast<int32_t>((request + 1U) * kDecodeRows) &&
                          state.kv[request] == length;
            }
            const int64_t position = static_cast<int64_t>(length) - kDecodeRows;
#if IRS_QUERY_RESIDENT_GUARDED
            const uint32_t visible = DirectFast ? ResidentVisible(t, position + kDecodeRows - 1U) : 0U;
            const uint32_t macros = DirectFast ? (visible + kMacroColumns - 1U) / kMacroColumns :
                MacroCount(t, {0U, kDecodeRows, position});
#else
            const uint32_t macros = MacroCount(t, {0U, kDecodeRows, position});
#endif
            if (uniform && macros != 0U) {
                const uint64_t total = static_cast<uint64_t>(req1 - req0) * macros;
                state.uniformMacros = macros;
                state.uniformPosition = position;
#if IRS_QUERY_RESIDENT_GUARDED
                state.maxBandRows = kDecodeRows;
                state.fullMacroCount = static_cast<uint64_t>(req1 - req0) *
                    ((DirectFast ? visible : ResidentVisible(t, position + kDecodeRows - 1U)) / kMacroColumns);
#endif
                const auto range = Scheduling::SplitScoreWork(total, t.usedCubeCores, pair);
                state.first = range.first;
                state.end = range.end;
                return state;
            }
        }
        State scan = state;
        Band band;
        uint64_t total = 0U;
#if IRS_QUERY_RESIDENT_GUARDED
        // Each nonempty request fits one band under this bound, so these
        // optional density statistics cannot qualify the Packed path.
        const bool skipDensity = DirectFast && t.totalTokens <= kQueryBand &&
            static_cast<uint64_t>(t.numRequests) * (t.seqK / kMacroColumns) <
                static_cast<uint64_t>(kMinFullMacrosPerPair) * t.usedCubeCores;
        const bool collectDensity = !skipDensity &&
            t.cacheStridePage > static_cast<uint64_t>(t.summariesPerPage) * kDimension &&
            t.cacheStrideRegion == kDimension;
#endif
        while (NextBand(scan, band)) {
            const uint32_t visible = ResidentVisible(t, band.firstPosition + band.endQuery - band.firstQuery - 1U);
            if (topk != nullptr) topk->Observe(scan.request, band.firstQuery, band.endQuery, visible);
            total += (visible + kMacroColumns - 1U) / kMacroColumns;
#if IRS_QUERY_RESIDENT_GUARDED
            if (collectDensity) {
                state.maxBandRows = PagedMax(state.maxBandRows, band.endQuery - band.firstQuery);
                state.fullMacroCount += visible / kMacroColumns;
            }
#endif
#endif
        }
        const auto range = Scheduling::SplitScoreWork(total, t.usedCubeCores, pair);
        state.first = range.first;
        state.end = range.end;
        return state;
    }

    __aicore__ static inline bool Next(State &s, Coord &work)
    {
#if !IRS_ADAPTIVE_RESIDENT_WORK
        if (s.uniformMacros != 0U) {
            if (s.first >= s.end) {
                return false;
            }
            const uint32_t req = s.tiling->batchBegin / kDecodeRows +
                static_cast<uint32_t>(s.first / s.uniformMacros);
            const uint32_t firstMacro = static_cast<uint32_t>(s.first % s.uniformMacros);
            const uint32_t count = static_cast<uint32_t>(s.end - s.first);
            const uint32_t owned = PagedMin(count, s.uniformMacros - firstMacro);
            work = {req, {kDecodeRows * req, kDecodeRows * (req + 1U), s.uniformPosition},
                firstMacro, firstMacro + owned};
            s.first += owned;
            return true;
        }
#endif
        Band band;
        while (s.prefix < s.end && NextBand(s, band)) {
#if IRS_ADAPTIVE_RESIDENT_WORK
            const uint32_t cost = MacroCost(band);
            const uint64_t end = s.prefix + static_cast<uint64_t>(MacroCount(*s.tiling, band)) * cost;
#else
            const uint64_t end = s.prefix + MacroCount(*s.tiling, band);
#endif
            const uint64_t firstOwned = s.prefix < s.first ? s.first : s.prefix;
            const uint64_t endOwned = end < s.end ? end : s.end;
            const uint64_t prefix = s.prefix;
            s.prefix = end;
            if (firstOwned < endOwned) {
#if IRS_ADAPTIVE_RESIDENT_WORK
                const uint32_t first = static_cast<uint32_t>((firstOwned - prefix + cost - 1U) / cost);
                const uint32_t stop = static_cast<uint32_t>((endOwned - prefix + cost - 1U) / cost);
                if (first < stop) {
                    work = {s.request, band, first, stop};
                    return true;
                }
#else
                work = {s.request, band, static_cast<uint32_t>(firstOwned - prefix),
                    static_cast<uint32_t>(endOwned - prefix)};
                return true;
#endif
            }
        }
        return false;
    }
};

#if !IRS_ADAPTIVE_RESIDENT_WORK
__aicore__ inline bool HasCompleteDecodeMacros(const PagedTilingData &t, int64_t position)
{
    return position == kDecodeHistory &&
        t.regionSize == kDecodeRegionSize && t.seqK >= kDecodeColumns;
}

__aicore__ inline bool UsePageDmaMessages(const PagedTilingData &t, const Tasks::State &owner)
{
    return sizeof(QkInputType) == 1U && HasCompleteDecodeMacros(t, owner.uniformPosition) &&
        owner.uniformMacros == kDecodeColumns / kMacroColumns &&
        t.summariesPerPage == 16U && t.pageCols >= 1024U && t.blockTableStrideRequest % 8U == 0U &&
        UseStridedPagedKeyCopy(t.cacheStridePage, t.cacheStrideRegion, t.summariesPerPage,
            QkInputDim(t), t.numPhysicalPages, t.seqK);
}

__aicore__ __attribute__((noinline)) inline void ProducePageDmaMessages(
    const PagedTilingData &t, GM_ADDR table, Tasks::State &owner, TPipe *pipe)
{
    for (uint32_t slot = 0U; slot < kSlots; ++slot) {
        Sync::AivArriveVecReady(slot);
    }
    TBuf<TPosition::VECCALC> tableBuffer;
    pipe->InitBuffer(tableBuffer, 128U);
    auto local = tableBuffer.Get<int32_t>();
    const auto *page = reinterpret_cast<__ubuf__ const int32_t *>(local.GetPhyAddr());
    GlobalTensor<int32_t> meta;
    meta.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(table));
    const auto event = pipe->AllocEventID<HardEvent::MTE2_S>();
    uint32_t sequence = 0U;
    Tasks::Coord work;
    while (Tasks::Next(owner, work)) {
        for (uint32_t macro = work.firstMacro; macro < work.endMacro; ++macro) {
            if (sequence >= kPageDmaDepth) {
                AscendC::CrossCoreWaitFlag<4, PIPE_S>(kPageDmaConsumed);
            }
            auto *msg = PageDmaRing() + (sequence++ % kPageDmaDepth);
            const uint64_t index = static_cast<uint64_t>(work.request) * t.blockTableStrideRequest + macro * 32U;
            DataCopy(local, meta[index], 32U);
            SetFlag<HardEvent::MTE2_S>(event);
            WaitFlag<HardEvent::MTE2_S>(event);
            const int64_t firstDelta = static_cast<int64_t>(page[1]) - page[0];
            if (firstDelta > 0 && static_cast<int64_t>(page[2]) - page[1] == firstDelta) {
                // Let the Cube loader recognize and coalesce a positive affine run.
                msg->count = 0U;
                AscendC::CrossCoreSetFlag<4, PIPE_S>(kPageDmaReady);
                continue;
            }
            uint32_t count = 0U;
            uint32_t i = 0U;
            for (; i < 32U;) {
                const uint32_t current = static_cast<uint32_t>(page[i]);
                if (current >= t.numPhysicalPages) {
                    break;
                }
                const uint32_t next = i + 1U < 32U ? static_cast<uint32_t>(page[i + 1U]) : t.numPhysicalPages;
                const bool paired = next > current && next < t.numPhysicalPages;
                const uint64_t header = static_cast<uint64_t>(current) * t.cacheStridePage |
                    (static_cast<uint64_t>(i) << 40U) | (static_cast<uint64_t>(paired) << 45U);
                msg->packed[count][0] = header;
                msg->packed[count][1] = paired ? static_cast<uint64_t>(next - current) * t.cacheStridePage : 0U;
                ++count;
                i += paired ? 2U : 1U;
            }
            msg->count = i == 32U ? count : 0U;
            AscendC::CrossCoreSetFlag<4, PIPE_S>(kPageDmaReady);
        }
    }
    for (uint32_t i = 0U; i < PagedMin(kPageDmaDepth, sequence); ++i) {
        AscendC::CrossCoreWaitFlag<4, PIPE_S>(kPageDmaConsumed);
    }
    pipe->ReleaseEventID<HardEvent::MTE2_S>(event);
}

using Scheduler = SparseIndexer::Common::Block::BlockScheduler<Tasks>;
#endif

struct Tile {
    uint32_t query;
    uint32_t rows;
    uint32_t key;
    uint32_t columns;
};

__aicore__ inline uint32_t Extent(const PagedTilingData &t, const Band &b, uint32_t macro)
{
    const uint32_t firstKey = macro * kMacroColumns;
    const uint32_t visible = ResidentVisible(t, b.firstPosition + b.endQuery - b.firstQuery - 1U);
    return PagedMin(kMacroColumns, visible - firstKey);
}

#if IRS_QUERY_RESIDENT_GUARDED
template <bool DirectFast = false, class Stage>
#else
template <class Stage>
#endif
__aicore__ inline void VisitBand(const PagedTilingData &t, const WorkCoord &work, Stage &stage)
{
    stage.PrepareBand(work);
#if !IRS_ADAPTIVE_RESIDENT_WORK
    if (work.band.endQuery - work.band.firstQuery == kDecodeRows &&
        HasCompleteDecodeMacros(t, work.band.firstPosition) && work.endMacro <= kDecodeColumns / kMacroColumns) {
        const uint32_t q = work.band.firstQuery;
        for (uint32_t macro = work.firstMacro; macro < work.endMacro; ++macro) {
            const uint32_t begin = macro * kMacroColumns;
            stage.BeginMacro(work, macro, kMacroColumns);
            stage.BeginRows(work.band, q, kDecodeRows);
            stage.Step(work.band, Tile{q, kDecodeRows, begin, kColumns});
            stage.Step(work.band, Tile{q, kDecodeRows, begin + kColumns, kColumns});
            stage.Step(work.band, Tile{q, kDecodeRows, begin + 2U * kColumns, kColumns});
            stage.Step(work.band, Tile{q, kDecodeRows, begin + 3U * kColumns, kColumns});
            stage.EndMacro();
        }
        return;
    }
#endif
#if IRS_QUERY_RESIDENT_GUARDED
    const uint32_t bandVisible = DirectFast ?
        ResidentVisible(t, work.band.firstPosition + work.band.endQuery - work.band.firstQuery - 1U) : 0U;
#endif
    for (uint32_t macro = work.firstMacro; macro < work.endMacro; ++macro) {
        const uint32_t macroBase = macro * kMacroColumns;
#if IRS_QUERY_RESIDENT_GUARDED
        const uint32_t extent = DirectFast ? PagedMin(kMacroColumns, bandVisible - macroBase) :
            Extent(t, work.band, macro);
#else
        const uint32_t extent = Extent(t, work.band, macro);
#endif
        stage.BeginMacro(work, macro, extent);
        for (uint32_t query = work.band.firstQuery; query < work.band.endQuery; query += kRowsPerCube) {
            const uint32_t rows = PagedMin(kRowsPerCube, work.band.endQuery - query);
            const uint32_t visible =
#if IRS_QUERY_RESIDENT_GUARDED
                DirectFast && work.band.endQuery - work.band.firstQuery <= kRowsPerCube ? bandVisible :
#endif
                ResidentVisible(t,
                work.band.firstPosition + query - work.band.firstQuery + rows - 1U);
            if (visible <= macroBase) {
                continue;
            }
            const uint32_t end = PagedMin(macroBase + extent, visible);
            stage.BeginRows(work.band, query, rows);
            for (uint32_t key = macroBase; key < end; key += kColumns) {
                stage.Step(work.band, Tile{query, rows, key, PagedMin(kColumns, end - key)});
            }
        }
        stage.EndMacro();
    }
}

__aicore__ inline bool UseDualFix(const Tile &tile)
{
    return
#if IRS_ADAPTIVE_RESIDENT_WORK
        kQkElementBytes == 1U &&
#endif
        tile.rows == kRowsPerCube && tile.columns == kColumns;
}

template <bool FinishBand, bool BandMode = false, class Scheduler, class Stage>
__aicore__ __attribute__((always_inline)) inline void ProcessResidentBands(
    const PagedTilingData &t, Scheduler &tasks, Stage &stage)
{
    typename Scheduler::Coord work;
    while (tasks.Next(work)) {
#if IRS_QUERY_RESIDENT_GUARDED
        VisitBand<BandMode>(t, work, stage);
#else
        VisitBand(t, work, stage);
#endif
        if constexpr (FinishBand) {
            stage.FinishBand();
        }
    }
    stage.Finish();
}
