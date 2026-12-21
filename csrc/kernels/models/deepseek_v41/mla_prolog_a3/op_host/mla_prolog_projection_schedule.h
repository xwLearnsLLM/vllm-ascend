// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under
// the terms and conditions of CANN Open Software License Agreement Version 2.0.
#ifndef MLA_PROLOG_PROJECTION_SCHEDULE_H
#define MLA_PROLOG_PROJECTION_SCHEDULE_H

#include <array>
#include <cstdint>
#include <mutex>

namespace optiling {
namespace mla_prolog_schedule {

constexpr uint32_t kProjectionScheduleCandidateCount = 6;
constexpr uint32_t kProjectionScheduleCacheCapacity = 64;
constexpr uint32_t kProjectionScheduleMaxT = 4096;

constexpr uint32_t kScheduleRejectDevice = 1U << 0;
constexpr uint32_t kScheduleRejectE1 = 1U << 1;
constexpr uint32_t kScheduleRejectWorkspace = 1U << 2;
constexpr uint32_t kScheduleRejectAccuracy = 1U << 3;
constexpr uint32_t kScheduleRejectInput = 1U << 4;

enum class ProjectionScheduleSelection : uint32_t {
    kOriginal = 0,
    kMeasured20Split2 = 1,
    kMeasured20NativeM128 = 2,
    kInvalidInputFallback = 3,
    // Scored but not selected for production in the current evidence gate.
    kCandidateOnly = 4,
};

struct ProjectionSchedule {
    uint32_t projectionSplits;
    uint32_t narrowM;
    uint32_t mTile;
    uint32_t mTiles;
    uint32_t workItems;
    uint32_t waves;
    uint32_t tail;
    uint32_t maxLaneItems;
    uint32_t maxLaneWork;
    uint64_t partialWriteBytes;
    uint64_t partialReadBytes;
    uint64_t extraPartialBytes;
    uint64_t mergeAddCount;
    uint64_t extraTileCount;
    double utilization;
    uint32_t worstSingleItemTail;
    ProjectionScheduleSelection selection;
};

struct ProjectionScheduleCandidate {
    ProjectionSchedule schedule;
    uint32_t original;
    uint32_t deviceLegal;
    uint32_t e1Preserving;
    uint32_t workspaceValid;
    uint32_t accuracyValidated;
    uint32_t eligible;
    uint32_t selected;
    uint32_t rejectionReasons;
};

struct ProjectionScheduleCacheStats {
    uint64_t hits;
    uint64_t misses;
};

struct OriginalProjectionShape {
    uint32_t mTile;
    uint32_t projectionSplits;
    uint32_t narrowM;
};

inline uint32_t CeilDiv(uint32_t value, uint32_t divisor) noexcept
{
    return value / divisor + (value % divisor != 0U ? 1U : 0U);
}

inline OriginalProjectionShape OriginalProjectionShapeFor(uint32_t t) noexcept
{
    // Preserve the PR16 parent policy exactly, including the currently dead
    // mid-split branch when both thresholds are 128. Do not replace this with
    // the standalone direct policy.
    if (t <= 128U) {
        return {128U, 3U, 0U};
    }
    if (t <= 192U) {
        return {64U, 1U, 1U};
    }
    if (t <= 128U) {
        return {128U, 2U, 0U};
    }
    return {128U, 1U, 0U};
}

inline uint32_t SplitLogicalWork(uint32_t split, uint32_t part) noexcept
{
    // Logical K5120 work units used by the existing PR16 projection geometry:
    // split1={20}, split2={10,10}, split3={7,7,6}. This is not a QMM K-tile
    // change and does not import the unrelated K256 experiment.
    if (split == 1U) {
        return 20U;
    }
    if (split == 2U) {
        return 10U;
    }
    constexpr uint32_t kSplit3Work[3] = {7U, 7U, 6U};
    return kSplit3Work[part];
}

inline bool IsMeasuredOverride(uint32_t t, uint32_t aicCount, uint32_t mTile, uint32_t projectionSplits,
                               uint32_t narrowM) noexcept
{
    if (aicCount != 20U || mTile != 128U || narrowM != 0U) {
        return false;
    }
    if (t <= 128U) {
        return projectionSplits == 2U;
    }
    if (t <= 192U) {
        return projectionSplits == 1U;
    }
    return false;
}

inline bool SameShape(const OriginalProjectionShape& original, uint32_t mTile, uint32_t projectionSplits,
                      uint32_t narrowM) noexcept
{
    return original.mTile == mTile && original.projectionSplits == projectionSplits && original.narrowM == narrowM;
}

inline ProjectionScheduleCandidate MakeCandidate(uint32_t t, uint32_t aicCount, const OriginalProjectionShape& original,
                                                 uint32_t mTile, uint32_t projectionSplits, uint32_t narrowM) noexcept
{
    ProjectionScheduleCandidate candidate{};
    candidate.schedule.mTile = mTile;
    candidate.schedule.projectionSplits = projectionSplits;
    candidate.schedule.narrowM = narrowM;
    candidate.schedule.mTiles = CeilDiv(t, mTile);
    candidate.schedule.workItems = candidate.schedule.mTiles * 7U * projectionSplits;
    candidate.schedule.waves = CeilDiv(candidate.schedule.workItems, aicCount);
    candidate.schedule.tail = candidate.schedule.workItems - aicCount * (candidate.schedule.waves - 1U);
    candidate.schedule.maxLaneItems = CeilDiv(candidate.schedule.workItems, aicCount);
    candidate.schedule.utilization = static_cast<double>(candidate.schedule.workItems) /
                                     (static_cast<double>(aicCount) * static_cast<double>(candidate.schedule.waves));
    candidate.schedule.worstSingleItemTail =
        (candidate.schedule.workItems > aicCount && candidate.schedule.workItems % aicCount == 1U) ? 1U : 0U;

    const uint32_t occupiedLanes = aicCount < candidate.schedule.workItems ? aicCount : candidate.schedule.workItems;
    for (uint32_t lane = 0; lane < occupiedLanes; ++lane) {
        uint32_t laneWork = 0;
        for (uint64_t item = lane; item < candidate.schedule.workItems; item += aicCount) {
            laneWork += SplitLogicalWork(projectionSplits, static_cast<uint32_t>(item % projectionSplits));
        }
        if (laneWork > candidate.schedule.maxLaneWork) {
            candidate.schedule.maxLaneWork = laneWork;
        }
    }

    constexpr uint64_t kProjectionElements = 1792U;
    constexpr uint64_t kBytesPerElement = 4U;
    const uint64_t partialBytes = static_cast<uint64_t>(t) * projectionSplits * kProjectionElements * kBytesPerElement;
    candidate.schedule.partialWriteBytes = partialBytes;
    candidate.schedule.partialReadBytes = partialBytes;
    candidate.schedule.extraPartialBytes =
        2U * static_cast<uint64_t>(projectionSplits - 1U) * t * kProjectionElements * kBytesPerElement;
    candidate.schedule.mergeAddCount = static_cast<uint64_t>(projectionSplits - 1U) * t * kProjectionElements;
    candidate.schedule.extraTileCount =
        static_cast<uint64_t>(candidate.schedule.mTiles - CeilDiv(t, 128U)) * 7U * projectionSplits;

    candidate.original = SameShape(original, mTile, projectionSplits, narrowM) ? 1U : 0U;
    candidate.deviceLegal = (mTile == 128U || (mTile == 64U && projectionSplits == 1U)) ? 1U : 0U;
    candidate.e1Preserving = (t <= 384U || (mTile == 128U && projectionSplits == 1U && narrowM == 0U)) ? 1U : 0U;
    candidate.workspaceValid = projectionSplits <= 3U ? 1U : 0U;
    const bool measured = IsMeasuredOverride(t, aicCount, mTile, projectionSplits, narrowM);
    candidate.accuracyValidated = (candidate.original != 0U || measured) ? 1U : 0U;
    candidate.eligible = candidate.deviceLegal && candidate.e1Preserving && candidate.workspaceValid;
    candidate.selected = 0U;
    candidate.rejectionReasons = (candidate.deviceLegal ? 0U : kScheduleRejectDevice) |
                                 (candidate.e1Preserving ? 0U : kScheduleRejectE1) |
                                 (candidate.workspaceValid ? 0U : kScheduleRejectWorkspace) |
                                 (candidate.accuracyValidated ? 0U : kScheduleRejectAccuracy);
    candidate.schedule.selection = candidate.original != 0U
                                       ? ProjectionScheduleSelection::kOriginal
                                       : (measured ? (t <= 128U ? ProjectionScheduleSelection::kMeasured20Split2
                                                                : ProjectionScheduleSelection::kMeasured20NativeM128)
                                                   : ProjectionScheduleSelection::kCandidateOnly);
    return candidate;
}

inline bool BetterProjectionSchedule(const ProjectionSchedule& a, const ProjectionSchedule& b) noexcept
{
    if (a.waves != b.waves) {
        return a.waves < b.waves;
    }
    if (a.maxLaneWork != b.maxLaneWork) {
        return a.maxLaneWork < b.maxLaneWork;
    }
    if (a.utilization != b.utilization) {
        return a.utilization > b.utilization;
    }
    if (a.extraPartialBytes != b.extraPartialBytes) {
        return a.extraPartialBytes < b.extraPartialBytes;
    }
    if (a.extraTileCount != b.extraTileCount) {
        return a.extraTileCount < b.extraTileCount;
    }
    if (a.projectionSplits != b.projectionSplits) {
        return a.projectionSplits < b.projectionSplits;
    }
    return a.mTile > b.mTile;
}

inline ProjectionSchedule InvalidProjectionSchedule() noexcept
{
    ProjectionSchedule schedule{};
    schedule.projectionSplits = 1U;
    schedule.mTile = 128U;
    schedule.selection = ProjectionScheduleSelection::kInvalidInputFallback;
    return schedule;
}

inline uint32_t EvaluateProjectionScheduleCandidates(uint32_t t, uint32_t aicCount,
                                                     ProjectionScheduleCandidate* candidates,
                                                     uint32_t capacity) noexcept
{
    if (candidates == nullptr || capacity < kProjectionScheduleCandidateCount || t == 0U ||
        t > kProjectionScheduleMaxT || aicCount == 0U) {
        return 0U;
    }
    const OriginalProjectionShape original = OriginalProjectionShapeFor(t);
    constexpr uint32_t kMTiles[kProjectionScheduleCandidateCount] = {128U, 128U, 128U, 64U, 64U, 64U};
    constexpr uint32_t kSplits[kProjectionScheduleCandidateCount] = {1U, 2U, 3U, 1U, 2U, 3U};
    for (uint32_t i = 0; i < kProjectionScheduleCandidateCount; ++i) {
        const uint32_t narrowM = kMTiles[i] == 64U ? 1U : 0U;
        candidates[i] = MakeCandidate(t, aicCount, original, kMTiles[i], kSplits[i], narrowM);
    }

    uint32_t best = kProjectionScheduleCandidateCount;
    for (uint32_t i = 0; i < kProjectionScheduleCandidateCount; ++i) {
        if (candidates[i].eligible == 0U || candidates[i].accuracyValidated == 0U) {
            continue;
        }
        if (best == kProjectionScheduleCandidateCount ||
            BetterProjectionSchedule(candidates[i].schedule, candidates[best].schedule)) {
            best = i;
        }
    }
    if (best == kProjectionScheduleCandidateCount) {
        return 0U;
    }
    candidates[best].selected = 1U;
    if (candidates[best].original == 0U) {
        candidates[best].schedule.selection = t <= 128U ? ProjectionScheduleSelection::kMeasured20Split2
                                                        : ProjectionScheduleSelection::kMeasured20NativeM128;
    }
    return kProjectionScheduleCandidateCount;
}

inline ProjectionSchedule PlanProjectionSchedule(uint32_t t, uint32_t aicCount) noexcept
{
    ProjectionScheduleCandidate candidates[kProjectionScheduleCandidateCount];
    if (EvaluateProjectionScheduleCandidates(t, aicCount, candidates, kProjectionScheduleCandidateCount) == 0U) {
        return InvalidProjectionSchedule();
    }
    for (const auto& candidate : candidates) {
        if (candidate.selected != 0U) {
            return candidate.schedule;
        }
    }
    return InvalidProjectionSchedule();
}

struct ProjectionScheduleCacheSlot {
    uint32_t t = 0;
    uint32_t aicCount = 0;
    uint32_t valid = 0;
    ProjectionSchedule schedule = InvalidProjectionSchedule();
};

struct ProjectionScheduleCache {
    std::array<ProjectionScheduleCacheSlot, kProjectionScheduleCacheCapacity> slots{};
    std::mutex mutex;
    ProjectionScheduleCacheStats stats{};
};

inline ProjectionScheduleCache& CacheInstance() noexcept
{
    static ProjectionScheduleCache cache;
    return cache;
}

inline uint32_t CacheIndex(uint32_t t, uint32_t aicCount) noexcept
{
    const uint32_t mixed = (t * 0x9E3779B1U) ^ (aicCount * 0x85EBCA6BU);
    return mixed & (kProjectionScheduleCacheCapacity - 1U);
}

inline ProjectionSchedule GetCachedProjectionSchedule(uint32_t t, uint32_t aicCount) noexcept
{
    if (t == 0U || t > kProjectionScheduleMaxT || aicCount == 0U) {
        return InvalidProjectionSchedule();
    }
    auto& cache = CacheInstance();
    std::lock_guard<std::mutex> lock(cache.mutex);
    const uint32_t index = CacheIndex(t, aicCount);
    auto& slot = cache.slots[index];
    if (slot.valid != 0U && slot.t == t && slot.aicCount == aicCount) {
        ++cache.stats.hits;
        return slot.schedule;
    }
    ++cache.stats.misses;
    ProjectionSchedule schedule = PlanProjectionSchedule(t, aicCount);
    slot.t = t;
    slot.aicCount = aicCount;
    slot.schedule = schedule;
    slot.valid = 1U;
    return schedule;
}

inline ProjectionScheduleCacheStats GetProjectionScheduleCacheStats() noexcept
{
    auto& cache = CacheInstance();
    std::lock_guard<std::mutex> lock(cache.mutex);
    return cache.stats;
}

#ifdef MLA_PROLOG_SCHEDULE_TESTING
inline void ResetProjectionScheduleCacheForTesting() noexcept
{
    auto& cache = CacheInstance();
    std::lock_guard<std::mutex> lock(cache.mutex);
    for (auto& slot : cache.slots) {
        slot = ProjectionScheduleCacheSlot{};
    }
    cache.stats = {};
}
#endif

}  // namespace mla_prolog_schedule
}  // namespace optiling

#endif  // MLA_PROLOG_PROJECTION_SCHEDULE_H
