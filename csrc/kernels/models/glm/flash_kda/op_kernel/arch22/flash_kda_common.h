// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Shared Host metadata and active Arch22 device contracts.
// Host sees only standard C++ declarations; no AscendC device dependency.
#pragma once
#include <cstddef>
#include <cstdint>

namespace FlashKdaC32Tail {
constexpr uint64_t Ceil32(uint64_t n)
{
    return n / 32 + (n % 32 != 0);
}
constexpr uint64_t Align512(uint64_t n)
{
    return (n + 511) / 512 * 512;
}
template <uint64_t Heads, uint64_t Sequences, uint64_t BaseBytes>
struct Layout {
    static constexpr uint64_t H = Heads, S = Sequences;
    static_assert((Heads == 4 || Heads == 8) && Sequences == 1, "tail layout");
    static constexpr uint64_t Meta = Align512(BaseBytes), MetaBytes = 1024;
    static constexpr uint64_t Q = 0, K = 8192 * Heads, V = 2 * 8192 * Heads;
    static constexpr uint64_t G = 3 * 8192 * Heads, Beta = G + 16384 * Heads;
    static constexpr uint64_t Output = Beta + 128 * Heads, SequenceBytes = Output + 8192 * Heads;
    static constexpr uint64_t Sequence(uint64_t s)
    {
        return Meta + MetaBytes + s * SequenceBytes;
    }
    static constexpr uint64_t Bytes = Sequence(Sequences);
    static_assert(Meta % 512 == 0 && SequenceBytes == 49280 * Heads && SequenceBytes % 512 == 0, "tail alignment");
};
}  // namespace FlashKdaC32Tail

namespace FlashKdaC32Core {
enum class Family : uint64_t { H4Dense = 1, H8Dense = 2 };
constexpr uint64_t Version = 1;
constexpr uint64_t RequiredUb = 180 * 1024 + 8 * 1024 + 128;
struct Capabilities {
    uint64_t arch, aic, aiv, ub, l1, l0a, l0b, l0c;
};
struct Plan {
    uint64_t version, family, activeAic, scoreAic, consumerAic, prepareAiv, consumerAiv, valueBands, slots,
        logicalTasks, layoutId;
};
struct StateIO {
    uint64_t version, valueFirst, seedOffset, finalOffset;
};
constexpr uint64_t StateIOVersion = 3;
struct Packet {
    uint64_t heads, chunks, dual, hasInitial, exportState, sequences;
    int64_t cu[4];
    Plan plan;
    FlashKdaC32Core::StateIO state;
    uint64_t lowerBits, roundsOffset, metadataVersion, tokenBegin, countsOffset;
    uint64_t ckptEnabled, ckptOffset;
};
static_assert(sizeof(Plan) == 88 && sizeof(Packet) == 256 && offsetof(Packet, cu) == 48 &&
                  offsetof(Packet, plan) == 80 && offsetof(Packet, state) == 168 &&
                  offsetof(Packet, lowerBits) == 200 && offsetof(Packet, countsOffset) == 232 &&
                  offsetof(Packet, ckptEnabled) == 240 && offsetof(Packet, ckptOffset) == 248,
              "packet layout");

constexpr Plan Geometry(Family family, uint64_t active)
{
    return {Version,
            uint64_t(family),
            active,
            active - 2ULL * (family == Family::H4Dense ? 4ULL : 8ULL),
            2ULL * (family == Family::H4Dense ? 4ULL : 8ULL),
            2 * active,
            0,
            2U,
            16U,
            family == Family::H4Dense ? 4ULL : 8ULL,
            uint64_t(family)};
}
constexpr bool SupportedFamily(Family family)
{
    return family == Family::H4Dense || family == Family::H8Dense;
}
constexpr bool Fits(const Capabilities& c, uint64_t active)
{
    return c.arch == 2201 && (active == 20 || active == 24) && active <= c.aic && 2 * active <= c.aiv &&
           c.ub >= RequiredUb && c.l1 >= 200 * 1024 && c.l0a >= 64 * 1024 && c.l0b >= 56 * 1024 && c.l0c >= 128 * 1024;
}
inline bool Select(const Capabilities& c, Family family, uint64_t requested, Plan& plan)
{
    uint64_t active = requested;
    if (active == 0) active = Fits(c, 24) ? 24 : 20;
    if (!SupportedFamily(family) || !Fits(c, active)) return false;
    plan = Geometry(family, active);
    return true;
}
}  // namespace FlashKdaC32Core

namespace FlashKdaC32Cp {
constexpr uint32_t MinTokens = 16384;
constexpr float MaxLower = -3.0F;
constexpr uint32_t NumP2Ckpts = 18;
constexpr uint32_t MaxCheckpoints = NumP2Ckpts + 1;
constexpr uint64_t BaseBytes = 26954752ULL;
constexpr uint64_t StateBytes = 4ULL * 2ULL * 16ULL * 1024ULL;
constexpr uint64_t HMidOffset = BaseBytes;
constexpr uint64_t HCurOffset = HMidOffset + StateBytes;
constexpr uint64_t HCkptOffset = HCurOffset + 2ULL * StateBytes;
constexpr uint64_t SyncFlagsOffset = HCkptOffset + uint64_t(MaxCheckpoints) * StateBytes;
constexpr uint64_t WorkspaceBytes = SyncFlagsOffset + 8192ULL;
static_assert(BaseBytes % 512ULL == 0 && WorkspaceBytes % 512ULL == 0, "cp alignment");
inline bool ShouldUseCp(uint64_t tokens, float lower)
{
    return tokens >= MinTokens && (tokens % 32ULL) == 0 && lower <= MaxLower;
}
struct VarlenSplit {
    bool useCp;
    uint32_t sMax, lLeft, warm, lRight, s1Start, c0, c1, origC1;
};
inline VarlenSplit PlanVarlenCp(const int64_t* cu, size_t cuSize, float lower)
{
    VarlenSplit out{};
    if (cu == nullptr || cuSize < 3 || lower > -4.0F) return out;
    const size_t sequences = cuSize - 1;
    if (sequences > 128) return out;
    uint32_t seqChunks[128], counts[2] = {0U, 0U};
    uint8_t used[128];
    uint32_t sMax = 0U, lMax = 0U;
    for (size_t s = 0; s < sequences; ++s) {
        const uint64_t n = uint64_t(cu[s + 1] - cu[s]);
        const uint32_t c = uint32_t(n / 32ULL + (n % 32ULL != 0ULL));
        seqChunks[s] = c;
        used[s] = 0;
        if (c > lMax) {
            lMax = c;
            sMax = uint32_t(s);
        }
    }
    for (size_t step = 0; step < sequences; ++step) {
        uint32_t best = 0U, bestLen = 0U;
        for (size_t s = 0; s < sequences; ++s) {
            if (!used[s] && seqChunks[s] > bestLen) {
                bestLen = seqChunks[s];
                best = uint32_t(s);
            }
        }
        used[best] = 1;
        const uint32_t stripe = counts[0] <= counts[1] ? 0U : 1U;
        counts[stripe] += bestLen;
    }
    if (counts[0] <= counts[1] || lMax < 1024U) return out;
    const uint32_t imb = counts[0] - counts[1];
    if (imb < 1024U) return out;
    const uint32_t totalChunks = counts[0] + counts[1];
    const uint32_t capHalf = imb / 2U;
    const uint32_t target = (totalChunks / 8U) < capHalf ? (totalChunks / 8U) : capHalf;
    const uint32_t rawWarm = target & ~15U;
    const uint32_t warm = rawWarm < 64U ? 64U : (rawWarm > 384U ? 384U : rawWarm);
    if (imb <= warm) return out;
    const uint32_t lRight = (imb - warm) / 2U;
    if (lRight < 64U || lMax <= lRight + warm + 64U) return out;
    if (29ULL * uint64_t(imb) < 47ULL * uint64_t(warm) + 5000ULL) return out;
    const uint32_t lLeft = lMax - lRight;
    out.useCp = true;
    out.sMax = sMax;
    out.lLeft = lLeft;
    out.warm = warm;
    out.lRight = lRight;
    out.s1Start = lLeft - warm;
    out.c0 = counts[0] - lRight;
    out.c1 = counts[1] + warm + lRight;
    out.origC1 = counts[1];
    return out;
}
}  // namespace FlashKdaC32Cp

namespace FlashKdaC32Plan {
enum class Variant : uint32_t {
    None = 0,
    H4Dense = 1,
    H8Dense = 2,
    H4DenseTail = 3,
    H8DenseTail = 4,
    H4Persistent = 5,
    H8Persistent = 6,
    H4DenseCp = 7,
    H4PersistentCp = 8
};

struct Config {
    uint64_t heads, chunks, dual, hasInitial, exportState, sequences;
    int64_t cu[4];
};
static_assert(offsetof(Config, cu) == 48 && sizeof(Config) == 80, "config layout");

constexpr uint64_t MinTokens = 1, MaxTokens = 131072;

inline Variant Select(uint64_t tokens, uint64_t heads, const int64_t* cu, size_t size)
{
    if (tokens < MinTokens || tokens > MaxTokens || (heads != 4 && heads != 8)) return Variant::None;
    if (size != 0) {
        if (cu == nullptr || size < 2 || size > tokens + 1 || cu[0] != 0 || cu[size - 1] != int64_t(tokens))
            return Variant::None;
        for (size_t i = 1; i < size; ++i)
            if (cu[i] <= cu[i - 1]) return Variant::None;
    } else if (cu != nullptr)
        return Variant::None;
    bool dense = size == 0 && cu == nullptr;
    if (size == 2 && cu != nullptr && cu[0] == 0 && cu[1] == static_cast<int64_t>(tokens)) dense = true;
    if (!dense) return heads == 4 ? Variant::H4Persistent : Variant::H8Persistent;
    const bool tail = tokens % 32 != 0;
    if (heads == 4) return tail ? Variant::H4DenseTail : Variant::H4Dense;
    return tail ? Variant::H8DenseTail : Variant::H8Dense;
}

inline uint64_t WorkspaceBytes(Variant variant)
{
    switch (variant) {
        case Variant::H4Dense:
            return 13494784;
        case Variant::H8Dense:
            return 26954752;
        case Variant::H4DenseTail:
            return FlashKdaC32Tail::Layout<4, 1, 13494784>::Bytes;
        case Variant::H8DenseTail:
            return FlashKdaC32Tail::Layout<8, 1, 26954752>::Bytes;
        case Variant::H4Persistent:
        case Variant::H8Persistent:
            return 26954752 + 512;
        case Variant::H4DenseCp:
            return FlashKdaC32Cp::WorkspaceBytes;
        case Variant::H4PersistentCp:
            return FlashKdaC32Cp::WorkspaceBytes + 512;
        default:
            return 0;
    }
}

inline bool MakeConfig(Variant variant, uint64_t tokens, uint64_t heads, const int64_t* cu, size_t size, Config& config)
{
    const Variant base = Select(tokens, heads, cu, size);
    const bool cpMatch =
        (variant == Variant::H4DenseCp && base == Variant::H4Dense && tokens >= FlashKdaC32Cp::MinTokens) ||
        (variant == Variant::H4PersistentCp && base == Variant::H4Persistent);
    if (variant == Variant::None || (base != variant && !cpMatch)) return false;
    config = {
        heads, FlashKdaC32Tail::Ceil32(tokens), 0, 0, 0, size ? size - 1 : 1, {0, static_cast<int64_t>(tokens), 0, 0}};
    if (size) {
        config.chunks = 0;
        for (size_t i = 0; i + 1 < size; ++i) config.chunks += FlashKdaC32Tail::Ceil32(uint64_t(cu[i + 1] - cu[i]));
    }
    return true;
}
}  // namespace FlashKdaC32Plan

#if defined(FLASH_KDA_C32_DEVICE)

// ==========================================================================
// Device Buffer Layout & Schedules (Arch22 / DAV_2201)
// ==========================================================================
namespace KdaForward::Arch22::Chunk32 {
constexpr uint32_t KiB = 1024;
constexpr uint32_t Chunk = 32;
constexpr uint32_t KeyDim = 128;
constexpr uint32_t ValueDim = 128;

constexpr uint32_t P = 0;
constexpr uint32_t QscoreP = P;
constexpr uint32_t KscorePlusP = P + 8 * KiB;
constexpr uint32_t KscoreMinusP = P + 16 * KiB;
constexpr uint32_t QplusP = P + 24 * KiB;
constexpr uint32_t KplusP = P + 32 * KiB;
constexpr uint32_t KresP = P + 40 * KiB;
constexpr uint32_t PFieldBytes = 8 * KiB;
constexpr uint32_t PHalfBytes = PFieldBytes / 2;
constexpr uint32_t MA = 48 * KiB;
constexpr uint32_t Ccorr = 52 * KiB;
constexpr uint32_t Score = 60 * KiB;
constexpr uint32_t D = 68 * KiB;
constexpr uint32_t Delta = 84 * KiB;
constexpr uint32_t State = 148 * KiB;
constexpr uint32_t RecordBytes = 180 * KiB;

constexpr uint32_t StateUb = 0;
constexpr uint32_t VUb = 32 * KiB;
constexpr uint32_t MetadataUb = 40 * KiB;
constexpr uint32_t WorkUb = 44 * KiB;
constexpr uint32_t WorkSlotBytes = 68 * KiB;
constexpr uint32_t WorkSlots = 2;
constexpr uint32_t UbBytes = WorkUb + WorkSlots * WorkSlotBytes;

constexpr uint32_t Short0L0C = 32 * KiB;
constexpr uint32_t L1Bytes = 200 * KiB;
constexpr uint32_t L0CBytes = 128 * KiB;
constexpr uint32_t PcMetadataBytes = KiB;

static_assert(P + 48 * KiB == MA && MA + 4 * KiB == Ccorr);
static_assert(KresP + PFieldBytes == MA && PHalfBytes == 4 * KiB);
static_assert(Ccorr + 8 * KiB == Score && Score + 8 * KiB == D);
static_assert(D + 16 * KiB == Delta && Delta + 64 * KiB == State);
static_assert(State + 32 * KiB == RecordBytes);
static_assert(UbBytes == 180 * KiB && UbBytes <= 192 * KiB);
static_assert((RecordBytes & 255U) == 0);

__aicore__ inline void PcWaitEpoch(__gm__ int32_t* epoch, uint32_t expected)
{
    while (AscendC::ReadGmByPassDCache<int32_t>(epoch) < int32_t(expected)) {
        const uint64_t retry = AscendC::GetSystemCycle() + 4;
        while (AscendC::GetSystemCycle() < retry) {
        }
    }
}
template <uint64_t InitDelay = 16, uint64_t MaxDelay = 64>
__aicore__ inline void PcWaitEpochBackoff(__gm__ int32_t* epoch, uint32_t expected)
{
    uint64_t delay = InitDelay;
    while (AscendC::ReadGmByPassDCache<int32_t>(epoch) < int32_t(expected)) {
        const uint64_t retry = AscendC::GetSystemCycle() + delay;
        while (AscendC::GetSystemCycle() < retry) {
        }
        if (delay < MaxDelay) delay = delay * 2;
    }
}
}  // namespace KdaForward::Arch22::Chunk32

namespace KdaForward::Arch22::Chunk32::NativeSlots16Layout {
constexpr uint32_t Slots = 16, FlagsPerHeadBand = 14400;
__aicore__ inline uint64_t Free(uint32_t aiv, uint32_t slot, uint32_t index)
{
    return 2ULL * Slots * aiv * 32 + (uint64_t(slot) * aiv + index) * 128;
}
__aicore__ inline uint64_t Factor(uint32_t aiv, uint32_t slot, uint32_t index)
{
    return 2ULL * Slots * aiv * 32 + uint64_t(Slots) * aiv * 128 + uint64_t(aiv) * 32 +
           (uint64_t(slot) * aiv + index) * 128;
}
__aicore__ inline uint64_t Solve(uint32_t aiv, uint32_t slot, uint32_t index)
{
    return 2ULL * Slots * aiv * 32 + 2ULL * Slots * aiv * 128 + uint64_t(aiv) * 32 +
           (uint64_t(slot) * aiv + index) * 128;
}
}  // namespace KdaForward::Arch22::Chunk32::NativeSlots16Layout

namespace KdaForward::Arch22::Chunk32::NativeH4CubeSchedule {
constexpr uint32_t Heads = 4, Supply = 40;
struct Job {
    uint32_t head, chunk, task, local;
};
__aicore__ inline Job Decode(uint32_t f)
{
    return Job{f % Heads, f / Heads, f % Heads, f / Heads};
}
__aicore__ inline uint32_t Head(uint32_t consumer, uint32_t bands)
{
    return consumer / bands;
}
__aicore__ inline uint32_t Band(uint32_t consumer, uint32_t bands)
{
    return consumer % bands;
}
}  // namespace KdaForward::Arch22::Chunk32::NativeH4CubeSchedule

namespace KdaForward::Arch22::Chunk32::NativeH8CubeSchedule {
constexpr uint32_t Heads = 8, Bands = 2, Slots = 16, Supply = 40, Consumers = 16, Producers = 4;
constexpr uint32_t RecordBytes = 180 * 1024, MetadataBytes = 1024, FlagsPerHeadBand = 14400;
constexpr uint64_t HeadBytes = Slots * (RecordBytes + MetadataBytes);
constexpr uint64_t ScratchBytes = Heads * Bands * RecordBytes;
constexpr uint64_t FlagsBytes = Heads * Bands * FlagsPerHeadBand;
constexpr uint64_t GammaFlagsBytes = Heads * Slots * 128;
constexpr uint64_t WorkspaceBytes = Heads * HeadBytes + ScratchBytes + FlagsBytes + GammaFlagsBytes + 34 * 1024;
struct Job {
    uint32_t head, chunk, task, local;
};
__aicore__ inline Job Decode(uint32_t f)
{
    return Job{f % Heads, f / Heads, f % Heads, f / Heads};
}
__aicore__ inline uint32_t Head(uint32_t consumer, uint32_t bands)
{
    return consumer / bands;
}
__aicore__ inline uint32_t Band(uint32_t consumer, uint32_t bands)
{
    return consumer % bands;
}
static_assert(Supply % Heads == 0 && Supply / Heads < Slots);
static_assert(Consumers == Heads * Bands && Consumers + Producers == 20);
static_assert(WorkspaceBytes == 26954752);
}  // namespace KdaForward::Arch22::Chunk32::NativeH8CubeSchedule

namespace KdaForward::Arch22::Chunk32::Repair {
__aicore__ inline uint32_t Group()
{
#if defined(__DAV_C220_VEC__)
    return AscendC::GetBlockIdx() / 2;
#else
    return AscendC::GetBlockIdx();
#endif
}
}  // namespace KdaForward::Arch22::Chunk32::Repair

namespace KdaForward::Arch22::Chunk32::NativeTail {
template <class L>
struct Memory {
    __aicore__ static inline uint32_t Begin(GM_ADDR config, uint32_t seq)
    {
        return uint32_t(reinterpret_cast<const __gm__ uint64_t*>(config)[6 + seq]);
    }
    __aicore__ static inline uint32_t End(GM_ADDR config, uint32_t seq)
    {
        return uint32_t(reinterpret_cast<const __gm__ uint64_t*>(config)[7 + seq]);
    }
    __aicore__ static inline uint32_t Chunks(GM_ADDR config, uint32_t seq)
    {
        const uint32_t n = End(config, seq) - Begin(config, seq);
        return n / 32 + (n % 32 != 0);
    }
    __aicore__ static inline uint32_t Rows(GM_ADDR config, uint32_t seq)
    {
        return (End(config, seq) - Begin(config, seq)) % 32;
    }
    __aicore__ static inline bool Partial(GM_ADDR config, uint32_t seq, uint32_t local)
    {
        return Rows(config, seq) != 0 && local + 1 == Chunks(config, seq);
    }
    __aicore__ static inline uint32_t Token(GM_ADDR config, uint32_t seq, uint32_t local)
    {
        return Partial(config, seq, local) ? 0 : Begin(config, seq) + 32 * local;
    }
    __aicore__ static inline uint32_t OutputToken(GM_ADDR config, uint32_t seq, uint32_t local)
    {
        return Partial(config, seq, local) ? 0 : Begin(config, seq) + 32 * local;
    }
    template <class T>
    __aicore__ static inline void Input(AscendC::GlobalTensor<T>& tensor, GM_ADDR workspace, GM_ADDR config,
                                        uint32_t seq, uint32_t local, uint64_t field)
    {
        if (Partial(config, seq, local))
            tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace + L::Sequence(seq) + field));
    }
    template <class T>
    __aicore__ static inline void Output(AscendC::GlobalTensor<T>& tensor, GM_ADDR workspace, GM_ADDR config,
                                         uint32_t seq, uint32_t local)
    {
        if (Partial(config, seq, local))
            tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace + L::Sequence(seq) + L::Output));
    }
#if defined(__DAV_C220_VEC__)
    template <class T>
    __aicore__ static inline void PackField(AscendC::LocalTensor<T> tile, GM_ADDR input, GM_ADDR output, uint32_t start,
                                            uint32_t head, uint32_t rows)
    {
        AscendC::Duplicate(tile, static_cast<T>(0), 32 * 128);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::GlobalTensor<T> source, target;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input));
        target.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
        constexpr uint16_t blocks = 128 * sizeof(T) / 32;
        AscendC::DataCopyParams in{uint16_t(rows), blocks, uint16_t((L::H - 1) * blocks), 0};
        AscendC::DataCopy(tile, source[(uint64_t(start) * L::H + head) * 128], in);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        AscendC::DataCopyParams out{32, blocks, 0, uint16_t((L::H - 1) * blocks)};
        AscendC::DataCopy(target[head * 128], tile, out);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    }
    __aicore__ static inline void Pack(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR workspace,
                                       GM_ADDR config, uint32_t worker)
    {
        if (worker >= L::H * L::S) return;
        const uint32_t seq = worker / L::H, head = worker % L::H, rows = Rows(config, seq);
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
        pipe.InitBuffer(ub, 16 * 1024);
        if (rows) {
            const uint32_t start = End(config, seq) - rows;
            const auto base = workspace + L::Sequence(seq);
            auto bf = ub.Get<bfloat16_t>();
            auto fp = ub.Get<float>();
            PackField(bf, q, base + L::Q, start, head, rows);
            PackField(bf, k, base + L::K, start, head, rows);
            PackField(bf, v, base + L::V, start, head, rows);
            PackField(fp, g, base + L::G, start, head, rows);
            if (head == 0) {
                AscendC::Duplicate(fp, 0.0F, 32 * L::H);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
                AscendC::GlobalTensor<float> source, target;
                source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));
                target.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base + L::Beta));
                AscendC::DataCopyExtParams cp{1, uint32_t(rows * L::H * sizeof(float)), 0, 0, 0};
                AscendC::DataCopyPadExtParams<float> pad{true, 0, uint8_t((8 - (rows * L::H) % 8) % 8), 0.0F};
                AscendC::DataCopyPad(fp, source[uint64_t(start) * L::H], cp, pad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
                AscendC::DataCopy(target, fp, 32 * L::H);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    __aicore__ static inline void Finish(GM_ADDR workspace, GM_ADDR output, GM_ADDR config, uint32_t worker)
    {
        if (worker >= L::H * L::S) return;
        const uint32_t seq = worker / L::H, head = worker % L::H, rows = Rows(config, seq);
        if (!rows) return;
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
        pipe.InitBuffer(ub, 8 * 1024);
        auto tile = ub.Get<bfloat16_t>();
        AscendC::GlobalTensor<bfloat16_t> source, target;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + L::Sequence(seq) + L::Output));
        target.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
        AscendC::DataCopyParams in{uint16_t(rows), 8, uint16_t((L::H - 1) * 8), 0};
        AscendC::DataCopy(tile, source[head * 128], in);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        AscendC::DataCopyParams out{uint16_t(rows), 8, 0, uint16_t((L::H - 1) * 8)};
        AscendC::DataCopy(target[(uint64_t(End(config, seq) - rows) * L::H + head) * 128], tile, out);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
#endif
};
}  // namespace KdaForward::Arch22::Chunk32::NativeTail

namespace KdaForward::Arch22::Chunk32::PersistentCommon {
constexpr uint32_t Owners = 8, Slots = 16, Bands = 2, Columns = 64;
constexpr uint32_t MetadataBytes = 1024, HeadBytes = Slots * (RecordBytes + MetadataBytes);
constexpr uint32_t RawQ = Delta, RawK = RawQ + 8 * KiB, RawV = RawK + 8 * KiB;
constexpr uint32_t RawG = RawV + 8 * KiB, RawBeta = RawG + 16 * KiB, RawEnd = RawBeta + 128;
static_assert(RawEnd <= State && Slots == NativeSlots16Layout::Slots && Owners == NativeH8CubeSchedule::Heads);
struct Counts {
    uint32_t first, second;
};
struct Job {
    uint32_t head, stripe, owner, local, sequence, realLocal, token, rows;
};
struct Cursor {
    uint32_t sequence, prefix;
};

__aicore__ inline Counts ReadCounts(GM_ADDR workspace, GM_ADDR config)
{
    const auto* packet = reinterpret_cast<const __gm__ FlashKdaC32Core::Packet*>(config);
    GM_ADDR p = workspace + packet->countsOffset;
    return {uint32_t(AscendC::ReadGmByPassDCache<int32_t>(reinterpret_cast<__gm__ int32_t*>(p))),
            uint32_t(AscendC::ReadGmByPassDCache<int32_t>(reinterpret_cast<__gm__ int32_t*>(p + 128)))};
}
__aicore__ inline Job Decode(uint32_t f, Counts counts, uint32_t realHeads)
{
    const uint32_t ordinal = f / realHeads, head = f % realHeads;
    const uint32_t m = counts.first < counts.second ? counts.first : counts.second;
    const uint32_t stripe = ordinal < 2 * m ? ordinal % 2 : uint32_t(counts.second > counts.first);
    const uint32_t local = ordinal < 2 * m ? ordinal / 2 : ordinal - m;
    return {head, stripe, stripe * realHeads + head, local, 0, 0, 0, 0};
}
__aicore__ inline __gm__ uint32_t* StripeBitsPtr(GM_ADDR workspace, GM_ADDR config)
{
    const auto* packet = reinterpret_cast<const __gm__ FlashKdaC32Core::Packet*>(config);
    return reinterpret_cast<__gm__ uint32_t*>(workspace + packet->countsOffset + 512);
}
__aicore__ inline void LoadStripeMask(GM_ADDR workspace, GM_ADDR config, uint32_t sequences, uint32_t (&mask)[4],
                                      uint32_t stripes)
{
    mask[0] = mask[1] = mask[2] = mask[3] = 0U;
    if (stripes == 2U) {
        __gm__ uint32_t* bits = StripeBitsPtr(workspace, config);
        const uint32_t words = (sequences + 31U) / 32U;
        const uint32_t lim = words < 4U ? words : 4U;
        for (uint32_t w = 0; w < lim; ++w) mask[w] = AscendC::ReadGmByPassDCache<uint32_t>(bits + w);
    }
}
__aicore__ inline Job Locate(Job job, GM_ADDR cu, uint32_t sequences, Cursor& cursor, uint32_t stripes)
{
    const auto* boundaries = reinterpret_cast<const __gm__ int64_t*>(cu);
    for (; cursor.sequence < sequences; cursor.sequence += stripes) {
        const uint32_t begin = uint32_t(boundaries[cursor.sequence]), end = uint32_t(boundaries[cursor.sequence + 1]);
        const uint32_t chunks = (end - begin) / 32 + ((end - begin) % 32 != 0);
        if (job.local < cursor.prefix + chunks) {
            job.sequence = cursor.sequence;
            job.realLocal = job.local - cursor.prefix;
            job.token = begin + 32 * job.realLocal;
            const uint32_t remaining = end - job.token;
            job.rows = remaining < 32 ? remaining : 32;
            return job;
        }
        cursor.prefix += chunks;
    }
    job.sequence = sequences;
    return job;
}
__aicore__ inline Job LocateStriped(Job job, GM_ADDR cu, uint32_t sequences, Cursor& cursor,
                                    __gm__ uint32_t* stripeBits, const uint32_t (&stripeMask)[4])
{
    const auto* boundaries = reinterpret_cast<const __gm__ int64_t*>(cu);
    for (; cursor.sequence < sequences; ++cursor.sequence) {
        const uint32_t s = cursor.sequence;
        const uint32_t w = s < 128U ? stripeMask[s >> 5] : AscendC::ReadGmByPassDCache<uint32_t>(stripeBits + (s >> 5));
        if (((w >> (s & 31U)) & 1U) != job.stripe) continue;
        const uint32_t begin = uint32_t(boundaries[cursor.sequence]), end = uint32_t(boundaries[cursor.sequence + 1]);
        const uint32_t chunks = (end - begin) / 32 + ((end - begin) % 32 != 0);
        if (job.local < cursor.prefix + chunks) {
            job.sequence = cursor.sequence;
            job.realLocal = job.local - cursor.prefix;
            job.token = begin + 32 * job.realLocal;
            const uint32_t remaining = end - job.token;
            job.rows = remaining < 32 ? remaining : 32;
            return job;
        }
        cursor.prefix += chunks;
    }
    job.sequence = sequences;
    return job;
}
__aicore__ inline GM_ADDR Record(GM_ADDR workspace, const Job& job)
{
    return workspace + uint64_t(job.owner) * HeadBytes + uint64_t(job.local % Slots) * RecordBytes;
}
#if defined(__DAV_C220_VEC__)
__aicore__ inline void CountSequences(GM_ADDR workspace, GM_ADDR config, GM_ADDR cu, uint32_t stripes)
{
    if (AscendC::GetBlockIdx() != 0) return;
    const auto* packet = reinterpret_cast<const __gm__ FlashKdaC32Core::Packet*>(config);
    const auto* boundaries = reinterpret_cast<const __gm__ int64_t*>(cu);
    const uint32_t sequences = uint32_t(packet->sequences);
    uint32_t counts[2] = {0, 0};
    if (cu != nullptr && sequences > 0) {
        if (stripes == 1U) {
            for (uint32_t seq = 0; seq < sequences; ++seq) {
                const uint32_t n = uint32_t(boundaries[seq + 1] - boundaries[seq]);
                counts[0] += n / 32 + (n % 32 != 0);
            }
        } else {
            __gm__ uint32_t* bits = StripeBitsPtr(workspace, config);
            if (sequences <= 128U) {
                uint32_t seqChunks[128];
                uint8_t used[128];
                uint32_t words[4] = {0U, 0U, 0U, 0U};
                for (uint32_t s = 0; s < sequences; ++s) {
                    const uint32_t n = uint32_t(boundaries[s + 1] - boundaries[s]);
                    seqChunks[s] = n / 32 + (n % 32 != 0);
                    used[s] = 0;
                }
                for (uint32_t step = 0; step < sequences; ++step) {
                    uint32_t best = 0, bestLen = 0;
                    for (uint32_t s = 0; s < sequences; ++s) {
                        if (!used[s] && seqChunks[s] > bestLen) {
                            bestLen = seqChunks[s];
                            best = s;
                        }
                    }
                    used[best] = 1;
                    const uint32_t stripe = counts[0] <= counts[1] ? 0U : 1U;
                    counts[stripe] += bestLen;
                    if (stripe == 1U) words[best >> 5] |= (1U << (best & 31U));
                }
                const uint32_t nwords = (sequences + 31U) / 32U;
                for (uint32_t w = 0; w < nwords; ++w) AscendC::WriteGmByPassDCache<uint32_t>(bits + w, words[w]);
            } else {
                uint32_t curWord = 0U;
                for (uint32_t s = 0; s < sequences; ++s) {
                    const uint32_t n = uint32_t(boundaries[s + 1] - boundaries[s]);
                    const uint32_t c = n / 32 + (n % 32 != 0);
                    const uint32_t stripe = counts[0] <= counts[1] ? 0U : 1U;
                    counts[stripe] += c;
                    if (stripe == 1U) curWord |= (1U << (s & 31U));
                    if ((s & 31U) == 31U || s + 1 == sequences) {
                        AscendC::WriteGmByPassDCache<uint32_t>(bits + (s >> 5), curWord);
                        curWord = 0U;
                    }
                }
            }
        }
    }
    GM_ADDR p = workspace + packet->countsOffset;
    AscendC::WriteGmByPassDCache<int32_t>(reinterpret_cast<__gm__ int32_t*>(p), int32_t(counts[0]));
    AscendC::WriteGmByPassDCache<int32_t>(reinterpret_cast<__gm__ int32_t*>(p + 128), int32_t(counts[1]));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
#endif
}  // namespace KdaForward::Arch22::Chunk32::PersistentCommon

#endif  // FLASH_KDA_C32_DEVICE
