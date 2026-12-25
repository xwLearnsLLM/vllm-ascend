#pragma once
#include "../../common/pool_key_indexer_plan.h"

namespace pki_storage {
namespace plan = pki_plan;
// A5: DMA block and vector register widths in bytes. Histogram deinterleaves
// one low and one high byte per key across two registers.
constexpr uint32_t Block = 32, Register = 256, KeyLanes = Register / sizeof(uint16_t);
constexpr uint32_t ScanKeys = Register / sizeof(uint8_t), Tile = 128, Dimension = 128, Buffers = 2;
constexpr uint32_t UbBudget = 224 * 1024;  // conservative per-AIV allocation ceiling
constexpr uint32_t RankWord = Block / sizeof(uint32_t), LowWord = 2 * RankWord;
// The high pass broadcasts a full rank vector. Low overwrites one word of
// that vector only after loading rank. Histogram bins themselves live in registers.
constexpr uint32_t StateWords = RankWord + Register / sizeof(uint32_t);
constexpr uint32_t StatePitch = 2 * Register / sizeof(uint32_t);
static_assert(StatePitch >= StateWords && LowWord < StateWords, "quantile state footprint");
constexpr uint32_t Round(uint32_t n, uint32_t unit)
{
    return (n + unit - 1) / unit * unit;
}
constexpr uint32_t Larger(uint32_t a, uint32_t b)
{
    return a > b ? a : b;
}
template <typename T, uint32_t Start, uint32_t Count, uint32_t Alignment = Block>
struct Region {
    static constexpr uint32_t offset = Round(Start, Alignment), count = Count, end = offset + Count * sizeof(T);
    static_assert(Alignment % Block == 0 && offset >= Start && offset % Block == 0 && Count > 0 &&
                      uint64_t(offset) + uint64_t(Count) * sizeof(T) <= UbBudget,
                  "invalid UB region");
};

template <uint32_t Rows, bool Single = false>
struct CubeLayout {
    static_assert(Rows == 1 || Rows == 2 || Rows == 3 || Rows == 4, "unsupported Cube row grouping");
    static constexpr uint32_t m = 2 * plan::FastHeads * Rows, query = m * Dimension, key = Tile * Dimension;
    static constexpr uint32_t accum = m * Tile, dots = accum / (Single ? 1 : 2);
    static_assert(query + Buffers * key <= 512 * 1024 && query <= 64 * 1024 && Buffers * key <= 64 * 1024,
                  "FP8 L1/L0A/L0B budget");
    static_assert(Buffers * accum * sizeof(float) <= 128 * 1024, "L0C budget");
};

template <uint32_t TokenLimit, uint32_t MinPool, uint32_t WindowPools, uint32_t HeadLimit>
struct GeneralLayout {
    static_assert(TokenLimit >= 512 && TokenLimit <= 2048 && TokenLimit % 512 == 0 && MinPool >= 1 && MinPool <= 128,
                  "Emit reciprocal and token budget");
    static_assert(HeadLimit == 4 || HeadLimit == 8 || HeadLimit == 16 || HeadLimit == 32 || HeadLimit == 64,
                  "Score128 head specialization");
    static_assert(WindowPools > 0 && WindowPools <= plan::MaxPools && WindowPools % (Buffers * Tile) == 0,
                  "window must restart FIX ping-pong on slot zero");
    static constexpr uint32_t window = WindowPools, heads = HeadLimit, tokens = TokenLimit;
    static constexpr uint32_t history = tokens / MinPool - 1, keepPitch = Round(history, KeyLanes);
    // Split lists share the output row, hence parts * list stride <= tokens.
    static constexpr uint32_t capacity = Round(Larger(window + keepPitch, tokens), ScanKeys);
    static_assert(capacity <= UINT16_MAX - ScanKeys, "16-bit histogram loop and gather indices");
    using Fix = Region<float, 0, Buffers * CubeLayout<2, true>::dots>;
    using Keys = Region<uint16_t, Fix::end, capacity>;
    using Ids = Region<uint16_t, Keys::end, capacity>;
    // For long rows the u16 ID plane is idle; use it as Wide's ping-pong peer.
    static_assert(Ids::count * sizeof(uint16_t) >= keepPitch * sizeof(uint32_t), "general ID carry");
    using List = Region<uint16_t, Ids::end, capacity>;
    using Keep = Region<uint16_t, List::end, 2 * keepPitch>;
    using State = Region<uint32_t, Keep::end, StateWords>;
    using Wide = Region<uint32_t, State::end, keepPitch, 1024>;
    using Output = Region<int32_t, Wide::end, tokens>;
    // Separate the MTE2 parameter stream on a 2 KiB boundary. Each input
    // has a full block even for four heads (DataCopyPad writes padding).
    static constexpr uint32_t headPitch = Round(heads, Block / sizeof(float));
    using Params = Region<float, Output::end, 2 * headPitch, 2 * 1024>;
    using Scales = Region<float, Params::end, window>;
    static constexpr uint32_t bytes = Scales::end;
    static_assert(bytes <= UbBudget, "general selector exceeds A5 UB");
};
using General = GeneralLayout<2048, 1, 8192, 64>;

constexpr uint32_t ShardWords = 2 * plan::Slots, RowWords = plan::FastTokens * sizeof(int32_t) / sizeof(uint16_t);
constexpr uint32_t LocalShards = plan::LocalShards;
static_assert(LocalShards == 4 && LocalShards * ShardWords <= RowWords, "four split lists must fit the output row");
static_assert(plan::LegacyMaxPools - 1 <= UINT16_MAX && plan::MaxPools <= LocalShards * plan::LegacyMaxPools,
              "four-way relative IDs must fit in one u16 per pool");
static_assert(plan::FastHeads == 16 && plan::Slots == 512 && plan::PoolTokens == 4 && Tile == KeyLanes,
              "fixed Score128, Carry511 and Expand vector instructions");
template <uint32_t Rows>
struct FastLayout {
    static_assert(Rows == 1 || Rows == 3 || Rows == 4, "unsupported vector grouping");
    static constexpr bool dense = Rows == 4;
    static constexpr uint32_t window = dense ? plan::MaxPrefillPools : 32 * Tile;
    static constexpr uint32_t dots = CubeLayout<Rows>::dots;
    using Fix = Region<float, 0, Buffers * dots>;
    // Keep the same 4-row FIX reservation for all fast specializations.
    using Keys = Region<uint16_t, Buffers * CubeLayout<4>::dots * sizeof(float), Rows * window>;
    using Scales = Region<float, Keys::end, window, dense ? Block : 32 * 1024>;
    // Dense scores replace scales after the only window. Decode row 1
    // uses a separate gap; the 3-row carry path uses ids as a u16 stream.
    using Scores = Region<float, Rows == 1 ? Keys::end : Scales::offset, window, Rows == 1 ? 16384 : Block>;
    using Ids = Region<uint32_t, Scales::end, window>;
    // Dense consumes all FIX tiles before selection. Decode must retain
    // FIX slots across windows; saved score/id pairs follow the sort area.
    using Pairs = Region<float, dense ? 0 : Ids::end, 2 * window + (dense ? 0 : Rows * ShardWords)>;
    using Temp = Region<float, dense ? Ids::end : (Rows == 1 ? Fix::end : Pairs::end),
                        dense ? 2 * window : window + plan::FastTokens, 8192>;
    // Decode alternatives inside Pairs: three short streams followed by
    // winners, or one work window followed by per-row ping-pong carry.
    static constexpr uint32_t carryBase = Pairs::offset + 3 * window * sizeof(uint16_t);
    static constexpr uint32_t carryPitch = Buffers * ShardWords;
    using Output = Region<int32_t, Larger(Temp::end, Pairs::end), plan::FastTokens, 8192>;
    // Odd row counts round up to a 64-float pair of Q rows, with one more head vector for the shifted load.
    using Params = Region<float, Output::end, (2 * Rows + (Rows % 2 ? 3 : 0)) * plan::FastHeads>;
    static_assert(Fix::end <= Keys::offset && window % ScanKeys == 0 && Params::end <= UbBudget, "fast UB");
    static_assert(!dense || Pairs::end <= Keys::offset, "dense post-FIX alias");
    static_assert(Rows != 1 || (Temp::end <= Keys::offset && Scores::end <= Scales::offset), "decode gaps");
    static_assert(dense || (carryBase + Rows * carryPitch * sizeof(uint16_t) <= Pairs::end &&
                            (window + plan::Slots) * sizeof(uint16_t) <= Ids::count * sizeof(uint32_t)),
                  "decode scratch");
    static_assert(Temp::count >= Rows * StatePitch, "per-row histogram state");
};

// Long prefill keeps FIX live across windows. The u16 selection stream
// doubles as the widened final IDs only after Carry511 has consumed it.
struct LongLayout {
    static constexpr uint32_t window = plan::LongWindow, dots = CubeLayout<4>::dots;
    // Reserve a prefix per row so the next window lands directly after the carry.
    static constexpr uint32_t keyPitch = window + plan::Slots;
    using Keys = Region<uint16_t, Buffers * dots * sizeof(float), 4 * keyPitch>;
    using Scales = Region<float, Keys::end, window>;
    using Scores = Scales;
    using Ids = Region<uint32_t, Scales::end, (window + plan::Slots) / 2>;
    using Pairs = Ids;  // no sort on this fixed multi-window path
    static constexpr uint32_t carryBase = Pairs::end, carryPitch = Buffers * ShardWords;
    // A single-window tie can fill the entire stream. Multi-window rows
    // instead need four ping-pong lists; these lifetimes are disjoint.
    using Temp = Region<float, carryBase + Larger(window, 4 * carryPitch) * sizeof(uint16_t), StatePitch>;
    static_assert(window % ScanKeys == 0 && keyPitch < UINT16_MAX, "aligned histogram and u16 gather");
    using Output = Region<int32_t, Temp::end, plan::FastTokens>;
    using Params = Region<float, Output::end, 4 * 2 * plan::FastHeads + 16>;
    static_assert(Params::end <= UbBudget && plan::MaxLongPools - 1 <= UINT16_MAX, "long prefill capacity");
};
// Direct decode reserves a carry prefix in each row. Split jobs keep their
// dense score layout, including the strided raw-key DMA.
template <bool Full>
struct DecodeLayout {
    static constexpr uint32_t window = 88 * Tile, dots = CubeLayout<3>::dots;
    using Fix = Region<float, 0, Buffers * dots>;
    using Keys = Region<uint16_t, Fix::end, 3 * (window + (Full ? plan::Slots : 0))>;
    using Scales = Region<float, Keys::end, window>;
    using Scores = Scales;
    // The last scale read precedes selection. Reuse that space for the
    // sequential selection stream; work and carry must remain separate.
    using Ids = Region<uint32_t, Scales::offset, (window + plan::Slots) / 2>;
    using Pairs = Region<float, Scales::end, (window + plan::Slots) / 2>;
    // Only a single-window direct row needs Pairs for its selection stream.
    // Otherwise that arena holds 512 u16 keys + 512 u32 IDs per carry slot.
    static constexpr uint32_t carryBase = Full ? Pairs::offset : Pairs::end;
    static constexpr uint32_t carryPitch = Buffers * (Full ? 3 * plan::Slots : ShardWords);
    using Temp = Region<float, Larger(Pairs::end, carryBase + 3 * carryPitch * sizeof(uint16_t)), 3 * StatePitch>;
    using Output = Region<int32_t, Temp::end, plan::FastTokens>;
    using Params = Region<float, Output::end, 3 * 2 * plan::FastHeads + 48>;
    static_assert(Params::end <= UbBudget && window % ScanKeys == 0 && window + plan::Slots < UINT16_MAX &&
                      Ids::end <= Scales::end,
                  "decode UB and u16 scan");
};
template <>
struct FastLayout<3> : DecodeLayout<false> {};
template <uint32_t Rows, bool Long>
struct VectorLayout : FastLayout<Rows> {};
template <>
struct VectorLayout<3, true> : DecodeLayout<true> {};
template <>
struct VectorLayout<4, true> : LongLayout {};

// BSND blocks stream wide logical IDs without borrowing the FIX or scale arenas.
struct BlockLayout {
    static constexpr uint32_t rows = 4, window = 8192, dots = CubeLayout<rows>::dots;
    static constexpr uint32_t keyPitch = window + plan::Slots;
    static constexpr uint32_t carryCount = rows * Buffers * plan::Slots;
    using Fix = Region<float, 0, Buffers * dots>;
    using Keys = Region<uint16_t, Fix::end, rows * keyPitch>;
    using Scales = Region<float, Keys::end, window>;
    using List = Region<uint16_t, Scales::end, keyPitch>;
    using CarryKeys = Region<uint16_t, List::end, carryCount>;
    using CarryIds = Region<uint32_t, CarryKeys::end, carryCount>;
    using State = Region<uint32_t, CarryIds::end, StatePitch>;
    using Output = Region<int32_t, State::end, plan::FastTokens>;
    // PrepareWeights loads one extra head vector past the last parameter pair.
    using Params = Region<float, Output::end, (2 * rows + 1) * plan::FastHeads>;
    static_assert(2 * rows == plan::LaunchRows && window % (Buffers * Tile) == 0 && window % ScanKeys == 0 &&
                      keyPitch <= UINT16_MAX - ScanKeys && Params::end <= UbBudget,
                  "BSND block UB and ping-pong bounds");
};

// Shards keep relative IDs. Four independent CDF states let the rows share
// the barriers between histogram passes; carry slots are stored row-major.
struct BlockShardLayout : BlockLayout {
    using Carry = Region<uint16_t, List::end, Buffers * rows * ShardWords>;
    using States = Region<uint32_t, Carry::end, rows * StatePitch>;
    static_assert(States::end <= Params::offset, "Q8 shard UB");
};

// Merges start after SyncAll: the entire FIX/selector arena is dead.
template <bool Raw>
struct MergeLayout {
    static constexpr uint32_t pools = Raw ? plan::RawPoolsPerRow : plan::MaxWaveParts * plan::Slots;
    using Keys = Region<uint16_t, 0, pools>;
    using Ids = Region<uint16_t, Keys::end, pools>;
    using List = Region<uint16_t, Raw ? Keys::end : Ids::end, pools>;
    static constexpr uint32_t alignment = Raw ? 1024 : 4096;
    using State = Region<uint32_t, List::end, StateWords, Raw ? Block : 8192>;
    using Wide = Region<uint32_t, State::end, plan::Slots, alignment>;
    using Output = Region<int32_t, Wide::end, plan::FastTokens, alignment>;
    static_assert(pools % ScanKeys == 0 && pools < UINT16_MAX && Output::end <= UbBudget, "merge scan");
};

struct WideMergeLayout {
    static constexpr uint32_t pools = plan::MaxWaveParts * plan::Slots;
    using Keys = Region<uint16_t, 0, pools>;
    using Ids = Region<uint32_t, Keys::end, pools>;
    using List = Region<uint16_t, Ids::end, pools>;
    using State = Region<uint32_t, List::end, StateWords>;
    using Wide = Region<uint32_t, State::end, plan::Slots>;
    using Output = Region<int32_t, Wide::end, plan::FastTokens>;
    static_assert(plan::MaxWaveParts * plan::WideListWords <= plan::RawPoolsPerRow && Output::end <= UbBudget,
                  "wide decode merge storage");
};
}  // namespace pki_storage
