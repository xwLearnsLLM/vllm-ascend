#pragma once
#include "vector_io.hpp"
#include "params.hpp"
namespace mega {
using bf = bfloat16_t;
__aicore__ inline int med(int a, int b)
{
    return a < b ? a : b;
}
__aicore__ inline int up(int a, int b)
{
    return (a + b - 1) / b;
}
template <class T>
__aicore__ inline GlobalTensor<T> gm(uint64_t v)
{
    return global<T>((GM_ADDR)v);
}

__aicore__ inline int64_t historyPage(const MegaArgs& d, int64_t page)
{
    return page * d.historyStride;
}
__aicore__ inline int64_t checkpointHead(const MegaArgs& d, int64_t page, int head, int row = 0, int rows = 128,
                                         int columns = 128)
{
    return page * d.checkpointStride + (head * rows + row) * columns;
}
__aicore__ inline int64_t replayPosition(const MegaArgs& d, int64_t page, int head, int token, int width = 257)
{
    return page * d.replayStride + (int64_t(head) * d.S + token) * width;
}
__aicore__ inline int64_t index(uint64_t addr, int at, int wide)
{
    return wide ? gm<int64_t>(addr).GetValue(at) : gm<int32_t>(addr).GetValue(at);
}
__aicore__ inline float bval(uint64_t addr, int64_t idx)
{
    union {
        uint32_t u;
        float f;
    } bits;
    bits.u = uint32_t(gm<uint16_t>(addr).GetValue(idx)) << 16;
    return bits.f;
}
__aicore__ inline float unary(float v, int mode)
{
    auto t = local<float>(186 * 1024, 8);
    Duplicate(t, v, 8);
    sync();
    if (mode == 0)
        Exp(t, t, 8);
    else if (mode == 1)
        Ln(t, t, 8);
    else
        Rsqrt(t, t, 8);
    sync();
    float result = t.GetValue(0);
    SetFlag<HardEvent::S_V>(0);
    WaitFlag<HardEvent::S_V>(0);
    if (mode == 2) result = result * (1.5f - 0.5f * v * result * result);
    return result;
}
__aicore__ inline float stableSoftplus(float x)
{
    constexpr float kSplit = 0.015625f;
    const float ax = x < 0.f ? -x : x;
    const float u = unary(-ax, 0);
    const float log1pU = u <= kSplit ? u * (1.f + u * (-0.5f + u * (0.33333334f - 0.25f * u))) : unary(1.f + u, 1);
    return (x > 0.f ? x : 0.f) + log1pU;
}
__aicore__ inline float sum1(LocalTensor<float> t, int n)
{
    auto result = local<float>(185 * 1024, 8), temp = local<float>(176 * 1024, 2048);
    ReduceSum(result, t, temp, n);
    sync();
    const float value = result.GetValue(0);
    SetFlag<HardEvent::S_V>(0);
    WaitFlag<HardEvent::S_V>(0);
    return value;
}
__aicore__ inline void bfload(LocalTensor<float> dst, uint64_t addr, int64_t offset, int n)
{
    auto b = local<bf>(160 * 1024, 16384);
    load(b, gm<bf>(addr)[offset], n);
    sync();
    Cast(dst, b, RoundMode::CAST_NONE, n);
    sync();
}
__aicore__ inline void bfsave(uint64_t addr, int64_t offset, LocalTensor<float> val, int n)
{
    auto b = local<bf>(160 * 1024, 8192);
    Cast(b, val, RoundMode::CAST_RINT, n);
    sync();
    store(gm<bf>(addr)[offset], b, n);
    sync();
}
#define MEGA_QUANT_VECTOR_BARRIER() PipeBarrier<PIPE_V>()

template <int K = 5120>
__aicore__ inline void quantize(uint64_t xx, uint64_t codes, uint64_t step, int rows, int cols, int id, int stride)
{
    if (id >= rows) return;
    constexpr int floatBytes = K * sizeof(float), halfBytes = K * sizeof(half);
    // Keep BF16 staging completely disjoint from q8 (which ends at <=162 KiB for K=6144)
    // so next-row MTE2 prefetch overlaps with current-row vector quantization and MTE3 store.
    constexpr int stageOffset = 164 * 1024;
    constexpr int scaleOffset = 178 * 1024;
    auto x = local<float>(0, K), ab = local<float>(floatBytes, K), tmp = local<float>(2 * floatBytes, K);
    auto coarse = local<float>(3 * floatBytes, K), part = local<float>(4 * floatBytes, K);
    auto qi = local<int32_t>(5 * floatBytes, K);
    auto qh = local<half>(6 * floatBytes, K);
    auto q8 = local<int8_t>(6 * floatBytes + halfBytes, K);
    auto hi = local<float>(scaleOffset, 8);
    auto stage = local<bf>(stageOffset, K);
    const int n = cols;
    load(stage, gm<bf>(xx)[int64_t(id) * cols], n);
    SetFlag<HardEvent::MTE2_V>(0);
    bool hasPrev = false;
    for (int t = id; t < rows; t += stride) {
        const int64_t off = int64_t(t) * cols;
        const int nextT = t + stride;
        WaitFlag<HardEvent::MTE2_V>(0);
        Cast(x, stage, RoundMode::CAST_NONE, n);
        if (nextT < rows) {
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
            load(stage, gm<bf>(xx)[int64_t(nextT) * cols], n);
            SetFlag<HardEvent::MTE2_V>(0);
        }
        MEGA_QUANT_VECTOR_BARRIER();
        Abs(ab, x, n);
        if (hasPrev) WaitFlag<HardEvent::MTE3_V>(0);
        MEGA_QUANT_VECTOR_BARRIER();
        ReduceMax(hi, ab, tmp, n, false);
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
        const float s = hi.GetValue(0) / 127.f;
        hi.SetValue(0, s);
        SetFlag<HardEvent::S_MTE3>(0);
        WaitFlag<HardEvent::S_MTE3>(0);
        store(gm<float>(step)[t], hi, 1);
        SetFlag<HardEvent::MTE3_V>(0);
        // Refine around an FP16 quotient with an exact split product before rounding
        // to the nearest even integer via INT32, using fast scalar reciprocal Muls.
        const float divisor = s == 0.f ? 1.f : s;
        const float inv = 1.0f / divisor;
        union {
            float f;
            uint32_t u;
        } high;
        high.f = divisor;
        high.u &= 0xfffff000u;
        const float low = divisor - high.f;
        Muls(tmp, x, inv, n);
        MEGA_QUANT_VECTOR_BARRIER();
        Cast(qh, tmp, RoundMode::CAST_RINT, n);
        MEGA_QUANT_VECTOR_BARRIER();
        Cast(coarse, qh, RoundMode::CAST_NONE, n);
        MEGA_QUANT_VECTOR_BARRIER();
        Muls(part, coarse, high.f, n);
        MEGA_QUANT_VECTOR_BARRIER();
        Sub(x, x, part, n);
        MEGA_QUANT_VECTOR_BARRIER();
        Muls(part, coarse, low, n);
        MEGA_QUANT_VECTOR_BARRIER();
        Sub(x, x, part, n);
        MEGA_QUANT_VECTOR_BARRIER();
        Muls(tmp, x, inv, n);
        MEGA_QUANT_VECTOR_BARRIER();
        Add(tmp, coarse, tmp, n);
        MEGA_QUANT_VECTOR_BARRIER();
        Cast(qi, tmp, RoundMode::CAST_RINT, n);
        MEGA_QUANT_VECTOR_BARRIER();
        Cast(x, qi, RoundMode::CAST_RINT, n);
        MEGA_QUANT_VECTOR_BARRIER();
        Cast(qh, x, RoundMode::CAST_NONE, n);
        if (hasPrev) WaitFlag<HardEvent::MTE3_V>(1);
        MEGA_QUANT_VECTOR_BARRIER();
        Cast(q8, qh, RoundMode::CAST_RINT, n);
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        store(gm<int8_t>(codes)[off], q8, n);
        SetFlag<HardEvent::MTE3_V>(1);
        hasPrev = true;
    }
    if (hasPrev) {
        WaitFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(1);
    }
    sync();
}

__aicore__ inline void dequantIssueLoad(uint64_t acc, uint64_t step, uint64_t scale, int rows, int cols, int pitch,
                                        int group, int tiles, int slot, int job)
{
    constexpr int K = 512, SlotBytes = 48 * 1024;
    const int base = slot * SlotBytes;
    auto ia = local<int32_t>(base, K * 8);
    auto wbf = local<bf>(base + 40 * 1024, K);
    auto steps = local<float>(base + 44 * 1024, 16);
    const int row = (job / tiles) * group, col = (job % tiles) * K;
    const int nr = med(group, rows - row), n = med(K, cols - col);
    const DataCopyExtParams iaCopy{static_cast<uint16_t>(nr), static_cast<uint32_t>(n * sizeof(int32_t)),
                                   static_cast<uint32_t>((pitch - n) * sizeof(int32_t)), 0, 0};
    const DataCopyPadExtParams<int32_t> i32Pad{false, 0, 0, 0};
    DataCopyPad(ia, gm<int32_t>(acc)[int64_t(row) * pitch + col], iaCopy, i32Pad);
    load(steps, gm<float>(step)[row], nr);
    load(wbf, gm<bf>(scale)[col], n);
    SetFlag<HardEvent::MTE2_V>(slot);
    SetFlag<HardEvent::MTE2_S>(slot);
}

__aicore__ inline void dequantize(uint64_t acc, uint64_t step, uint64_t scale, uint64_t yy, int rows, int cols, int id,
                                  int stride, int accStride = 0)
{
    constexpr int K = 512, SlotBytes = 48 * 1024;
    const int pitch = accStride ? accStride : cols;
    const int group = (cols < K) ? 1 : (rows <= 8 ? 2 : (rows <= 16 ? 4 : 8));
    const int tiles = up(cols, K);
    const int rowGroups = up(rows, group);
    const int totalJobs = rowGroups * tiles;
    if (id >= totalJobs) return;
    bool vMte2Pending[2] = {false, false};
    bool sMte2Pending[2] = {false, false};
    bool mte3Pending[2] = {false, false};
    dequantIssueLoad(acc, step, scale, rows, cols, pitch, group, tiles, 0, id);
    int iter = 0;
    for (int job = id; job < totalJobs; job += stride, ++iter) {
        const int p = iter & 1, np = p ^ 1;
        const int nextJob = job + stride;
        if (nextJob < totalJobs) {
            if (vMte2Pending[np]) {
                WaitFlag<HardEvent::V_MTE2>(np);
                vMte2Pending[np] = false;
            }
            if (sMte2Pending[np]) {
                WaitFlag<HardEvent::S_MTE2>(np);
                sMte2Pending[np] = false;
            }
            dequantIssueLoad(acc, step, scale, rows, cols, pitch, group, tiles, np, nextJob);
        }
        const int base = p * SlotBytes;
        auto ia = local<int32_t>(base, K * 8);
        auto a = local<float>(base + 16 * 1024, K * 8);
        auto narrow = local<bf>(base + 32 * 1024, K * 8);
        auto wbf = local<bf>(base + 40 * 1024, K);
        auto weights = local<float>(base + 42 * 1024, K);
        auto steps = local<float>(base + 44 * 1024, 16);
        const int row = (job / tiles) * group, col = (job % tiles) * K;
        const int nr = med(group, rows - row), n = med(K, cols - col);
        WaitFlag<HardEvent::MTE2_V>(p);
        WaitFlag<HardEvent::MTE2_S>(p);
        Cast(a, ia, RoundMode::CAST_RINT, nr * n);
        Cast(weights, wbf, RoundMode::CAST_NONE, n);
        SetFlag<HardEvent::V_MTE2>(p);
        vMte2Pending[p] = true;
        MEGA_QUANT_VECTOR_BARRIER();
        for (int i = 0; i < nr; i++) Muls(a[i * n], a[i * n], steps.GetValue(i), n);
        SetFlag<HardEvent::S_MTE2>(p);
        sMte2Pending[p] = true;
        MEGA_QUANT_VECTOR_BARRIER();
        for (int i = 0; i < nr; i++) Mul(a[i * n], a[i * n], weights, n);
        if (mte3Pending[p]) {
            WaitFlag<HardEvent::MTE3_V>(p);
            mte3Pending[p] = false;
        }
        MEGA_QUANT_VECTOR_BARRIER();
        Cast(narrow, a, RoundMode::CAST_RINT, nr * n);
        SetFlag<HardEvent::V_MTE3>(p);
        WaitFlag<HardEvent::V_MTE3>(p);
        const DataCopyExtParams outCopy{static_cast<uint16_t>(nr), static_cast<uint32_t>(n * sizeof(bf)), 0,
                                        static_cast<uint32_t>((cols - n) * sizeof(bf)), 0};
        DataCopyPad(gm<bf>(yy)[int64_t(row) * cols + col], narrow, outCopy);
        SetFlag<HardEvent::MTE3_V>(p);
        mte3Pending[p] = true;
    }
    for (int s = 0; s < 2; ++s) {
        if (vMte2Pending[s]) WaitFlag<HardEvent::V_MTE2>(s);
        if (sMte2Pending[s]) WaitFlag<HardEvent::S_MTE2>(s);
        if (mte3Pending[s]) WaitFlag<HardEvent::MTE3_V>(s);
    }
    sync();
}

// Tile-scoped dequantizer paired 1:2 with AIC via CrossCoreSetFlag/WaitFlag.
// Processes one [row0..row0+tileRows, col0..col0+tileCols) INT32 accumulator tile
// (tileCols <= 128, multiple of 16) split evenly across the two paired AIV sub-blocks.
// Uses two 24 KiB ping-pong slots ([4K, 52K) << 192 KiB UB), bit-exact with dequantize().
__aicore__ inline void dequantizeTileChunkLoad(uint64_t acc, uint64_t step, int cols, int row, int col0, int nr, int nc,
                                               int slot)
{
    constexpr int Chunk = 16, ColMax = 128, SlotBytes = 24 * 1024;
    const int base = 4 * 1024 + slot * SlotBytes;
    auto ia = local<int32_t>(base, Chunk * ColMax);
    auto steps = local<float>(base + 20 * 1024, Chunk);
    const DataCopyExtParams iaCopy{static_cast<uint16_t>(nr), static_cast<uint32_t>(nc * sizeof(int32_t)),
                                   static_cast<uint32_t>((cols - nc) * sizeof(int32_t)), 0, 0};
    const DataCopyPadExtParams<int32_t> i32Pad{false, 0, 0, 0};
    DataCopyPad(ia, gm<int32_t>(acc)[int64_t(row) * cols + col0], iaCopy, i32Pad);
    load(steps, gm<float>(step)[row], nr);
    SetFlag<HardEvent::MTE2_V>(slot);
    SetFlag<HardEvent::MTE2_S>(slot);
}

__aicore__ inline void dequantizeTile(uint64_t acc, uint64_t step, uint64_t scale, uint64_t yy, int cols, int row0,
                                      int col0, int tileRows, int tileCols, int subIdx)
{
    constexpr int Chunk = 16, ColMax = 128, SlotBytes = 24 * 1024;
    const int half = (tileRows + 1) / 2;
    const int rStart = subIdx == 0 ? 0 : half;
    const int rCount = subIdx == 0 ? half : (tileRows - half);
    if (rCount <= 0) return;

    auto wbf = local<bf>(0, ColMax);
    auto weights = local<float>(1024, ColMax);
    load(wbf, gm<bf>(scale)[col0], tileCols);
    SetFlag<HardEvent::MTE2_V>(2);

    bool vMte2Pending[2] = {false, false};
    bool sMte2Pending[2] = {false, false};
    bool mte3Pending[2] = {false, false};

    const int firstNr = med(Chunk, rCount);
    dequantizeTileChunkLoad(acc, step, cols, row0 + rStart, col0, firstNr, tileCols, 0);

    WaitFlag<HardEvent::MTE2_V>(2);
    Cast(weights, wbf, RoundMode::CAST_NONE, tileCols);
    PipeBarrier<PIPE_V>();

    int iter = 0;
    for (int off = 0; off < rCount; off += Chunk, ++iter) {
        const int p = iter & 1, np = p ^ 1;
        const int nextOff = off + Chunk;
        if (nextOff < rCount) {
            if (vMte2Pending[np]) {
                WaitFlag<HardEvent::V_MTE2>(np);
                vMte2Pending[np] = false;
            }
            if (sMte2Pending[np]) {
                WaitFlag<HardEvent::S_MTE2>(np);
                sMte2Pending[np] = false;
            }
            dequantizeTileChunkLoad(acc, step, cols, row0 + rStart + nextOff, col0, med(Chunk, rCount - nextOff),
                                    tileCols, np);
        }
        const int nr = med(Chunk, rCount - off);
        const int base = 4 * 1024 + p * SlotBytes;
        auto ia = local<int32_t>(base, Chunk * ColMax);
        auto a = local<float>(base + 8 * 1024, Chunk * ColMax);
        auto narrow = local<bf>(base + 16 * 1024, Chunk * ColMax);
        auto steps = local<float>(base + 20 * 1024, Chunk);

        WaitFlag<HardEvent::MTE2_V>(p);
        WaitFlag<HardEvent::MTE2_S>(p);
        Cast(a, ia, RoundMode::CAST_RINT, nr * tileCols);
        SetFlag<HardEvent::V_MTE2>(p);
        vMte2Pending[p] = true;
        MEGA_QUANT_VECTOR_BARRIER();
        for (int i = 0; i < nr; ++i) Muls(a[i * tileCols], a[i * tileCols], steps.GetValue(i), tileCols);
        SetFlag<HardEvent::S_MTE2>(p);
        sMte2Pending[p] = true;
        MEGA_QUANT_VECTOR_BARRIER();
        for (int i = 0; i < nr; ++i) Mul(a[i * tileCols], a[i * tileCols], weights, tileCols);
        if (mte3Pending[p]) {
            WaitFlag<HardEvent::MTE3_V>(p);
            mte3Pending[p] = false;
        }
        MEGA_QUANT_VECTOR_BARRIER();
        Cast(narrow, a, RoundMode::CAST_RINT, nr * tileCols);
        SetFlag<HardEvent::V_MTE3>(p);
        WaitFlag<HardEvent::V_MTE3>(p);
        const DataCopyExtParams outCopy{static_cast<uint16_t>(nr), static_cast<uint32_t>(tileCols * sizeof(bf)), 0,
                                        static_cast<uint32_t>((cols - tileCols) * sizeof(bf)), 0};
        DataCopyPad(gm<bf>(yy)[int64_t(row0 + rStart + off) * cols + col0], narrow, outCopy);
        SetFlag<HardEvent::MTE3_V>(p);
        mte3Pending[p] = true;
    }
    for (int s = 0; s < 2; ++s) {
        if (vMte2Pending[s]) WaitFlag<HardEvent::V_MTE2>(s);
        if (sMte2Pending[s]) WaitFlag<HardEvent::S_MTE2>(s);
        if (mte3Pending[s]) WaitFlag<HardEvent::MTE3_V>(s);
    }
    // Ensure wbf/weights are released before the next tile's MTE2 loads into wbf.
    SetFlag<HardEvent::V_MTE2>(2);
    WaitFlag<HardEvent::V_MTE2>(2);
}
#undef MEGA_QUANT_VECTOR_BARRIER
// A tile owns its channel strip, including the two retained history rows.
// All supported channel partitions are multiples of 128.
template <class Args>
__aicore__ inline void conv(const Args& d, uint64_t raw, uint64_t filtered, uint64_t packedQK, uint64_t firstBF, int id,
                            int stride)
{
    constexpr int B = 128, Rows = 16;
    auto input = local<bf>(0, (Rows + 3) * B);
    auto wide = local<float>(8192, (Rows + 3) * B);
    auto weights = local<float>(20 * 1024, 4 * B);
    auto sums = local<float>(24 * 1024, Rows * B), tmp = local<float>(32 * 1024, Rows * B);
    auto rounded = local<bf>(40 * 1024, Rows * B);
    const int tiles = d.C / B;
    for (int job = id; job < d.N * tiles; job += stride) {
        const int row = job / tiles, col = (job % tiles) * B;
        const int first = index(d.starts, row, d.offset64), end = index(d.starts, row + 1, d.offset64);
        const int64_t page = index(d.ids, row, d.page64);
        if (first >= end || page <= 0 || page >= d.M) continue;
        auto history = gm<bf>(d.history)[historyPage(d, page) + col];
        readRows(input, gm<bf>(d.conv)[col], 4, B, d.C);
        Cast(weights, input, RoundMode::CAST_NONE, 4 * B);
        sync();
        readRows(input, history, 3, B, d.C);
        writeRows(history, input[B], 2, B, d.C);
        for (int64_t t = first; t < end; t += Rows) {
            const int nr = med(Rows, end - t);
            if (t != first) readRows(input, gm<bf>(raw)[(t - 3) * (d.C + d.Z) + col], 3, B, d.C + d.Z);
            readRows(input[3 * B], gm<bf>(raw)[t * (d.C + d.Z) + col], nr, B, d.C + d.Z);
            writeRows(history[(t - first + 2) * d.C], input[3 * B], nr, B, d.C);
            Cast(wide, input, RoundMode::CAST_NONE, (nr + 3) * B);
            sync();
            for (int stripe = 0; stripe < B; stripe += 64) {
                Mul(sums[stripe], wide[stripe], weights[stripe], uint64_t(64), uint8_t(nr),
                    BinaryRepeatParams(1, 1, 1, B / 8, B / 8, 0));
                sync();
            }
            for (int tap = 1; tap < 4; tap++) {
                for (int stripe = 0; stripe < B; stripe += 64) {
                    Mul(tmp[stripe], wide[tap * B + stripe], weights[tap * B + stripe], uint64_t(64), uint8_t(nr),
                        BinaryRepeatParams(1, 1, 1, B / 8, B / 8, 0));
                    sync();
                }
                Add(sums, sums, tmp, nr * B);
                sync();
            }
            Muls(tmp, sums, -1.f, nr * B);
            sync();
            Exp(tmp, tmp, nr * B);
            sync();
            Adds(tmp, tmp, 1.f, nr * B);
            sync();
            Div(sums, sums, tmp, nr * B);
            sync();
            Cast(rounded, sums, RoundMode::CAST_RINT, nr * B);
            sync();
            writeRows(gm<bf>(filtered)[t * d.C + col], rounded, nr, B, d.C);
            if (col < d.C - d.Z) {
                const int pitch = d.C - d.Z;
                if (d.cp32 || firstBF) {
                    Cast(sums, rounded, RoundMode::CAST_NONE, nr * B);
                    sync();
                    writeRows(gm<float>(packedQK)[t * pitch + col], sums, nr, B, pitch);
                    if (firstBF && t - first < 64) writeRows(gm<bf>(firstBF)[t * pitch + col], rounded, nr, B, pitch);
                } else
                    writeRows(gm<bf>(packedQK)[t * pitch + col], rounded, nr, B, pitch);
            }
        }
    }
}
#include "batched_short_conv.hpp"
}  // namespace mega
