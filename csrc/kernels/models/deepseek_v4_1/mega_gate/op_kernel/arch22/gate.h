#pragma once
#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "lib/sort/topk.h"
#include "gate_plan.h"
namespace {
using namespace AscendC;
template <HardEvent Event>
__aicore__ inline void Fence()
{
    SetFlag<Event>(EVENT_ID0);
    WaitFlag<Event>(EVENT_ID0);
}

__aicore__ inline int32_t Minimum(int32_t a, int32_t b)
{
    return a < b ? a : b;
}

__aicore__ inline void Score(const LocalTensor<float>& output, const LocalTensor<float>& input,
                             const LocalTensor<float>& work, const LocalTensor<uint8_t>& mask, int32_t count)
{
    auto q = work;
    auto sum = work[count];
    auto denom = work[2 * count];
    auto tail = work[3 * count];
    auto factor = work[2 * count];
    auto central = work[4 * count];

    Abs(q, input, count);
    PipeBarrier<PIPE_V>();
    Muls(q, q, -1.0f, count);
    PipeBarrier<PIPE_V>();
    Exp(q, q, count);
    PipeBarrier<PIPE_V>();
    Adds(sum, q, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Adds(denom, sum, -1.0f, count);
    Ln(central, sum, count);
    PipeBarrier<PIPE_V>();
    Maxs(denom, denom, 5.9604644775390625e-8f, count);
    PipeBarrier<PIPE_V>();
    Div(central, central, denom, count);
    Maxs(sum, input, 0.0f, count);
    PipeBarrier<PIPE_V>();
    Mul(central, central, q, count);
    PipeBarrier<PIPE_V>();
    Add(central, central, sum, count);
    PipeBarrier<PIPE_V>();
    Sqrt(central, central, count);

    Muls(factor, q, -0.25f, count);
    Mins(tail, input, 0.0f, count);
    PipeBarrier<PIPE_V>();
    Adds(factor, factor, 1.0f, count);
    Muls(tail, tail, 0.5f, count);
    PipeBarrier<PIPE_V>();
    Exp(tail, tail, count);
    PipeBarrier<PIPE_V>();
    Mul(tail, tail, factor, count);
    Compares(mask, input, -8.0f, CMPMODE::LT, count);
    PipeBarrier<PIPE_V>();
    Select(output, mask, tail, central, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
    PipeBarrier<PIPE_V>();
}

struct Extra {
    __gm__ const float* image;
    __gm__ const uint8_t* isImage;
    __gm__ const uint8_t* fixed;
    __gm__ const uint8_t* random;
    __gm__ int64_t* logical;
};

__aicore__ inline void FillMissingRanks(int width, int length, LocalTensor<int64_t> logical, LocalTensor<float> values,
                                        int step)
{
    auto bits = values.ReinterpretCast<uint32_t>();
    if (bits.GetValue((length - 1) * step) != 0xff800000u) return;
    uint64_t used = 0;
    for (int j = 0; j < length; ++j) {
        if (bits.GetValue(j * step) != 0xff800000u) {
            if (width) used |= 1ULL << (logical.GetValue(j) & (2 * width - 1));
            continue;
        }
        int col = 0;
        if (width) {
            while (col < width && ((used & (used >> width)) & (1ULL << col))) ++col;
            if (col == width) trap();
            used |= 1ULL << col;
        }
        logical.SetValue(j, col);
    }
}

// 每 128 列合并为一个有序段。每段保留前 32 个即可覆盖所有合法 TopK。
// 复用 Score 临时区。最少两行、每行 64 对齐，因此可容纳 6 * padded。
__aicore__ inline void RankRow(int n, int t, bool fixed, LocalTensor<float> scores, __gm__ const float* bias,
                               LocalTensor<float> work, LocalTensor<uint8_t> check, LocalTensor<int64_t> logical,
                               LocalTensor<float> values)
{
    const int padded = (n + 127) / 128 * 128;
    const int aligned = (n + 63) / 64 * 64;
    auto indices = work[padded].ReinterpretCast<uint32_t>();
    auto tuples = work[2 * padded];
    auto packed = work[4 * padded];
    Fence<HardEvent::S_V>();
    Compares(check[64], scores, 0.0f, CMPMODE::GE, aligned);
    Compares(check[128], scores, 3.40282346e38f, CMPMODE::LT, aligned);
    const int groups = padded / 128;
    if (!fixed) {
        if (n != padded) Duplicate(work, -__builtin_inff(), padded);
        CreateVecIndex(indices.ReinterpretCast<int32_t>(), int32_t{0}, padded);
        PipeBarrier<PIPE_V>();
        if (bias) {
            GlobalTensor<float> src;
            src.SetGlobalBuffer(const_cast<__gm__ float*>(bias));
            Fence<HardEvent::V_MTE2>();
            DataCopyPad(tuples, src, DataCopyExtParams{1, static_cast<uint32_t>(n * 4), 0, 0, 0},
                        DataCopyPadExtParams<float>{});
            Fence<HardEvent::MTE2_V>();
            Add(work, scores, tuples, n);
            PipeBarrier<PIPE_V>();
            Compare(check, work, work, CMPMODE::EQ, padded);
            Duplicate(tuples, -__builtin_inff(), padded);
            PipeBarrier<PIPE_V>();
            Select(work, check, work, tuples, SELMODE::VSEL_TENSOR_TENSOR_MODE, padded);
        } else {
            Adds(work, scores, 0.0f, n);
        }
        PipeBarrier<PIPE_V>();
        Sort32<float>(tuples, work, indices, padded / 32);
        PipeBarrier<PIPE_V>();
        uint16_t lengths[4] = {32, 32, 32, 32};
        MrgSort4Info first(lengths, false, 15, groups);
        MrgSortSrcList<float> lists(tuples, tuples[64], tuples[128], tuples[192]);
        MrgSort<float>(packed, lists, first);
        PipeBarrier<PIPE_V>();
        if (groups > 1) {
            // 每个 128 项有序段占 32 个数据块，搬入前 8 个块并按原列顺序归并。
            DataCopy(tuples, packed, DataCopyParams{static_cast<uint16_t>(groups), 8, 24, 0});
            PipeBarrier<PIPE_V>();
            lengths[2] = groups > 2 ? 32 : 0;
            lengths[3] = groups > 3 ? 32 : 0;
            MrgSort4Info last(lengths, false, (1 << groups) - 1, 1);
            MrgSort<float>(packed, lists, last);
        }
    }
    Fence<HardEvent::V_S>();
    auto valid = check.ReinterpretCast<uint64_t>();
    for (int j = 0; j < n; j += 64) {
        uint64_t expected = ~0ULL >> (64 - Minimum(64, n - j));
        if ((valid.GetValue(8 + j / 64) & valid.GetValue(16 + j / 64) & expected) != expected) trap();
    }
    if (fixed) return;
    for (int j = 0; j < t; ++j) {
        logical.SetValue(j, packed.ReinterpretCast<int32_t>().GetValue(2 * j + 1));
        values.SetValue(j, packed.GetValue(2 * j));
    }
}

__aicore__ __attribute__((noinline)) void FinishRow(const Plan& p, int64_t r, LocalTensor<float> scores,
                                                    __gm__ const float* bias, __gm__ const uint8_t* mask,
                                                    __gm__ const int32_t* map, __gm__ const uint8_t* counts,
                                                    LocalTensor<int64_t> ids, LocalTensor<float> weights, Extra e,
                                                    LocalTensor<int64_t> logical, LocalTensor<uint32_t> rng,
                                                    LocalTensor<float> work, LocalTensor<uint8_t> check)
{
    int t = p.t, width = t + p.shared;
    if (e.logical && ((mask && !mask[r]) || (e.random && e.random[r]))) {
        for (int i = 0; i < t; i++) logical.SetValue(i, -1);
    }
    if (mask && !mask[r]) {
        for (int i = 0; i < width; i++) {
            ids.SetValue(i, -1);
            weights.SetValue(i, 0);
        }
        return;
    }
    auto count = reinterpret_cast<__gm__ const int32_t*>(counts);
    if (e.random && e.random[r]) {
        uint32_t total = p.n + p.shared;
        if (count) {
            total = 0;
            for (int i = 0; i < p.n + p.shared; i++) total += count[i];
        }
        if (total < width) trap();
        uint32_t a = (width + 7) / 8 * 8;
        // A2 短向量 PhiloxRandom 穿刺出现整行重复值，逐组执行原算法七轮。
        for (uint32_t g = 0; g < a / 2; g++) {
            uint32_t x = r * a / 2 + g, y = 0, z = 0, w = 0, u = p.rank, v = 0;
            for (int j = 0; j < 7; j++) {
                uint64_t l = 0xd2511f53ULL * x, h = 0xcd9e8d57ULL * z;
                x = (h >> 32) ^ y ^ u;
                y = h;
                z = (l >> 32) ^ w ^ v;
                w = l;
                u += 0x9e3779b9u;
                v += 0xbb67ae85u;
            }
            rng.SetValue(g * 4, x);
            rng.SetValue(g * 4 + 1, y);
            rng.SetValue(g * 4 + 2, z);
            rng.SetValue(g * 4 + 3, w);
        }
        for (int i = 0; i < width; i++) {
            weights.SetValue(i, ((rng.GetValue(i) >> 9) + 0.5f) * 0x1p-23f);
            uint32_t x = rng.GetValue(a + i) % (total - i);
            for (int j = i - 1; j >= 0; j--)
                if (x >= rng.GetValue(a + j)) x++;
            ids.SetValue(i, x);
            rng.SetValue(a + i, rng.GetValue(a + i) % (total - i));
        }
        return;
    }
    if (e.isImage && e.isImage[r]) bias = e.image;
    bool fixed = e.fixed && e.fixed[r];
    float sum = 0;
    RankRow(p.n, t, fixed, scores, bias, work, check, logical, weights);
    if (!fixed) FillMissingRanks(p.rankWidth, t, logical, weights, 1);
    for (int i = 0; i < t; i++) {
        if (fixed) logical.SetValue(i, e.logical[r * p.stride + i]);
        auto id = logical.GetValue(i);
        if (id < 0 || id >= p.n) trap();
        float s = scores.GetValue(id);
        sum += s;
        weights.SetValue(i, s);
    }
    for (int i = 0; i < width; i++) {
        weights.SetValue(i, i < t ? weights.GetValue(i) / (sum + 1e-20f) * p.scale : 1.f);
        int64_t id = i < t ? logical.GetValue(i) : p.n + i - t;
        if (map) {
            int32_t c = count[id];
            if (c <= 0 || c > p.mapWidth) trap();
            id = map[id * p.mapWidth + (r * 23333 + p.rank) % c];
        }
        ids.SetValue(i, id);
    }
}
// 尾核不补读，固定任务粒度为 16 行。
__aicore__ inline int Begin(const Plan& p, int c)
{
    int groups = p.m / 16;
    return (groups / p.cores * c + Minimum(c, groups % p.cores)) * 16;
}
constexpr int packet = 128 * 128;
// 每核最小 51 个 16 行单位，每组至少 12 个单位，两个半片均非空。
__aicore__ inline int ChunkRows(int span, int h)
{
    const int q = span / 16, ct = (q + 15) / 16;
    return (q / ct + (h < q % ct)) * 16;
}

__aicore__ inline void Pack(const Plan& p, GlobalTensor<bfloat16_t> w, GlobalTensor<bfloat16_t> target)
{
    LocalMemAllocator<Hardware::L1> l1;
    auto b = l1.Alloc<bfloat16_t, packet>();
    const Nd2NzParams cfg{1, 128, 128, 0, static_cast<uint16_t>(p.k), 128, 1, 0};
    const int parts = (p.n + 127) / 128;
    for (int id = GetBlockIdx(); id < parts * (p.k / 128); id += p.cores) {
        const int col = id % parts, kk = id / parts;
        if (p.n == 264 && col == 2) {
            Fill(b.ReinterpretCast<uint16_t>(), InitConstValueParams<uint16_t>{1, 128, 0, 0});
            PipeBarrier<PIPE_MTE2>();
            DataCopy(b, w[256 * p.k + kk * 128], Nd2NzParams{1, 8, 128, 0, static_cast<uint16_t>(p.k), 16, 1, 0});
            Fence<HardEvent::MTE2_MTE3>();
            DataCopy(target[id * packet], b, 2048);
            Fence<HardEvent::MTE3_MTE2>();
            continue;
        }
        DataCopy(b, w[col * 128 * p.k + kk * 128], cfg);
        Fence<HardEvent::MTE2_MTE3>();
        DataCopy(target[id * packet], b, packet);
        Fence<HardEvent::MTE3_MTE2>();
    }
    CrossCoreSetFlag<0, PIPE_MTE3>(12);
    CrossCoreWaitFlag<0>(12);
}

template <int P>
__aicore__ inline void Panel(GlobalTensor<bfloat16_t> x, GlobalTensor<bfloat16_t> w, LocalTensor<bfloat16_t> a,
                             LocalTensor<bfloat16_t> b, int t, int k, int pitch, uint16_t rows)
{
    const Nd2NzParams cfg{1, rows, 128, 0, static_cast<uint16_t>(k), rows, 1, 0};
    DataCopy(a[(t & 1) * packet], x[t * 128], cfg);
    for (int n = 0; n < P; n++)
        DataCopy(b[((t & 1) * P + n) * packet], w[(t * (pitch < 0 ? 3 : pitch) + n) * packet],
                 pitch < 0 && n == 2 ? 2048 : packet);
}

template <int P>
__aicore__ inline void Tile(GlobalTensor<bfloat16_t> x, GlobalTensor<bfloat16_t> w, GlobalTensor<float> out, int k,
                            int pitch, uint16_t rows)
{
    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    auto aa = l1.Alloc<bfloat16_t, 2 * packet>();
    auto bb = l1.Alloc<bfloat16_t, 2 * P * packet>();
    auto a = l0a.Alloc<bfloat16_t, 2 * packet>();
    auto b = l0b.Alloc<bfloat16_t, 2 * packet>();
    auto c = l0c.Alloc<float, 32768>();
    const int steps = k / 128;
    Panel<P>(x, w, aa, bb, 0, k, pitch, rows);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    for (int t = 0; t < steps; t++) {
        const int slot = t & 1;
        if (t + 1 < steps) {
            if (t) WaitFlag<HardEvent::MTE1_MTE2>(slot ^ 1);
            Panel<P>(x, w, aa, bb, t + 1, k, pitch, rows);
            SetFlag<HardEvent::MTE2_MTE1>(slot ^ 1);
        }
        WaitFlag<HardEvent::MTE2_MTE1>(slot);
        // P>=2 时，前一轮末片 B 装载已等待复用 A 槽的最后一次乘加。
        if (P == 1 && t >= 2) WaitFlag<HardEvent::M_MTE1>(slot);
        for (int r = 0; r < rows / 16; r++)
            LoadData(a[slot * packet + r * 2048], aa[slot * packet + r * 256],
                     LoadData2DParams{0, 8, static_cast<uint16_t>(rows / 16), 0, 0, false, false});
        for (int n = 0; n < P; n++) {
            const int j = t * P + n, s = j & 1;
            if (P > 1 && j >= 2) WaitFlag<HardEvent::M_MTE1>(s);
            LoadData(b[s * packet], bb[(slot * P + n) * packet],
                     LoadData2DParams{0, static_cast<uint8_t>(pitch < 0 && n == 2 ? 8 : 64), 1, 0, 0, false, false});
            if (n + 1 == P && t + 2 < steps) SetFlag<HardEvent::MTE1_MTE2>(slot);
            SetFlag<HardEvent::MTE1_M>(s);
            WaitFlag<HardEvent::MTE1_M>(s);
            Mmad(c[n * rows * 128], a[slot * packet], b[s * packet],
                 MmadParams{rows, static_cast<uint16_t>(pitch < 0 && n == 2 ? 16 : 128), 128, 0, false, t == 0});
            if (j + 2 < steps * P) SetFlag<HardEvent::M_MTE1>(s);
        }
    }
    Fence<HardEvent::M_FIX>();
    for (int n = 0; n < P; n++) {
        const FixpipeParamsV220 cfg{static_cast<uint16_t>(pitch < 0 && n == 2 ? 8 : 128),
                                    rows,
                                    rows,
                                    static_cast<uint16_t>(pitch < 0 ? 264 : pitch * 128),
                                    false,
                                    QuantMode_t::NoQuant,
                                    0,
                                    1,
                                    0,
                                    0,
                                    0};
        Fixpipe<float, float, CFG_ROW_MAJOR>(out[n * 128], c[n * rows * 128], cfg);
    }
    PipeBarrier<PIPE_ALL>();
}

template <int P>
__aicore__ inline void PairPanel(GlobalTensor<bfloat16_t> x, GlobalTensor<bfloat16_t> w, LocalTensor<bfloat16_t> a,
                                 LocalTensor<bfloat16_t> b, int t, int k, int pitch, uint16_t rows)
{
    const Nd2NzParams cfg{1, rows, 256, 0, static_cast<uint16_t>(k), rows, 1, 0};
    DataCopy(a[(t & 1) * 2 * packet], x[t * 256], cfg);
    static_assert(P >= 1 && P <= 3);
    if (pitch == P)
        DataCopy(b[(t & 1) * 2 * P * packet], w[t * 2 * P * packet], 2 * P * packet);
    else
        DataCopy(b[(t & 1) * 4 * packet], w[t * 8 * packet], DataCopyParams{2, 2048, 2048, 0});
}

template <int P>
__aicore__ inline void PairTile(GlobalTensor<bfloat16_t> x, GlobalTensor<bfloat16_t> w, GlobalTensor<float> out, int k,
                                int pitch, uint16_t rows)
{
    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    auto aa = l1.Alloc<bfloat16_t, 4 * packet>();
    auto bb = l1.Alloc<bfloat16_t, 4 * P * packet>();
    auto a = l0a.Alloc<bfloat16_t, 2 * packet>();
    auto b = l0b.Alloc<bfloat16_t, 2 * packet>();
    auto c = l0c.Alloc<float, 32768>();
    const int steps = k / 128;
    PairPanel<P>(x, w, aa, bb, 0, k, pitch, rows);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    for (int t = 0; t < steps; t++) {
        const int slot = (t >> 1) & 1;
        if (!(t & 1) && t + 2 < steps) {
            if (t) WaitFlag<HardEvent::MTE1_MTE2>(slot ^ 1);
            PairPanel<P>(x, w, aa, bb, (t >> 1) + 1, k, pitch, rows);
            SetFlag<HardEvent::MTE2_MTE1>(slot ^ 1);
        }
        if (!(t & 1)) WaitFlag<HardEvent::MTE2_MTE1>(slot);
        // P>=2 时，前一轮末片 B 装载已等待复用 A 槽的最后一次乘加。
        if (P == 1 && t >= 2) WaitFlag<HardEvent::M_MTE1>(t & 1);
        for (int r = 0; r < rows / 16; r++)
            LoadData(a[(t & 1) * packet + r * 2048], aa[slot * 2 * packet + (t & 1) * rows * 128 + r * 256],
                     LoadData2DParams{0, 8, static_cast<uint16_t>(rows / 16), 0, 0, false, false});
        for (int n = 0; n < P; n++) {
            const int j = t * P + n, s = j & 1;
            if (P > 1 && j >= 2) WaitFlag<HardEvent::M_MTE1>(s);
            LoadData(b[s * packet], bb[(slot * 2 * P + (t & 1) * P + n) * packet],
                     LoadData2DParams{0, static_cast<uint8_t>(pitch < 0 && n == 2 ? 8 : 64), 1, 0, 0, false, false});
            if (n + 1 == P && (t & 1) && t + 3 < steps) SetFlag<HardEvent::MTE1_MTE2>(slot);
            SetFlag<HardEvent::MTE1_M>(s);
            WaitFlag<HardEvent::MTE1_M>(s);
            Mmad(c[n * rows * 128], a[(t & 1) * packet], b[s * packet],
                 MmadParams{rows, static_cast<uint16_t>(pitch < 0 && n == 2 ? 16 : 128), 128, 0, false, t == 0});
            if (j + 2 < steps * P) SetFlag<HardEvent::M_MTE1>(s);
        }
    }
    Fence<HardEvent::M_FIX>();
    for (int n = 0; n < P; n++) {
        const FixpipeParamsV220 cfg{static_cast<uint16_t>(pitch < 0 && n == 2 ? 8 : 128),
                                    rows,
                                    rows,
                                    static_cast<uint16_t>(pitch < 0 ? 264 : pitch * 128),
                                    false,
                                    QuantMode_t::NoQuant,
                                    0,
                                    1,
                                    0,
                                    0,
                                    0};
        Fixpipe<float, float, CFG_ROW_MAJOR>(out[n * 128], c[n * rows * 128], cfg);
    }
    // MTE2 与 MTE1 的末次读取均先于末次 M。复用 A、B 前仍需等待末次 M。
    Fence<HardEvent::MTE1_MTE2>();
    Fence<HardEvent::M_MTE1>();
    Fence<HardEvent::FIX_M>();
}

template <int P>
__aicore__ inline void ShortPanel(GlobalTensor<bfloat16_t> x, GlobalTensor<bfloat16_t> w, LocalTensor<bfloat16_t> a,
                                  LocalTensor<bfloat16_t> b, int t, int k, int pitch, uint16_t rows)
{
    const Nd2NzParams cfg{1, rows, 512, 0, static_cast<uint16_t>(k), rows, 1, 0};
    DataCopy(a[(t & 1) * 2 * packet], x[t * 512], cfg);
    DataCopy(b[(t & 1) * 4 * packet], w[t * 512], Nd2NzParams{1, 128, 512, 0, static_cast<uint16_t>(k), 128, 1, 0});
}

template <int P>
__aicore__ inline void ShortTile(GlobalTensor<bfloat16_t> x, GlobalTensor<bfloat16_t> w, GlobalTensor<float> out, int k,
                                 int pitch, uint16_t rows)
{
    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    auto aa = l1.Alloc<bfloat16_t, 4 * packet>();
    auto bb = l1.Alloc<bfloat16_t, 8 * P * packet>();
    auto a = l0a.Alloc<bfloat16_t, 2 * packet>();
    auto b = l0b.Alloc<bfloat16_t, 2 * packet>();
    auto c = l0c.Alloc<float, 32768>();
    const int steps = k / 128;
    ShortPanel<P>(x, w, aa, bb, 0, k, pitch, rows);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    for (int t = 0; t < steps; t++) {
        const int slot = (t >> 2) & 1;
        if (!(t & 3) && t + 4 < steps) {
            if (t) WaitFlag<HardEvent::MTE1_MTE2>(slot ^ 1);
            ShortPanel<P>(x, w, aa, bb, (t >> 2) + 1, k, pitch, rows);
            SetFlag<HardEvent::MTE2_MTE1>(slot ^ 1);
        }
        if (!(t & 3)) WaitFlag<HardEvent::MTE2_MTE1>(slot);
        // P>=2 时，前一轮末片 B 装载已等待复用 A 槽的最后一次乘加。
        if (P == 1 && t >= 2) WaitFlag<HardEvent::M_MTE1>(t & 1);
        for (int r = 0; r < rows / 16; r++)
            LoadData(a[(t & 1) * packet + r * 2048], aa[slot * 2 * packet + (t & 3) * rows * 128 + r * 256],
                     LoadData2DParams{0, 8, static_cast<uint16_t>(rows / 16), 0, 0, false, false});
        for (int n = 0; n < P; n++) {
            const int j = t * P + n, s = j & 1;
            if (P > 1 && j >= 2) WaitFlag<HardEvent::M_MTE1>(s);
            LoadData(b[s * packet], bb[(slot * 4 * P + (t & 3) * P + n) * packet],
                     LoadData2DParams{0, static_cast<uint8_t>(pitch < 0 && n == 2 ? 8 : 64), 1, 0, 0, false, false});
            if (n + 1 == P && (t & 3) == 3 && t + 5 < steps) SetFlag<HardEvent::MTE1_MTE2>(slot);
            SetFlag<HardEvent::MTE1_M>(s);
            WaitFlag<HardEvent::MTE1_M>(s);
            Mmad(c[n * rows * 128], a[(t & 1) * packet], b[s * packet],
                 MmadParams{rows, static_cast<uint16_t>(pitch < 0 && n == 2 ? 16 : 128), 128, 0, false, t == 0});
            if (j + 2 < steps * P) SetFlag<HardEvent::M_MTE1>(s);
        }
    }
    Fence<HardEvent::M_FIX>();
    for (int n = 0; n < P; n++) {
        const FixpipeParamsV220 cfg{static_cast<uint16_t>(pitch < 0 && n == 2 ? 8 : 128),
                                    rows,
                                    rows,
                                    static_cast<uint16_t>(pitch < 0 ? 264 : pitch * 128),
                                    false,
                                    QuantMode_t::NoQuant,
                                    0,
                                    1,
                                    0,
                                    0,
                                    0};
        Fixpipe<float, float, CFG_ROW_MAJOR>(out[n * 128], c[n * rows * 128], cfg);
    }
    // MTE2 与 MTE1 的末次读取均先于末次 M。复用 A、B 前仍需等待末次 M。
    Fence<HardEvent::MTE1_MTE2>();
    Fence<HardEvent::M_MTE1>();
    Fence<HardEvent::FIX_M>();
}

__aicore__ inline void RunFull(const Plan& p, __gm__ bfloat16_t* x, __gm__ bfloat16_t* w, __gm__ float* out)
{
    GlobalTensor<bfloat16_t> gx, gw, packed;
    GlobalTensor<float> gm;
    gx.SetGlobalBuffer(x);
    gw.SetGlobalBuffer(w);
    gm.SetGlobalBuffer(out);
    packed.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out + 2 * p.cores * RowsFor(p.n, p.k, p.m) * p.n));
    if ((p.n >= 256 && p.n <= 384) || (p.n == 512 && p.k % 512 == 0)) gx.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    if (!Direct128(p.m, p.n, p.k)) Pack(p, gw, packed);
    int core = GetBlockIdx(), seq = 0;
    const int tile = RowsFor(p.n, p.k, p.m), end = Begin(p, core + 1);
    if (tile == 256 && p.n == 128) {
        gx.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        LocalMemAllocator<Hardware::L1> l1;
        LocalMemAllocator<Hardware::L0A> l0a;
        LocalMemAllocator<Hardware::L0B> l0b;
        LocalMemAllocator<Hardware::L0C> l0c;
        auto aa = l1.Alloc<bfloat16_t, 12 * packet>();
        auto bb = l1.Alloc<bfloat16_t, 4 * packet>();
        auto a = l0a.Alloc<bfloat16_t, 2 * packet>();
        auto b = l0b.Alloc<bfloat16_t, 2 * packet>();
        auto c = l0c.Alloc<float, 2 * packet>();
        const int base = Begin(p, core), span = end - base, count = (span + 255) / 256, steps = p.k / 128;
        const uint16_t first = ChunkRows(span, 0);
        DataCopy(aa, gx[static_cast<int64_t>(base) * p.k],
                 Nd2NzParams{1, first, 256, 0, static_cast<uint16_t>(p.k), first, 1, 0});
        SetFlag<HardEvent::MTE2_MTE1>(2);
        DataCopy(aa[4 * packet], gx[static_cast<int64_t>(base) * p.k + 256],
                 Nd2NzParams{1, first, 256, 0, static_cast<uint16_t>(p.k), first, 1, 0});
        SetFlag<HardEvent::MTE2_MTE1>(3);
        DataCopy(bb, packed, 2 * packet);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        int row = base;
        for (int h = 0; h < count; h++) {
            const uint16_t rows = ChunkRows(span, h);
            const bool more = h + 1 < count;
            if (h >= 2) CrossCoreWaitFlag<2>(kRelease + (h & 1));
            auto dst = gm[(2 * core + (h & 1)) * 256 * 128];
            for (int t = 0; t < steps; t++) {
                const int slot = (t >> 1) & 1;
                const int panel = (h * steps + t) >> 1, panels = (count * steps) >> 1;
                const int aslot = panel % 3, ax = (panel + 2) % 3;
                if (!(t & 1) && panel + 2 < panels) {
                    const bool next = t + 4 >= steps;
                    const uint16_t nr = next ? ChunkRows(span, h + 1) : rows;
                    const int ks = (t + 4 - (next ? steps : 0)) >> 1;
                    if (panel) WaitFlag<HardEvent::MTE1_MTE2>(2 + ax);
                    DataCopy(aa[ax * 4 * packet], gx[static_cast<int64_t>(next ? row + rows : row) * p.k + ks * 256],
                             Nd2NzParams{1, nr, 256, 0, static_cast<uint16_t>(p.k), nr, 1, 0});
                    SetFlag<HardEvent::MTE2_MTE1>(2 + ax);
                }
                if (!(t & 1) && panel + 1 < panels) {
                    const int ks = t + 2 == steps ? 0 : (t >> 1) + 1;
                    if (panel) WaitFlag<HardEvent::MTE1_MTE2>(slot ^ 1);
                    DataCopy(bb[(slot ^ 1) * 2 * packet], packed[ks * 2 * packet], 2 * packet);
                    SetFlag<HardEvent::MTE2_MTE1>(slot ^ 1);
                }
                if (!(t & 1)) WaitFlag<HardEvent::MTE2_MTE1>(2 + aslot);
                for (int s = 0; s < 2; s++) {
                    if (t || h) WaitFlag<HardEvent::M_MTE1>(s);
                    const uint16_t halfRows = s ? rows - 128 : 128;
                    for (int r = 0; r < halfRows / 16; r++)
                        LoadData(a[s * packet + r * 2048],
                                 aa[aslot * 4 * packet + (t & 1) * rows * 128 + (s * 8 + r) * 256],
                                 LoadData2DParams{0, 8, static_cast<uint16_t>(rows / 16), 0, 0, false, false});
                    if (!s) {
                        if (!(t & 1)) WaitFlag<HardEvent::MTE2_MTE1>(slot);
                        LoadData(b[(t & 1) * packet], bb[(slot * 2 + (t & 1)) * packet],
                                 LoadData2DParams{0, 64, 1, 0, 0, false, false});
                    }
                    if ((t & 1) && panel + 2 + s < panels) SetFlag<HardEvent::MTE1_MTE2>(s ? aslot + 2 : slot);
                    SetFlag<HardEvent::MTE1_M>(s);
                    WaitFlag<HardEvent::MTE1_M>(s);
                    if (!t && h) WaitFlag<HardEvent::FIX_M>(s);
                    Mmad(c[s * packet], a[s * packet], b[(t & 1) * packet],
                         MmadParams{halfRows, 128, 128, 0, false, t == 0});
                    if (t + 1 < steps || more) SetFlag<HardEvent::M_MTE1>(s);
                    if (t + 1 == steps) {
                        Fence<HardEvent::M_FIX>();
                        const FixpipeParamsV220 cfg{128, halfRows, halfRows, 128, false, QuantMode_t::NoQuant,
                                                    0,   1,        0,        0,   0};
                        Fixpipe<float, float, CFG_ROW_MAJOR>(dst[s * packet], c[s * packet], cfg);
                        if (more) SetFlag<HardEvent::FIX_M>(s);
                    }
                }
            }
            CrossCoreSetFlag<2, PIPE_FIX>(kReady + (h & 1));
            row += rows;
        }
        for (int h = count - 2; h < count; h++) CrossCoreWaitFlag<2>(kRelease + (h & 1));
        return;
    }

    if (p.n == 512 && p.k % 512 == 0) {
        LocalMemAllocator<Hardware::L1> l1;
        LocalMemAllocator<Hardware::L0A> l0a;
        LocalMemAllocator<Hardware::L0B> l0b;
        LocalMemAllocator<Hardware::L0C> l0c;
        auto aa = l1.Alloc<bfloat16_t, 8 * packet>();
        auto bb = l1.Alloc<bfloat16_t, 8 * packet>();
        auto a = l0a.Alloc<bfloat16_t, 2 * packet>();
        auto b = l0b.Alloc<bfloat16_t, 2 * packet>();
        auto c = l0c.Alloc<float, 32768>();
        int base = Begin(p, core);
        const int steps = p.k / 128;
        const int count = (end - base + 127) / 128;
        const uint16_t firstRows = Minimum(128, end - base);
        DataCopy(aa[4 * packet], gx[static_cast<int64_t>(base) * p.k],
                 Nd2NzParams{1, firstRows, 256, 0, static_cast<uint16_t>(p.k), firstRows, 1, 0});
        SetFlag<HardEvent::MTE2_MTE1>(2);
        DataCopy(bb, packed[(core & 1) * 2 * packet], DataCopyParams{2, 2048, 2048, 0});
        SetFlag<HardEvent::MTE2_MTE1>(0);
        for (int h = 0; h < 2 * count; h++) {
            const int side = (h ^ core) & 1, s = (h / 2) & 1;
            const int i = base + (h / 2) * 128;
            const uint16_t rows = Minimum(128, end - i);
            const bool more = h + 1 < 2 * count;
            auto dst = gm[(2 * core + s) * 128 * 512 + side * 256];
            if (!(h & 1) && h >= 4) CrossCoreWaitFlag<2>(kRelease + s);
            for (int t = 0; t < steps; t++) {
                const int slot = (t >> 1) & 1;
                if (!(t & 1)) {
                    if (t + 2 < steps || more) {
                        const bool next = t + 2 == steps;
                        const int row = i + (next && (h & 1) ? 128 : 0);
                        const uint16_t future = Minimum(128, end - row);
                        const int ks = next ? 0 : t / 2 + 1;
                        if (t || h) WaitFlag<HardEvent::MTE1_MTE2>(2 + (slot ^ 1));
                        const int ax = (slot ^ 1) + (ks < 2 ? 2 : 0);
                        // 下一半面若属于同一行块，前两片仍在 L1。事件沿用双槽的顺序。
                        if (ks >= 2 || !((h + next) & 1))
                            DataCopy(aa[ax * 2 * packet], gx[static_cast<int64_t>(row) * p.k + ks * 256],
                                     Nd2NzParams{1, future, 256, 0, static_cast<uint16_t>(p.k), future, 1, 0});
                        SetFlag<HardEvent::MTE2_MTE1>(2 + (slot ^ 1));
                        if (t || h) WaitFlag<HardEvent::MTE1_MTE2>(slot ^ 1);
                        DataCopy(bb[(slot ^ 1) * 4 * packet], packed[(ks * 8 + (side ^ next) * 2) * packet],
                                 DataCopyParams{2, 2048, 2048, 0});
                        SetFlag<HardEvent::MTE2_MTE1>(slot ^ 1);
                    }
                    WaitFlag<HardEvent::MTE2_MTE1>(2 + slot);
                }
                for (int r = 0; r < rows / 16; r++)
                    LoadData(a[(t & 1) * packet + r * 2048],
                             aa[(slot + (t < 4 ? 2 : 0)) * 2 * packet + (t & 1) * rows * 128 + r * 256],
                             LoadData2DParams{0, 8, static_cast<uint16_t>(rows / 16), 0, 0, false, false});
                if (!(t & 1))
                    WaitFlag<HardEvent::MTE2_MTE1>(slot);
                else if (more || t + 3 < steps)
                    SetFlag<HardEvent::MTE1_MTE2>(2 + slot);
                for (int n = 0; n < 2; n++) {
                    if (t || h) WaitFlag<HardEvent::M_MTE1>(n);
                    LoadData(b[n * packet], bb[(slot * 4 + (t & 1) * 2 + n) * packet],
                             LoadData2DParams{0, 64, 1, 0, 0, false, false});
                    if (n && (t & 1) && (more || t + 3 < steps)) SetFlag<HardEvent::MTE1_MTE2>(slot);
                    SetFlag<HardEvent::MTE1_M>(n);
                    WaitFlag<HardEvent::MTE1_M>(n);
                    if (!t && h) WaitFlag<HardEvent::FIX_M>(n);
                    Mmad(c[n * packet], a[(t & 1) * packet], b[n * packet],
                         MmadParams{rows, 128, 128, 0, false, t == 0});
                    if (t + 1 < steps || more) SetFlag<HardEvent::M_MTE1>(n);
                    if (t + 1 == steps) {
                        Fence<HardEvent::M_FIX>();
                        const FixpipeParamsV220 cfg{128, rows, rows, 512, false, QuantMode_t::NoQuant, 0, 1, 0, 0, 0};
                        Fixpipe<float, float, CFG_ROW_MAJOR>(dst[n * 128], c[n * packet], cfg);
                        if (more) SetFlag<HardEvent::FIX_M>(n);
                    }
                }
            }
            if (h & 1) CrossCoreSetFlag<2, PIPE_FIX>(kReady + s);
        }
        for (int s = count > 2 ? count - 2 : 0; s < count; s++) CrossCoreWaitFlag<2>(kRelease + (s & 1));
        return;
    }
    if (p.n == 384 && p.k % 512 == 0) {
        LocalMemAllocator<Hardware::L1> l1;
        LocalMemAllocator<Hardware::L0A> l0a;
        LocalMemAllocator<Hardware::L0B> l0b;
        LocalMemAllocator<Hardware::L0C> l0c;
        auto aa = l1.Alloc<bfloat16_t, 4 * packet>();
        auto bb = l1.Alloc<bfloat16_t, 12 * packet>();
        auto a = l0a.Alloc<bfloat16_t, 2 * packet>();
        auto b = l0b.Alloc<bfloat16_t, 2 * packet>();
        auto c = l0c.Alloc<float, 32768>();
        int base = Begin(p, core);
        const int steps = p.k / 128;
        const int count = (end - base + 79) / 80;
        const uint16_t firstRows = Minimum(80, end - base);
        DataCopy(aa, gx[static_cast<int64_t>(base) * p.k],
                 Nd2NzParams{1, firstRows, 256, 0, static_cast<uint16_t>(p.k), firstRows, 1, 0});
        SetFlag<HardEvent::MTE2_MTE1>(2);
        DataCopy(bb, packed, 3 * packet);
        SetFlag<HardEvent::MTE2_MTE1>(4);
        DataCopy(bb[3 * packet], packed[3 * packet], 3 * packet);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        for (int h = 0; h < count; h++) {
            const int s = h & 1;
            const int i = base + h * 80;
            const uint16_t rows = Minimum(80, end - i);
            const bool more = h + 1 < count;
            auto dst = gm[(2 * core + s) * 80 * 384];
            if (h >= 2) CrossCoreWaitFlag<2>(kRelease + s);
            for (int t = 0; t < steps; t++) {
                const int slot = (t >> 1) & 1;
                if (!(t & 1)) {
                    if (t + 2 < steps || more) {
                        const bool next = t + 2 == steps;
                        const int row = i + (next ? 80 : 0);
                        const uint16_t future = Minimum(80, end - row);
                        const int ks = next ? 0 : t / 2 + 1;
                        if (t || h) WaitFlag<HardEvent::MTE1_MTE2>(2 + (slot ^ 1));
                        DataCopy(aa[(slot ^ 1) * 2 * packet], gx[static_cast<int64_t>(row) * p.k + ks * 256],
                                 Nd2NzParams{1, future, 256, 0, static_cast<uint16_t>(p.k), future, 1, 0});
                        SetFlag<HardEvent::MTE2_MTE1>(2 + (slot ^ 1));
                        if (t || h) WaitFlag<HardEvent::MTE1_MTE2>(4 + (slot ^ 1));
                        DataCopy(bb[(slot ^ 1) * 6 * packet], packed[ks * 6 * packet], 3 * packet);
                        SetFlag<HardEvent::MTE2_MTE1>(4 + (slot ^ 1));
                        if (t || h) WaitFlag<HardEvent::MTE1_MTE2>(slot ^ 1);
                        DataCopy(bb[((slot ^ 1) * 6 + 3) * packet], packed[(ks * 6 + 3) * packet], 3 * packet);
                        SetFlag<HardEvent::MTE2_MTE1>(slot ^ 1);
                    }
                    WaitFlag<HardEvent::MTE2_MTE1>(2 + slot);
                }
                for (int r = 0; r < rows / 16; r++)
                    LoadData(a[(t & 1) * packet + r * 2048], aa[slot * 2 * packet + (t & 1) * rows * 128 + r * 256],
                             LoadData2DParams{0, 8, static_cast<uint16_t>(rows / 16), 0, 0, false, false});
                WaitFlag<HardEvent::MTE2_MTE1>((t & 1) ? slot : 4 + slot);
                if ((t & 1) && (more || t + 3 < steps)) SetFlag<HardEvent::MTE1_MTE2>(2 + slot);
                for (int n = 0; n < 3; n++) {
                    const int u = (t * 3 + n) & 1;
                    if (t || h || n >= 2) WaitFlag<HardEvent::M_MTE1>(u);
                    LoadData(b[u * packet], bb[(slot * 6 + (t & 1) * 3 + n) * packet],
                             LoadData2DParams{0, 64, 1, 0, 0, false, false});
                    if (n == 2 && (more || t + 4 < steps)) SetFlag<HardEvent::MTE1_MTE2>((t & 1) ? slot : 4 + slot);
                    SetFlag<HardEvent::MTE1_M>(u);
                    WaitFlag<HardEvent::MTE1_M>(u);
                    if (!t && h) WaitFlag<HardEvent::FIX_M>(n);
                    Mmad(c[n * 80 * 128], a[(t & 1) * packet], b[u * packet],
                         MmadParams{rows, 128, 128, 0, false, t == 0});
                    if (t + 1 < steps || more || n + 2 < 3) SetFlag<HardEvent::M_MTE1>(u);
                    if (t + 1 == steps) {
                        Fence<HardEvent::M_FIX>();
                        const FixpipeParamsV220 cfg{128, rows, rows, 384, false, QuantMode_t::NoQuant, 0, 1, 0, 0, 0};
                        Fixpipe<float, float, CFG_ROW_MAJOR>(dst[n * 128], c[n * 80 * 128], cfg);
                        if (more) SetFlag<HardEvent::FIX_M>(n);
                    }
                }
            }
            CrossCoreSetFlag<2, PIPE_FIX>(kReady + s);
        }
        for (int s = count > 2 ? count - 2 : 0; s < count; s++) CrossCoreWaitFlag<2>(kRelease + (s & 1));
        return;
    }
    if (p.n == 256 && p.k % 512 == 0) {
        LocalMemAllocator<Hardware::L1> l1;
        LocalMemAllocator<Hardware::L0A> l0a;
        LocalMemAllocator<Hardware::L0B> l0b;
        LocalMemAllocator<Hardware::L0C> l0c;
        auto aa = l1.Alloc<bfloat16_t, 4 * packet>();
        auto bb = l1.Alloc<bfloat16_t, 8 * packet>();
        auto a = l0a.Alloc<bfloat16_t, 2 * packet>();
        auto b = l0b.Alloc<bfloat16_t, 2 * packet>();
        auto c = l0c.Alloc<float, 32768>();
        int base = Begin(p, core);
        const int steps = p.k / 128;
        const int count = (end - base + 127) / 128;
        PairPanel<2>(gx[static_cast<int64_t>(base) * p.k], packed, aa, bb, 0, p.k, 2, Minimum(128, end - base));
        SetFlag<HardEvent::MTE2_MTE1>(0);
        for (int h = 0; h < count; h++) {
            const int s = h & 1;
            const int i = base + h * 128;
            const uint16_t rows = Minimum(128, end - i);
            const bool more = h + 1 < count;
            auto dst = gm[(2 * core + s) * 128 * 256];
            if (h >= 2) CrossCoreWaitFlag<2>(kRelease + s);
            for (int t = 0; t < steps; t++) {
                const int slot = (t >> 1) & 1;
                if (!(t & 1)) {
                    if (t + 2 < steps || more) {
                        if (t || h) WaitFlag<HardEvent::MTE1_MTE2>(slot ^ 1);
                        const bool next = t + 2 == steps;
                        const int row = i + (next ? 128 : 0);
                        PairPanel<2>(gx[static_cast<int64_t>(row) * p.k], packed, aa, bb, next ? 0 : t / 2 + 1, p.k, 2,
                                     Minimum(128, end - row));
                        SetFlag<HardEvent::MTE2_MTE1>(slot ^ 1);
                    }
                    WaitFlag<HardEvent::MTE2_MTE1>(slot);
                }
                for (int r = 0; r < rows / 16; r++)
                    LoadData(a[(t & 1) * packet + r * 2048], aa[slot * 2 * packet + (t & 1) * rows * 128 + r * 256],
                             LoadData2DParams{0, 8, static_cast<uint16_t>(rows / 16), 0, 0, false, false});
                for (int n = 0; n < 2; n++) {
                    const int u = (t * 2 + n) & 1;
                    if (t || h || n >= 2) WaitFlag<HardEvent::M_MTE1>(u);
                    LoadData(b[u * packet], bb[(slot * 4 + (t & 1) * 2 + n) * packet],
                             LoadData2DParams{0, 64, 1, 0, 0, false, false});
                    if (n == 1 && (t & 1) && (more || t + 3 < steps)) SetFlag<HardEvent::MTE1_MTE2>(slot);
                    SetFlag<HardEvent::MTE1_M>(u);
                    WaitFlag<HardEvent::MTE1_M>(u);
                    if (!t && h) WaitFlag<HardEvent::FIX_M>(n);
                    Mmad(c[n * 128 * 128], a[(t & 1) * packet], b[u * packet],
                         MmadParams{rows, 128, 128, 0, false, t == 0});
                    if (t + 1 < steps || more || n + 2 < 2) SetFlag<HardEvent::M_MTE1>(u);
                    if (t + 1 == steps) {
                        Fence<HardEvent::M_FIX>();
                        const FixpipeParamsV220 cfg{128, rows, rows, 256, false, QuantMode_t::NoQuant, 0, 1, 0, 0, 0};
                        Fixpipe<float, float, CFG_ROW_MAJOR>(dst[n * 128], c[n * 128 * 128], cfg);
                        if (more) SetFlag<HardEvent::FIX_M>(n);
                    }
                }
            }
            CrossCoreSetFlag<2, PIPE_FIX>(kReady + s);
        }
        for (int s = count > 2 ? count - 2 : 0; s < count; s++) CrossCoreWaitFlag<2>(kRelease + (s & 1));
        return;
    }
    for (int i = Begin(p, core); i < end; i += tile, seq++) {
        const uint16_t rows = Minimum(tile, end - i);
        int s = seq & 1;
        if (seq >= 2) CrossCoreWaitFlag<2>(kRelease + s);
        auto dst = gm[(2 * core + s) * tile * p.n];
        auto src = gx[static_cast<int64_t>(i) * p.k];
        int pitch = p.n == 264 ? -3 : p.n / 128;
        if (Direct128(p.m, p.n, p.k))
            ShortTile<1>(src, gw, dst, p.k, pitch, rows);
        else if (p.n == 512 && p.k <= 4096 && p.k % 256 != 0)
            Tile<4>(src, packed, dst, p.k, pitch, rows);
        else if (p.n == 512 && p.k % 256 == 0) {
            const int side = core & 1;
            PairTile<2>(src, packed[side * 2 * packet], dst[side * 256], p.k, pitch, rows);
            PairTile<2>(src, packed[(side ^ 1) * 2 * packet], dst[(side ^ 1) * 256], p.k, pitch, rows);
        } else if (p.n == 512) {
            Tile<2>(src, packed, dst, p.k, pitch, rows);
            Tile<2>(src, packed[2 * packet], dst[256], p.k, pitch, rows);
        } else if (p.n == 128 && p.k % 256 == 0)
            PairTile<1>(src, packed, dst, p.k, pitch, rows);
        else if (p.n == 128)
            Tile<1>(src, packed, dst, p.k, pitch, rows);
        else if (p.n == 384 && p.k % 256 == 0)
            PairTile<3>(src, packed, dst, p.k, pitch, rows);
        else if (p.n == 256 && p.k % 256 == 0)
            PairTile<2>(src, packed, dst, p.k, pitch, rows);
        else if (p.n == 384 || p.n == 264)
            Tile<3>(src, packed, dst, p.k, pitch, rows);
        else
            Tile<2>(src, packed, dst, p.k, pitch, rows);
        CrossCoreSetFlag<2, PIPE_FIX>(kReady + s);
    }
    for (int s = seq > 2 ? seq - 2 : 0; s < seq; s++) CrossCoreWaitFlag<2>(kRelease + (s & 1));
}

__aicore__ inline void RunCube(const Plan& plan, __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, __gm__ float* logits,
                               __gm__ uint8_t* systemWorkspace)
{
    using A = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
    using B = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
    using C = MatmulType<TPosition::GM, CubeFormat::ND, float>;

    TPipe pipe;
    Matmul<A, B, C> mm;
    auto tiling = plan.matmul;
    REGIST_MATMUL_OBJ(&pipe, systemWorkspace, mm, &tiling);
    GlobalTensor<bfloat16_t> xGm;
    GlobalTensor<bfloat16_t> weightGm;
    GlobalTensor<float> logitsGm;
    xGm.SetGlobalBuffer(x, static_cast<int64_t>(plan.m) * plan.k);
    weightGm.SetGlobalBuffer(weight, static_cast<int64_t>(plan.n) * plan.k);
    logitsGm.SetGlobalBuffer(logits);
    const int32_t cube = GetBlockIdx();
    const int32_t kRows =
        FullDomain(plan) ? RowsFor(plan.n, plan.k, plan.m) : (plan.m >= 4096 && plan.n >= 256 ? 128 : 64);
    const int32_t jobs = (plan.m + kRows - 1) / kRows;

    int32_t sequence = 0;
    for (int32_t job = cube; job < jobs; job += plan.cores, ++sequence) {
        const int32_t slot = sequence & 1;
        if (sequence >= 2) {
            CrossCoreWaitFlag<2>(kRelease + slot);
        }
        const int32_t row = job * kRows;
        const int32_t size = Minimum(kRows, plan.m - row);
        const int64_t offset = (2 * cube + slot) * kRows * plan.n;

        mm.SetOrgShape(tiling.M, plan.n, plan.k);
        mm.SetTensorA(xGm[static_cast<int64_t>(row) * plan.k]);
        mm.SetTensorB(weightGm, true);
        mm.SetTail(size, plan.n, plan.k);
        mm.IterateAll(logitsGm[offset]);
        mm.End();
        CrossCoreSetFlag<2, PIPE_FIX>(kReady + slot);
    }
    for (int32_t i = sequence > 2 ? sequence - 2 : 0; i < sequence; ++i) {
        CrossCoreWaitFlag<2>(kRelease + (i & 1));
    }
}

// 每行 6 个有效专家扩展到 8 个槽。所有 Gather 偏移均以字节为单位。
__aicore__ inline void BuildOffsets(LocalTensor<uint32_t> offsets, LocalTensor<int32_t> scratch, int pitch, int rank)
{
    auto out = offsets.ReinterpretCast<int32_t>();
    // [0,192) 为槽号、行偏移和副本偏移，[192,336) 为权重及 int64 索引压缩表。
    // [336,448) 分别供转置和归并结果取索引使用。临时区使用 640 个 int32。
    auto lane = scratch;
    auto row = scratch[96];
    auto col = scratch[160];
    auto tmp = scratch[224];
    auto factor = scratch[288];
    auto index = scratch[352];
    auto parity = scratch[448];
    auto wide = scratch[544];
    CreateVecIndex(lane, int32_t{0}, 96);
    Duplicate(factor, int32_t{pitch * 4}, 64);
    PipeBarrier<PIPE_V>();
    ShiftRight(row, lane, int32_t{3}, 64);
    // 0 <= j < 48 时，floor(j / 6) == (171 * j) >> 10。
    Duplicate(tmp, int32_t{171}, 48);
    ShiftRight(index, lane, int32_t{1}, 96);
    PipeBarrier<PIPE_V>();
    ShiftLeft(col, row, int32_t{3}, 64);
    Mul(out[64], row, factor, 64);
    Mul(tmp, lane, tmp, 48);
    ShiftLeft(parity, lane, int32_t{31}, 96);
    PipeBarrier<PIPE_V>();
    Sub(col, lane, col, 64);
    ShiftRight(tmp, tmp, int32_t{10}, 48);
    // 算术右移先生成 0 或 -256。
    ShiftRight(parity, parity, int32_t{23}, 96);
    ShiftLeft(index, index, int32_t{2}, 96);
    PipeBarrier<PIPE_V>();
    ShiftLeft(tmp, tmp, int32_t{1}, 48);
    ShiftLeft(out[336], col, int32_t{3}, 48);
    ShiftLeft(out[384], col, int32_t{3}, 64);
    Adds(factor, row, int32_t{rank & 1}, 64);
    PipeBarrier<PIPE_V>();
    Add(tmp, tmp, lane, 48);
    Add(out[336], out[336], row, 48);
    ShiftLeft(factor, factor, int32_t{31}, 64);
    PipeBarrier<PIPE_V>();
    ShiftLeft(out[192], tmp, int32_t{2}, 48);
    ShiftLeft(out[336], out[336], int32_t{2}, 48);
    ShiftRight(factor, factor, int32_t{31}, 64);
    Duplicate(tmp, int32_t{-pitch * 4}, 64);
    PipeBarrier<PIPE_V>();
    Mul(out[128], factor, tmp, 64);
    Gather(wide, out[192], index.ReinterpretCast<uint32_t>(), 0, 96);
    Duplicate(factor, int32_t{pitch == 128 ? 256 : pitch / 2}, 64);
    uint64_t pad[2] = {0xc0c0c0c0c0c0c0c0ULL, 0};
    Duplicate(col, int32_t{0}, pad, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    Sub(out[240], wide, parity, 96);
    Mul(tmp, row, factor, 64);
    ShiftLeft(out, row, int32_t{3}, 64);
    PipeBarrier<PIPE_V>();
    Add(out[384], out[384], tmp, 64);
    Add(out, out, col, 64);
    PipeBarrier<PIPE_V>();
    Adds(out[384], out[384], int32_t{4}, 64);
    ShiftLeft(out, out, int32_t{2}, 64);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void RunVector(const Plan& plan, __gm__ float* logits, __gm__ const float* bias,
                                 __gm__ const uint8_t* rowMask, __gm__ const int32_t* physical,
                                 __gm__ const uint8_t* count, __gm__ int64_t* ids, __gm__ float* weights, Extra e)
{
    TPipe pipe;
    TBuf<TPosition::VECIN> inputBuffer;
    TBuf<TPosition::VECCALC> scoreBuffer, workBuffer, maskBuffer;
    TBuf<TPosition::VECOUT> idsBuffer, weightsBuffer, logicalBuffer, rngBuffer;
    const int32_t pitch = plan.n == 264 ? 384 : (plan.n + 63) / 64 * 64;
    const int32_t rowBatch =
        plan.selectBytes && bias && physical && !rowMask && !e.image && !e.fixed && !e.random && !e.logical ? 8 : 2;
    const int32_t pairWidth = rowBatch * pitch;
    pipe.InitBuffer(inputBuffer, pairWidth * sizeof(float));
    pipe.InitBuffer(scoreBuffer, pairWidth * sizeof(float));
    pipe.InitBuffer(workBuffer, 6 * pairWidth * sizeof(float));
    pipe.InitBuffer(maskBuffer, 1024);
    pipe.InitBuffer(idsBuffer, 2 * kTop * sizeof(int64_t));
    pipe.InitBuffer(weightsBuffer, 256);
    pipe.InitBuffer(logicalBuffer, 512);
    pipe.InitBuffer(rngBuffer, 256);

    bool fast = plan.selectBytes && bias && physical && !rowMask && !e.image && !e.fixed && !e.random && !e.logical;
    constexpr int rankPad = 8;
    TBuf<TPosition::VECCALC> selectBuffer, sortedValueBuffer, sortedIdBuffer, biasBuffer;
    LocalTensor<uint8_t> selectTmp;
    LocalTensor<float> sortedValues;
    LocalTensor<float> biasUb;
    LocalTensor<int32_t> sortedIds;
    TBuf<TPosition::VECIN> tableBuffer;
    LocalTensor<int32_t> table;
    if (fast && plan.cacheBytes) {
        pipe.InitBuffer(tableBuffer, pitch * 4);
        table = tableBuffer.Get<int32_t>();
        GlobalTensor<int32_t> countsGm, mapGm;
        countsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(const_cast<__gm__ uint8_t*>(count)));
        mapGm.SetGlobalBuffer(const_cast<__gm__ int32_t*>(physical));
        if (plan.n == 264) {
            Duplicate(table[264], int32_t{1}, 120);
            auto ghost = workBuffer.Get<int32_t>()[3 * pitch + 264 * plan.mapWidth];
            Duplicate(ghost, int32_t{0}, 120 * plan.mapWidth);
            Fence<HardEvent::V_MTE2>();
        }
        DataCopy(table, countsGm, plan.n);
        DataCopy(workBuffer.Get<int32_t>()[3 * pitch], mapGm, plan.mapWidth * plan.n);
        Fence<HardEvent::MTE2_S>();
    }
    if (fast) {
        pipe.InitBuffer(selectBuffer, plan.selectBytes);
        pipe.InitBuffer(sortedValueBuffer, rowBatch * rankPad * sizeof(float));
        pipe.InitBuffer(sortedIdBuffer, rowBatch * rankPad * sizeof(int32_t));
        selectTmp = selectBuffer.Get<uint8_t>();
        sortedValues = sortedValueBuffer.Get<float>();
        sortedIds = sortedIdBuffer.Get<int32_t>();
        if (bias != nullptr) {
            pipe.InitBuffer(biasBuffer, pitch * sizeof(float));
            biasUb = biasBuffer.Get<float>();
            GlobalTensor<float> biasGm;
            biasGm.SetGlobalBuffer(const_cast<__gm__ float*>(bias));
            const DataCopyExtParams biasCopy{1, static_cast<uint32_t>(plan.n * sizeof(float)), 0, 0, 0};
            const DataCopyPadExtParams<float> padding{false, 0, 0, 0.0f};
            Duplicate(biasUb, plan.n == 264 ? -__builtin_inff() : 0.0f, pitch);
            Fence<HardEvent::V_MTE2>();
            DataCopyPad(biasUb, biasGm, biasCopy, padding);
            Fence<HardEvent::MTE2_V>();
            Fence<HardEvent::MTE2_S>();
            auto bits = biasUb.ReinterpretCast<uint32_t>();
            for (int j = 0; j < 6; j++) {
                const uint32_t v = bits.GetValue(j);
                if (v == 0xff800000u || (v & 0x7fffffffu) > 0x7f800000u) fast = false;
            }
        }
    }
    // 当所有专家都有一个或两个副本时，23333 为奇数，选列只依赖行号与 rank 的奇偶。
    TBuf<TPosition::VECCALC> lutBuffer;
    LocalTensor<int32_t> lookup;
    LocalTensor<uint32_t> offsets;
    bool twoCopies = fast && plan.cacheBytes && (pitch == plan.n || plan.n == 264);
    if (twoCopies) {
        pipe.InitBuffer(lutBuffer, (2 * pitch + 448) * 4);
        lookup = lutBuffer.Get<int32_t>();
        offsets = lookup[2 * pitch].ReinterpretCast<uint32_t>();
        // 整数转换后，只有副本数 1 和 2 距 1.5 不超过半个单位。
        auto tmp = workBuffer.Get<float>();
        auto check = maskBuffer.Get<uint8_t>();
        auto even = tmp[pitch].ReinterpretCast<int32_t>();
        auto odd = even[pitch];
        Fence<HardEvent::MTE2_V>();
        Cast(tmp, table, RoundMode::CAST_NONE, pitch);
        CreateVecIndex(even, int32_t{0}, pitch);
        Duplicate(odd, static_cast<int32_t>(4 * plan.mapWidth), pitch);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, -1.5f, pitch);
        Mul(even, even, odd, pitch);
        PipeBarrier<PIPE_V>();
        Abs(tmp, tmp, pitch);
        Adds(odd, table, int32_t{-1}, pitch);
        PipeBarrier<PIPE_V>();
        Compares(check, tmp, 0.5f, CMPMODE::LE, pitch);
        ShiftLeft(odd, odd, int32_t{2}, pitch);
        PipeBarrier<PIPE_V>();
        Add(odd, odd, even, pitch);
        Fence<HardEvent::V_S>();
        for (int j = 0; j < pitch / 64; j++) {
            if (check.ReinterpretCast<uint64_t>().GetValue(j) != ~0ULL) twoCopies = false;
        }
        if (twoCopies) {
            Gather(lookup, tmp[3 * pitch].ReinterpretCast<int32_t>(), even.ReinterpretCast<uint32_t>(), 0, pitch);
            Gather(lookup[pitch], tmp[3 * pitch].ReinterpretCast<int32_t>(), odd.ReinterpretCast<uint32_t>(), 0, pitch);
            PipeBarrier<PIPE_V>();
            BuildOffsets(offsets, tmp.ReinterpretCast<int32_t>(), pitch, plan.rank & 1);
        }
    }
    if (twoCopies && pitch % 128 == 0) {
        auto persistent = workBuffer.Get<int32_t>()[5 * pairWidth];
        CreateVecIndex(persistent, int32_t{0}, pitch);
        PipeBarrier<PIPE_V>();
        for (int line = 1; line < 8; line++) DataCopy(persistent[line * pitch], persistent, pitch);
        PipeBarrier<PIPE_V>();
    }
    auto inputUb = inputBuffer.Get<float>();
    auto scoreUb = scoreBuffer.Get<float>();
    auto workUb = workBuffer.Get<float>();
    auto maskUb = maskBuffer.Get<uint8_t>();
    TBuf<TPosition::VECCALC> validBuffer;
    LocalTensor<uint16_t> validMask;
    bool cleanBias = twoCopies;
    if (twoCopies) {
        pipe.InitBuffer(validBuffer, 512);
        validMask = validBuffer.Get<uint16_t>();
        Duplicate(validMask, uint16_t{65535}, pairWidth / 16);
        Compare(maskUb, biasUb, biasUb, CMPMODE::EQ, pitch);
        Fence<HardEvent::V_S>();
        for (int word = 0; word < pitch / 64; word++) {
            if (maskUb.ReinterpretCast<uint64_t>().GetValue(word) != ~0ULL) cleanBias = false;
        }
    }
    auto idsUb = idsBuffer.Get<int64_t>();
    int width = plan.t + plan.shared;
    auto logical = logicalBuffer.Get<int64_t>();
    auto weightsUb = weightsBuffer.Get<float>();

    GlobalTensor<float> logitsGm;
    GlobalTensor<int64_t> idsGm;
    GlobalTensor<float> weightsGm;
    logitsGm.SetGlobalBuffer(logits);
    idsGm.SetGlobalBuffer(ids);
    weightsGm.SetGlobalBuffer(weights);

    const int32_t vector = GetBlockIdx();
    const int32_t cube = vector / 2;
    const int32_t sub = vector & 1;
    const int32_t kRows =
        FullDomain(plan) ? RowsFor(plan.n, plan.k, plan.m) : (plan.m >= 4096 && plan.n >= 256 ? 128 : 64);
    const int startM = FullDomain(plan) ? Begin(plan, cube) : cube * kRows;
    const int endM = FullDomain(plan) ? Begin(plan, cube + 1) : plan.m;
    int increment = FullDomain(plan) ? kRows : plan.cores * kRows;
    int32_t sequence = 0;
    for (int32_t row = startM; row < endM; row += increment, ++sequence) {
        const int32_t slot = sequence & 1;
        CrossCoreWaitFlag<2>(kReady + slot);
        const int64_t offset = (2 * cube + slot) * kRows * plan.n;
        if (kRows == 256) increment = ChunkRows(endM - startM, sequence);
        const int32_t available = kRows == 256 ? increment : Minimum(kRows, endM - row);
        const int32_t middle = (available + 1) / 2;
        const int32_t start = sub == 0 ? 0 : middle;
        const int32_t end = sub == 0 ? middle : available;
        if (start == end) {
            CrossCoreSetFlag<2, PIPE_MTE2>(kRelease + slot);
        }
        for (int32_t i = start; i < end; i += rowBatch) {
            const int32_t pair = Minimum(rowBatch, end - i);
            Fence<HardEvent::S_V>();
            if (pitch != plan.n || pair != rowBatch) {
                Duplicate(inputUb, 0.0f, pairWidth);
            }
            Fence<HardEvent::V_MTE2>();
            if (plan.n == 264) {
                DataCopy(inputUb, logitsGm[offset + i * 264], DataCopyParams{static_cast<uint16_t>(pair), 33, 0, 15});
            } else if (pitch == plan.n && pair == rowBatch) {
                DataCopy(inputUb, logitsGm[offset + i * plan.n], pairWidth);
            } else {
                for (int32_t line = 0; line < pair; ++line) {
                    DataCopyPad(inputUb[line * pitch], logitsGm[offset + (i + line) * plan.n],
                                DataCopyExtParams{1, static_cast<uint32_t>(plan.n * 4), 0, 0, 0},
                                DataCopyPadExtParams<float>{});
                }
            }
            if (i + pair == end) {
                CrossCoreSetFlag<2, PIPE_MTE2>(kRelease + slot);
            }
            Fence<HardEvent::MTE2_V>();
            Score(scoreUb, inputUb, workUb, maskUb, pairWidth);
            auto finite = workUb[pairWidth];
            // 原始 logits 校验与排序分数计算互不依赖。
            Sub(finite, inputUb, inputUb, pairWidth);
            if (fast) {
                for (int line = 0; line < rowBatch; ++line)
                    Add(workUb[line * pitch], scoreUb[line * pitch], biasUb, pitch);
            }
            PipeBarrier<PIPE_V>();
            Compare(maskUb, finite, finite, CMPMODE::EQ, pairWidth);
            PipeBarrier<PIPE_V>();
            if (fast) {
                auto rankUb = workUb;
                if (!cleanBias) {
                    Compare(maskUb[512], rankUb, rankUb, CMPMODE::EQ, pairWidth);
                    PipeBarrier<PIPE_V>();
                    Duplicate(finite, -__builtin_inff(), pairWidth);
                    PipeBarrier<PIPE_V>();
                    Select(rankUb, maskUb[512], rankUb, finite, SELMODE::VSEL_TENSOR_TENSOR_MODE, pairWidth);
                    PipeBarrier<PIPE_V>();
                }
                // SDK 可能将对齐列纳入排序，显式清除每行尾部。
                if (pitch != plan.n && !twoCopies) {
                    for (int line = 0; line < rowBatch; ++line)
                        Duplicate(rankUb[line * pitch + plan.n], -__builtin_inff(), pitch - plan.n);
                    PipeBarrier<PIPE_V>();
                }
                if (twoCopies && pitch % 128 == 0) {
                    // 每 32 项内部先排好序，只保留前八。各级按原列顺序稳定归并。
                    const int groups = pitch / 128;
                    auto tuples = workUb[pairWidth];
                    auto packed = workUb[3 * pairWidth];
                    auto indices = workUb[5 * pairWidth].ReinterpretCast<int32_t>();
                    Sort32<float>(tuples, rankUb, indices.ReinterpretCast<uint32_t>(), pairWidth / 32);
                    PipeBarrier<PIPE_V>();
                    DataCopy(packed, tuples, DataCopyParams{static_cast<uint16_t>(pairWidth / 32), 2, 6, 0});
                    PipeBarrier<PIPE_V>();
                    uint16_t lengths[4] = {8, 8, 8, 8};
                    MrgSort4Info first(lengths, false, 15, 8 * groups);
                    MrgSortSrcList<float> firstSrc(packed, packed[16], packed[32], packed[48]);
                    MrgSort<float>(tuples, firstSrc, first);
                    PipeBarrier<PIPE_V>();
                    if (groups > 1) {
                        DataCopy(packed, tuples, DataCopyParams{static_cast<uint16_t>(8 * groups), 2, 6, 0});
                        PipeBarrier<PIPE_V>();
                        uint16_t lens[4] = {8, 8, static_cast<uint16_t>(groups > 2 ? 8 : 0),
                                            static_cast<uint16_t>(groups > 3 ? 8 : 0)};
                        // 非四路归并逐行发射，避免多次重复隐含的四路跨度。
                        if (groups == 4) {
                            MrgSort4Info merged(lens, false, 15, 8);
                            MrgSortSrcList<float> src4(packed, packed[16], packed[32], packed[48]);
                            MrgSort<float>(tuples, src4, merged);
                        } else
                            for (int line = 0; line < 8; line++) {
                                auto part = packed[line * groups * 16];
                                MrgSort4Info last(lens, false, (1 << groups) - 1, 1);
                                MrgSortSrcList<float> lastSrc(part, part[16], part[32], part[48]);
                                MrgSort<float>(tuples[line * groups * 16], lastSrc, last);
                            }
                        PipeBarrier<PIPE_V>();
                    }
                    Gather(sortedIds, tuples.ReinterpretCast<int32_t>(), offsets[384], 0, 64);
                    PipeBarrier<PIPE_V>();
                } else {
                    LocalTensor<int32_t> unusedIndex;
                    LocalTensor<bool> unusedFinish;
                    const TopKInfo info{rowBatch, pitch, plan.n};
                    TopK<float, false, false, false, TopKMode::TOPK_NORMAL>(sortedValues, sortedIds, rankUb,
                                                                            unusedIndex, unusedFinish, selectTmp,
                                                                            plan.t, plan.select, info, true);
                }
            }
            // 八行按 [行,8] 存放，末两项仅占位，不参与归一化。
            if (twoCopies && pair == 8 && ((row + i) & 1) == 0) {
                auto idx = workUb.ReinterpretCast<int32_t>();
                auto addr = idx[64];
                auto raw = workUb[128];
                auto sum = workUb[192];
                auto divisor = workUb[200];
                auto norm = workUb[264];
                auto low = idx[328];
                auto high = idx[392];
                PipeBarrier<PIPE_V>();
                Gather(idx, sortedIds, offsets, 0, 64);
                PipeBarrier<PIPE_V>();
                ShiftLeft(idx, idx, int32_t{2}, 64);
                PipeBarrier<PIPE_V>();
                Add(addr, idx, offsets[64].ReinterpretCast<int32_t>(), 64);
                PipeBarrier<PIPE_V>();
                Gather(raw, scoreUb, addr.ReinterpretCast<uint32_t>(), 0, 64);
                PipeBarrier<PIPE_V>();
                Add(addr, idx, offsets[128].ReinterpretCast<int32_t>(), 64);
                // 每列含八行，同一行严格按第 0 到 5 项累加。
                auto columns = workUb[456];
                Gather(columns, raw, offsets[336], 0, 48);
                PipeBarrier<PIPE_V>();
                Add(sum, columns, columns[8], 8);
#pragma unroll
                for (int j = 2; j < 6; ++j) {
                    PipeBarrier<PIPE_V>();
                    Add(sum, sum, columns[8 * j], 8);
                }
                PipeBarrier<PIPE_V>();
                Gather(low, lookup, addr.ReinterpretCast<uint32_t>(), 0, 64);
                Adds(sum, sum, 1.0e-20f, 8);
                PipeBarrier<PIPE_V>();
                ShiftRight(high, low, int32_t{31}, 64);
                Brcb(divisor, sum, 1, {1, 8});
                PipeBarrier<PIPE_V>();
                auto packed = idsUb.ReinterpretCast<int32_t>();
                Gather(packed, low, offsets[240], 0, 96);
                Div(norm, raw, divisor, 64);
                PipeBarrier<PIPE_V>();
                Muls(norm, norm, plan.scale, 64);
                PipeBarrier<PIPE_V>();
                Gather(weightsUb, norm, offsets[192], 0, 48);
                And(validMask, validMask, maskUb.ReinterpretCast<uint16_t>(), pairWidth / 16);
                PipeBarrier<PIPE_V>();
                Fence<HardEvent::V_MTE3>();
            } else {
                Fence<HardEvent::V_S>();
                for (int32_t line = 0; line < pair; ++line) {
                    const int64_t globalRow = static_cast<int64_t>(row) + i + line;
                    if (fast) {
                        for (int j = 0; j < plan.n / 64; j++) {
                            if (maskUb.ReinterpretCast<uint64_t>().GetValue(line * pitch / 64 + j) != ~0ULL) trap();
                        }
                        if (plan.n % 64 &&
                            (maskUb.ReinterpretCast<uint64_t>().GetValue(line * pitch / 64 + plan.n / 64) &
                             ((1ULL << (plan.n % 64)) - 1)) != ((1ULL << (plan.n % 64)) - 1))
                            trap();
                        float sum = 0;
                        float selected[6];
#pragma unroll
                        for (int j = 0; j < 6; j++) {
                            int id = sortedIds.GetValue(line * rankPad + j);
                            if (id < 0 || id >= plan.n) trap();
                            float v = scoreUb.GetValue(line * pitch + id);
                            sum += v;
                            selected[j] = v;
                            int c = plan.cacheBytes ? table.GetValue(id)
                                                    : reinterpret_cast<__gm__ const int32_t*>(count)[id];
                            if (c <= 0 || c > plan.mapWidth) trap();
                            const int64_t index = id * plan.mapWidth + (globalRow * 23333 + plan.rank) % c;
                            idsUb.SetValue(line * 6 + j, physical[index]);
                        }
                        // 先取齐六项再写回，归一化保留相同加法与除法顺序。
#pragma unroll
                        for (int j = 0; j < 6; j++)
                            weightsUb.SetValue(line * 6 + j, selected[j] / (sum + 1e-20f) * plan.scale);
                        continue;
                    }
                    // 原仓仅对未屏蔽且不随机的行检查原始 logits。
                    if ((!rowMask || rowMask[globalRow]) && (!e.random || !e.random[globalRow])) {
                        for (int j = 0; j < plan.n; j += 64) {
                            int bits = Minimum(64, plan.n - j);
                            uint64_t expected = ~0ULL >> (64 - bits);
                            if ((maskUb.ReinterpretCast<uint64_t>().GetValue((line * pitch + j) / 64) & expected) !=
                                expected)
                                trap();
                        }
                    }
                    FinishRow(plan, globalRow, scoreUb[line * pitch], bias, rowMask, physical, count,
                              idsUb[line * width], weightsUb[line * width], e, logical[e.logical ? line * kTop : 0],
                              rngBuffer.Get<uint32_t>(), workUb, maskUb[512]);
                }
            }
            Fence<HardEvent::S_MTE3>();
            const int64_t destination = (static_cast<int64_t>(row) + i) * width;
            const DataCopyExtParams idCopy{1, static_cast<uint32_t>(pair * width * sizeof(int64_t)), 0, 0, 0};
            const DataCopyExtParams weightCopy{1, static_cast<uint32_t>(pair * width * sizeof(float)), 0, 0, 0};
            DataCopyPad(idsGm[destination], idsUb, idCopy);
            DataCopyPad(weightsGm[destination], weightsUb, weightCopy);
            if (e.logical) {
                GlobalTensor<int64_t> out;
                out.SetGlobalBuffer(e.logical);
                for (int j = 0; j < pair; j++)
                    DataCopyPad(out[(row + i + j) * plan.stride], logical[j * kTop],
                                DataCopyExtParams{1, static_cast<uint32_t>(plan.t * 8), 0, 0, 0});
            }
            Fence<HardEvent::MTE3_S>();
            Fence<HardEvent::MTE3_V>();
        }
    }
    if (twoCopies) {
        Fence<HardEvent::V_S>();
        for (int word = 0; word < pairWidth / 64; word++) {
            if (validMask.ReinterpretCast<uint64_t>().GetValue(word) != ~0ULL) trap();
        }
    }
}
__aicore__ inline void SmallCube(const Plan& plan, __gm__ bfloat16_t* x, __gm__ bfloat16_t* w, __gm__ float* logits)
{
    using T = bfloat16_t;
    constexpr int M = 16, N = 32, D = 512;
    TPipe pipe;
    TBuf<TPosition::A1> a1Buf;
    TBuf<TPosition::B1> b1Buf;
    TBuf<TPosition::A2> a0Buf;
    TBuf<TPosition::B2> b0Buf;
    TBuf<TPosition::CO1> cBuf;
    pipe.InitBuffer(a1Buf, 2 * M * D * sizeof(T));
    pipe.InitBuffer(b1Buf, 2 * N * D * sizeof(T));
    pipe.InitBuffer(a0Buf, 2 * M * D * sizeof(T));
    pipe.InitBuffer(b0Buf, 2 * N * D * sizeof(T));
    pipe.InitBuffer(cBuf, M * N * sizeof(float));
    const int col = GetBlockIdx() * N;
    GlobalTensor<T> a, b;
    GlobalTensor<float> out;
    a.SetGlobalBuffer(x);
    b.SetGlobalBuffer(w + col * plan.k);
    out.SetGlobalBuffer(logits + col);
    auto c = cBuf.Get<float>();
    const int steps = plan.k / D;
    for (int i = 0; i < steps; ++i) {
        const int id = i & 1;
        auto a1 = a1Buf.Get<T>()[id * D * M];
        auto b1 = b1Buf.Get<T>()[id * D * N];
        auto a0 = a0Buf.Get<T>()[id * D * M];
        auto b0 = b0Buf.Get<T>()[id * D * N];
        Nd2NzParams copy{};
        copy.ndNum = 1;
        copy.nValue = plan.m;
        copy.dValue = D;
        copy.srcDValue = plan.k;
        copy.dstNzC0Stride = M;
        copy.dstNzNStride = 1;
        if (i >= 2) WaitFlag<HardEvent::MTE1_MTE2>(id);
        DataCopy(a1, a[i * D], copy);
        copy.nValue = N;
        copy.dstNzC0Stride = N;
        DataCopy(b1, b[i * D], copy);
        Fence<HardEvent::MTE2_MTE1>();
        if (i >= 2) WaitFlag<HardEvent::M_MTE1>(id);
        LoadData2DParams load{};
        load.srcStride = 1;
        load.repeatTimes = M * D / 256;
        LoadData(a0, a1, load);
        load.repeatTimes = N * D / 256;
        LoadData(b0, b1, load);
        if (i + 2 < steps) SetFlag<HardEvent::MTE1_MTE2>(id);
        Fence<HardEvent::MTE1_M>();
        MmadParams mad{};
        mad.m = M;
        mad.n = N;
        mad.k = D;
        mad.cmatrixInitVal = i == 0;
        Mmad(c, a0, b0, mad);
        if (i + 2 < steps) SetFlag<HardEvent::M_MTE1>(id);
    }
    Fence<HardEvent::M_FIX>();
    FixpipeParamsV220 fix{};
    fix.mSize = plan.m;
    fix.nSize = N;
    fix.srcStride = M;
    fix.dstStride = plan.n;
    fix.ndNum = 1;
    fix.quantPre = QuantMode_t::NoQuant;
    Fixpipe<float, float, CFG_ROW_MAJOR>(out, c, fix);
    CrossCoreSetFlag<2, PIPE_FIX>(kReady);
}

// 大行仅覆盖 M128、N 整块。L1 每槽 K256，L0 每槽 K64。
template <int N, int M = 128>
__aicore__ inline void WideCube(const Plan& plan, __gm__ bfloat16_t* x, __gm__ bfloat16_t* w, __gm__ float* logits)
{
    using T = bfloat16_t;
    constexpr int D = 256, K0 = M == 64 ? 128 : 64;
    static_assert(2 * (M + N) * D * sizeof(T) <= 524288);
    static_assert(2 * M * K0 * sizeof(T) <= 65536 && 2 * N * K0 * sizeof(T) <= 65536);
    static_assert(M * N * sizeof(float) <= 131072);
    TPipe pipe;
    TBuf<TPosition::A1> a1Buf;
    TBuf<TPosition::B1> b1Buf;
    TBuf<TPosition::A2> a0Buf;
    TBuf<TPosition::B2> b0Buf;
    TBuf<TPosition::CO1> cBuf;
    pipe.InitBuffer(a1Buf, 2 * M * D * sizeof(T));
    pipe.InitBuffer(b1Buf, 2 * N * D * sizeof(T));
    // 每个 L0 槽按 32 KiB 分区，不能让下一片写入当前 MMAD 所在分区。
    constexpr int halfBank = 32768 / sizeof(T);
    pipe.InitBuffer(a0Buf, 65536);
    pipe.InitBuffer(b0Buf, 65536);
    pipe.InitBuffer(cBuf, M * N * sizeof(float));
    const int col = GetBlockIdx() % plan.stripes * N;
    const int base = GetBlockIdx() / plan.stripes * M;
    GlobalTensor<T> a, b;
    GlobalTensor<float> out;
    a.SetGlobalBuffer(x);
    b.SetGlobalBuffer(w + col * plan.k);
    out.SetGlobalBuffer(logits + col);
    auto c = cBuf.Get<float>();
    const int steps = plan.k / D;
    int wave = 0;
    for (int first = 0; first < plan.m; first += plan.wave, ++wave) {
        const int slot = wave & 1;
        const int row = first + base;
        if (row < plan.m) {
            for (int i = 0; i < steps; ++i) {
                const int id = i & 1;
                auto a1 = a1Buf.Get<T>()[id * D * M];
                auto b1 = b1Buf.Get<T>()[id * D * N];
                Nd2NzParams copy{};
                copy.ndNum = 1;
                copy.nValue = M;
                copy.dValue = D;
                copy.srcDValue = plan.k;
                copy.dstNzC0Stride = M;
                copy.dstNzNStride = 1;
                if (i >= 2) WaitFlag<HardEvent::MTE1_MTE2>(id);
                DataCopy(a1, a[static_cast<int64_t>(row) * plan.k + i * D], copy);
                copy.nValue = N;
                copy.dstNzC0Stride = N;
                DataCopy(b1, b[i * D], copy);
                Fence<HardEvent::MTE2_MTE1>();
#pragma unroll
                for (int j = 0; j < D / K0; ++j) {
                    const int sub = j & 1;
                    auto a0 = a0Buf.Get<T>()[sub * halfBank];
                    auto b0 = b0Buf.Get<T>()[sub * halfBank];

                    if constexpr (M == 64) {
                        if (i) WaitFlag<HardEvent::M_MTE1>(sub);
                    }
                    LoadData2DParams load{};
                    load.srcStride = M / 16;
                    load.repeatTimes = K0 / 16;
#pragma unroll
                    for (int m = 0; m < M / 16; ++m) LoadData(a0[m * K0 * 16], a1[j * K0 * M + m * 256], load);
                    load.srcStride = 1;
                    load.repeatTimes = N * K0 / 256;
                    LoadData(b0, b1[j * K0 * N], load);
                    if (j == D / K0 - 1 && i + 2 < steps) SetFlag<HardEvent::MTE1_MTE2>(id);
                    if constexpr (M == 64) {
                        SetFlag<HardEvent::MTE1_M>(sub);
                        WaitFlag<HardEvent::MTE1_M>(sub);
                    } else
                        Fence<HardEvent::MTE1_M>();
                    MmadParams mad{};
                    mad.m = M;
                    mad.n = N;
                    mad.k = K0;
                    mad.cmatrixInitVal = i == 0 && j == 0;
                    Mmad(c, a0, b0, mad);
                    if constexpr (M == 64) {
                        if (i + 1 < steps) SetFlag<HardEvent::M_MTE1>(sub);
                    } else
                        Fence<HardEvent::M_MTE1>();
                }
            }
            Fence<HardEvent::M_FIX>();
            FixpipeParamsV220 fix{};
            fix.mSize = M;
            fix.nSize = N;
            fix.srcStride = M;
            fix.dstStride = plan.n;
            fix.ndNum = 1;
            fix.quantPre = QuantMode_t::NoQuant;
            Fixpipe<float, float, CFG_ROW_MAJOR>(out[(slot * plan.wave + base) * plan.n], c, fix);
            // 下一波会重用所有 L1/L0 槽，先排空本波未回传的最后两个槽。
            PipeBarrier<PIPE_ALL>();
        }
        CrossCoreSetFlag<2, PIPE_FIX>(kReady + slot);
        if (wave) CrossCoreWaitFlag<2>(kRelease + (slot ^ 1));
    }
    if (wave > 1) CrossCoreWaitFlag<2>(kRelease + ((wave - 1) & 1));
}

__aicore__ inline void SplitCube(const Plan& plan, __gm__ bfloat16_t* x, __gm__ bfloat16_t* weight,
                                 __gm__ float* logits, __gm__ uint8_t* systemWorkspace)
{
    if (plan.m <= 16 && plan.columns == 32 && plan.n == 384 && plan.k <= 8192 && plan.k % 512 == 0 &&
        plan.planes == 1) {
        SmallCube(plan, x, weight, logits);
        return;
    }
    if (plan.m == 128 && plan.rows == 64 && plan.k % 256 == 0 && plan.k <= 8192 && plan.planes == 1 &&
        plan.columns * plan.stripes == plan.n) {
        if (plan.n == 256 && plan.columns == 64) {
            WideCube<64, 64>(plan, x, weight, logits);
            return;
        }
        if (plan.n == 384 && plan.columns == 48) {
            WideCube<48, 64>(plan, x, weight, logits);
            return;
        }
    }
    if (plan.m >= 512 && plan.m % 128 == 0 && plan.k % 256 == 0 && plan.k <= 8192 && plan.stripes <= 4 &&
        plan.columns * plan.stripes == plan.n) {
        if (plan.columns == 32) {
            WideCube<32>(plan, x, weight, logits);
            return;
        }
        if (plan.columns == 96) {
            WideCube<96>(plan, x, weight, logits);
            return;
        }
        if (plan.columns == 128) {
            WideCube<128>(plan, x, weight, logits);
            return;
        }
        if (plan.columns == 192) {
            WideCube<192>(plan, x, weight, logits);
            return;
        }
        if (plan.columns == 256) {
            WideCube<256>(plan, x, weight, logits);
            return;
        }
    }
    using A = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
    using B = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
    using C = MatmulType<TPosition::GM, CubeFormat::ND, float>;

    TPipe pipe;
    Matmul<A, B, C> mm;
    auto tiling = plan.matmul;
    REGIST_MATMUL_OBJ(&pipe, systemWorkspace, mm, &tiling);
    GlobalTensor<bfloat16_t> xGm;
    GlobalTensor<bfloat16_t> weightGm;
    GlobalTensor<float> logitsGm;
    xGm.SetGlobalBuffer(x, static_cast<int64_t>(plan.m) * plan.k);
    weightGm.SetGlobalBuffer(weight, static_cast<int64_t>(plan.n) * plan.k);
    logitsGm.SetGlobalBuffer(logits);
    const int32_t cube = GetBlockIdx();
    const int32_t base = cube / (plan.stripes * plan.planes) * plan.rows;
    const int32_t plane = cube / plan.stripes % plan.planes;
    const int32_t depth = plan.k / plan.planes;
    const int32_t col = cube % plan.stripes * plan.columns;
    const int32_t width = Minimum(plan.n - col, plan.columns);
    int wave = 0;
    for (int first = 0; first < plan.m; first += plan.wave, ++wave) {
        const int slot = wave & 1;
        const int row = first + base;
        if (row < plan.m) {
            mm.SetOrgShape(tiling.M, plan.n, plan.k);
            mm.SetTensorA(xGm[static_cast<int64_t>(row) * plan.k + plane * depth]);
            mm.SetTensorB(weightGm[static_cast<int64_t>(col) * plan.k + plane * depth], true);
            mm.SetTail(Minimum(plan.rows, plan.m - row), width, depth);
            mm.IterateAll(logitsGm[((slot * plan.planes + plane) * plan.wave + base) * plan.n + col]);
            mm.End();
        }
        // 尾组空核也发布，保证配对的 AIV 均可进入全局会合。
        CrossCoreSetFlag<2, PIPE_FIX>(kReady + slot);
        if (wave) CrossCoreWaitFlag<2>(kRelease + (slot ^ 1));
    }
    if (wave > 1) CrossCoreWaitFlag<2>(kRelease + ((wave - 1) & 1));
}

// 一波 N384，十二个 AIC，各 AIV 至多完成一行。
__aicore__ inline void DirectRow(const Plan& plan, __gm__ float* logits, __gm__ const float* bias,
                                 __gm__ const int32_t* physical, __gm__ const uint8_t* count, __gm__ int64_t* ids,
                                 __gm__ float* weights)
{
    // 高阶矢量指令内部需要初始化事件池。
    TPipe pipe;
    LocalMemAllocator<Hardware::UB> ub;
    auto input = ub.Alloc<float, 384>();
    auto biasUb = ub.Alloc<float, 384>();
    auto counts = ub.Alloc<int32_t, 384>();
    auto score = ub.Alloc<float, 384>();
    auto work = ub.Alloc<float, 2304>();
    auto mask = ub.Alloc<uint8_t, 128>();
    auto idx = ub.Alloc<int64_t, 8>();
    auto wt = ub.Alloc<float, 8>();
    const int row = GetBlockIdx();
    GlobalTensor<float> src, offset, out;
    GlobalTensor<int32_t> cnt;
    GlobalTensor<int64_t> dst;
    src.SetGlobalBuffer(logits);
    offset.SetGlobalBuffer(const_cast<__gm__ float*>(bias));
    cnt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(const_cast<__gm__ uint8_t*>(count)));
    dst.SetGlobalBuffer(ids);
    out.SetGlobalBuffer(weights);
    auto indices = work[1920].ReinterpretCast<int32_t>();
    if (row < plan.m) {
        DataCopy(biasUb, offset, 384);
        DataCopy(counts, cnt, 384);
    }
    CrossCoreWaitFlag<2>(kReady);
    CrossCoreSetFlag<0, PIPE_MTE2>(4);
    CrossCoreWaitFlag<0>(4);
    if (row >= plan.m) return;
    DataCopy(input, src[row * 384], 384);
    Fence<HardEvent::MTE2_V>();
    PipeBarrier<PIPE_V>();
    Score(score, input, work, mask, 384);
    // Score 最后一段占用 work[1920]，排序索引在此重建。
    CreateVecIndex(indices, int32_t{0}, 384);
    Add(work, score, biasUb, 384);
    auto tuples = work[384];
    auto packed = work[1152];
    Sub(tuples, input, input, 384);
    PipeBarrier<PIPE_V>();
    Compare(mask, tuples, tuples, CMPMODE::EQ, 384);
    Compare(mask[64], work, work, CMPMODE::EQ, 384);
    PipeBarrier<PIPE_V>();
    Duplicate(tuples, -__builtin_inff(), 384);
    PipeBarrier<PIPE_V>();
    Select(work, mask[64], work, tuples, SELMODE::VSEL_TENSOR_TENSOR_MODE, 384);
    PipeBarrier<PIPE_V>();
    Sort32<float>(tuples, work, indices.ReinterpretCast<uint32_t>(), 12);
    PipeBarrier<PIPE_V>();
    DataCopy(packed, tuples, DataCopyParams{12, 2, 6, 0});
    PipeBarrier<PIPE_V>();
    uint16_t lengths[4] = {8, 8, 8, 8};
    MrgSort4Info first(lengths, false, 15, 3);
    MrgSortSrcList<float> firstSrc(packed, packed[16], packed[32], packed[48]);
    MrgSort<float>(tuples, firstSrc, first);
    PipeBarrier<PIPE_V>();
    uint16_t lens[4] = {8, 8, 8, 0};
    MrgSort4Info last(lens, false, 7, 1);
    MrgSortSrcList<float> lastSrc(tuples, tuples[64], tuples[128], tuples);
    MrgSort<float>(packed, lastSrc, last);
    Fence<HardEvent::V_S>();
    bool exhausted = packed.ReinterpretCast<uint32_t>().GetValue(10) == 0xff800000u;
    if (exhausted) {
        for (int j = 0; j < 6; j++) idx.SetValue(j, packed.ReinterpretCast<int32_t>().GetValue(2 * j + 1));
        FillMissingRanks(plan.rankWidth, 6, idx, packed, 2);
    }
    float selected[6], sum = 0;
#pragma unroll
    for (int j = 0; j < 6; j++) {
        if (mask.ReinterpretCast<uint64_t>().GetValue(j) != ~0ULL) trap();
        int id = exhausted ? idx.GetValue(j) : packed.ReinterpretCast<int32_t>().GetValue(2 * j + 1);
        if (id < 0 || id >= 384) trap();
        int c = counts.GetValue(id);
        if (c <= 0 || c > plan.mapWidth) trap();
        selected[j] = score.GetValue(id);
        sum += selected[j];
        idx.SetValue(j, physical[id * plan.mapWidth + (row * 23333 + plan.rank) % c]);
    }
#pragma unroll
    for (int j = 0; j < 6; j++) wt.SetValue(j, selected[j] / (sum + 1e-20f) * plan.scale);
    Fence<HardEvent::S_MTE3>();
    DataCopyPad(dst[row * 6], idx, DataCopyExtParams{1, 48, 0, 0, 0});
    DataCopyPad(out[row * 6], wt, DataCopyExtParams{1, 24, 0, 0, 0});
    PipeBarrier<PIPE_ALL>();
}

__aicore__ __attribute__((noinline)) void SplitVector(const Plan& plan, __gm__ float* logits, __gm__ const float* bias,
                                                      __gm__ const uint8_t* rowMask, __gm__ const int32_t* physical,
                                                      __gm__ const uint8_t* count, __gm__ int64_t* ids,
                                                      __gm__ float* weights, Extra e)
{
    TPipe pipe;
    TBuf<TPosition::VECIN> inputBuffer;
    TBuf<TPosition::VECCALC> scoreBuffer, workBuffer, maskBuffer;
    TBuf<TPosition::VECOUT> idsBuffer, weightsBuffer, logicalBuffer, rngBuffer;
    const int32_t pitch = (plan.n + 63) / 64 * 64;
    const int32_t rowBatch = plan.selectBytes && bias && physical && !rowMask && !e.image && !e.fixed && !e.random &&
                                     !e.logical && plan.m > 16
                                 ? (plan.m < 512 && !(plan.m == 128 && (plan.n == 256 || plan.n == 384)) ? 4 : 8)
                                 : 2;
    const int32_t pairWidth = rowBatch * pitch;
    pipe.InitBuffer(inputBuffer, pairWidth * sizeof(float));
    pipe.InitBuffer(scoreBuffer, pairWidth * sizeof(float));
    pipe.InitBuffer(workBuffer, 6 * pairWidth * sizeof(float));
    pipe.InitBuffer(maskBuffer, 1024);
    pipe.InitBuffer(idsBuffer, 2 * kTop * sizeof(int64_t));
    pipe.InitBuffer(weightsBuffer, 256);
    pipe.InitBuffer(logicalBuffer, 512);
    pipe.InitBuffer(rngBuffer, 256);

    bool fast = plan.selectBytes && bias && physical && !rowMask && !e.image && !e.fixed && !e.random && !e.logical;
    constexpr int rankPad = 8;
    TBuf<TPosition::VECCALC> selectBuffer, sortedValueBuffer, sortedIdBuffer, biasBuffer;
    LocalTensor<uint8_t> selectTmp;
    LocalTensor<float> sortedValues;
    LocalTensor<float> biasUb;
    LocalTensor<int32_t> sortedIds;
    TBuf<TPosition::VECIN> tableBuffer;
    LocalTensor<int32_t> table;
    if (fast && plan.cacheBytes) {
        pipe.InitBuffer(tableBuffer, plan.n * 4);
        table = tableBuffer.Get<int32_t>();
        GlobalTensor<int32_t> countsGm, mapGm;
        countsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(const_cast<__gm__ uint8_t*>(count)));
        mapGm.SetGlobalBuffer(const_cast<__gm__ int32_t*>(physical));
        DataCopy(table, countsGm, plan.n);
        DataCopy(workBuffer.Get<int32_t>()[3 * pitch], mapGm, plan.mapWidth * pitch);
        Fence<HardEvent::MTE2_S>();
    }
    if (fast) {
        pipe.InitBuffer(selectBuffer, plan.selectBytes);
        pipe.InitBuffer(sortedValueBuffer, rowBatch * rankPad * sizeof(float));
        pipe.InitBuffer(sortedIdBuffer, rowBatch * rankPad * sizeof(int32_t));
        selectTmp = selectBuffer.Get<uint8_t>();
        sortedValues = sortedValueBuffer.Get<float>();
        sortedIds = sortedIdBuffer.Get<int32_t>();
        if (bias != nullptr) {
            pipe.InitBuffer(biasBuffer, pitch * sizeof(float));
            biasUb = biasBuffer.Get<float>();
            GlobalTensor<float> biasGm;
            biasGm.SetGlobalBuffer(const_cast<__gm__ float*>(bias));
            const DataCopyExtParams biasCopy{1, static_cast<uint32_t>(plan.n * sizeof(float)), 0, 0, 0};
            const DataCopyPadExtParams<float> padding{false, 0, 0, 0.0f};
            Duplicate(biasUb, 0.0f, pitch);
            Fence<HardEvent::V_MTE2>();
            DataCopyPad(biasUb, biasGm, biasCopy, padding);
            Fence<HardEvent::MTE2_V>();
            Fence<HardEvent::MTE2_S>();
            auto bits = biasUb.ReinterpretCast<uint32_t>();
            for (int j = 0; j < 6; j++) {
                const uint32_t v = bits.GetValue(j);
                if (v == 0xff800000u || (v & 0x7fffffffu) > 0x7f800000u) fast = false;
            }
        }
    }
    // 当所有专家都有一个或两个副本时，23333 为奇数，选列只依赖行号与 rank 的奇偶。
    TBuf<TPosition::VECCALC> lutBuffer;
    LocalTensor<int32_t> lookup;
    LocalTensor<uint32_t> offsets;
    bool twoCopies = fast && plan.cacheBytes && pitch == plan.n;
    if (twoCopies) {
        pipe.InitBuffer(lutBuffer, (2 * pitch + 448) * 4);
        lookup = lutBuffer.Get<int32_t>();
        offsets = lookup[2 * pitch].ReinterpretCast<uint32_t>();
        // 整数转换后，只有副本数 1 和 2 距 1.5 不超过半个单位。
        auto tmp = workBuffer.Get<float>();
        auto check = maskBuffer.Get<uint8_t>();
        auto even = tmp[pitch].ReinterpretCast<int32_t>();
        auto odd = even[pitch];
        Fence<HardEvent::MTE2_V>();
        Cast(tmp, table, RoundMode::CAST_NONE, pitch);
        CreateVecIndex(even, int32_t{0}, pitch);
        Duplicate(odd, static_cast<int32_t>(4 * plan.mapWidth), pitch);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, -1.5f, pitch);
        Mul(even, even, odd, pitch);
        PipeBarrier<PIPE_V>();
        Abs(tmp, tmp, pitch);
        Adds(odd, table, int32_t{-1}, pitch);
        PipeBarrier<PIPE_V>();
        Compares(check, tmp, 0.5f, CMPMODE::LE, pitch);
        ShiftLeft(odd, odd, int32_t{2}, pitch);
        PipeBarrier<PIPE_V>();
        Add(odd, odd, even, pitch);
        Fence<HardEvent::V_S>();
        for (int j = 0; j < pitch / 64; j++) {
            if (check.ReinterpretCast<uint64_t>().GetValue(j) != ~0ULL) twoCopies = false;
        }
        if (twoCopies) {
            Gather(lookup, tmp[3 * pitch].ReinterpretCast<int32_t>(), even.ReinterpretCast<uint32_t>(), 0, pitch);
            Gather(lookup[pitch], tmp[3 * pitch].ReinterpretCast<int32_t>(), odd.ReinterpretCast<uint32_t>(), 0, pitch);
            PipeBarrier<PIPE_V>();
            BuildOffsets(offsets, tmp.ReinterpretCast<int32_t>(), pitch, plan.rank & 1);
        }
    }
    if (twoCopies && pitch % 128 == 0) {
        auto persistent = workBuffer.Get<int32_t>()[5 * pairWidth];
        CreateVecIndex(persistent, int32_t{0}, pitch);
        PipeBarrier<PIPE_V>();
        for (int line = 1; line < 8; line++) DataCopy(persistent[line * pitch], persistent, pitch);
        PipeBarrier<PIPE_V>();
    }
    auto inputUb = inputBuffer.Get<float>();
    auto scoreUb = scoreBuffer.Get<float>();
    auto workUb = workBuffer.Get<float>();
    auto maskUb = maskBuffer.Get<uint8_t>();
    auto idsUb = idsBuffer.Get<int64_t>();
    int width = plan.t + plan.shared;
    auto logical = logicalBuffer.Get<int64_t>();
    auto weightsUb = weightsBuffer.Get<float>();

    GlobalTensor<float> logitsGm;
    GlobalTensor<int64_t> idsGm;
    GlobalTensor<float> weightsGm;
    logitsGm.SetGlobalBuffer(logits);
    idsGm.SetGlobalBuffer(ids);
    weightsGm.SetGlobalBuffer(weights);

    const int32_t vector = GetBlockIdx();
    int wave = 0;
    for (int row = 0; row < plan.m; row += plan.wave, ++wave) {
        const int slot = wave & 1;
        CrossCoreWaitFlag<2>(kReady + slot);
        CrossCoreSetFlag<0, PIPE_MTE2>(4 + slot);
        CrossCoreWaitFlag<0>(4 + slot);
        // 全体进入波次 w 后，w-1 的 MTE2 已结束，可复用 w-1 槽。
        if (wave) CrossCoreSetFlag<2, PIPE_MTE2>(kRelease + (slot ^ 1));
        const int offset = slot * plan.planes * plan.wave * plan.n;
        const int size = Minimum(plan.wave, plan.m - row);
        const int start = rowBatch * vector;
        const int end = size;
        for (int32_t i = start; i < end; i += 2 * rowBatch * plan.cores) {
            const int32_t pair = Minimum(rowBatch, end - i);
            Fence<HardEvent::S_V>();
            if (pitch != plan.n || pair != rowBatch) {
                Duplicate(inputUb, 0.0f, pairWidth);
            }
            Fence<HardEvent::V_MTE2>();
            if (pitch == plan.n && pair == rowBatch) {
                DataCopy(inputUb, logitsGm[offset + i * plan.n], pairWidth);
            } else {
                for (int32_t line = 0; line < pair; ++line) {
                    DataCopyPad(inputUb[line * pitch], logitsGm[offset + (i + line) * plan.n],
                                DataCopyExtParams{1, static_cast<uint32_t>(plan.n * 4), 0, 0, 0},
                                DataCopyPadExtParams<float>{});
                }
            }
            if (plan.planes == 2) {
                // 诊断域 N384，偏移与搬运长度均为整行向量，尾行只读一行。
                DataCopy(workUb, logitsGm[offset + (plan.wave + i) * plan.n], pair * plan.n);
                Fence<HardEvent::MTE2_V>();
                Add(inputUb, inputUb, workUb, pair * plan.n);
                PipeBarrier<PIPE_V>();
            } else {
                Fence<HardEvent::MTE2_V>();
            }
            Score(scoreUb, inputUb, workUb, maskUb, pairWidth);
            auto finite = workUb[pairWidth];
            // 原始 logits 校验与排序分数计算互不依赖。
            Sub(finite, inputUb, inputUb, pairWidth);
            if (fast) {
                for (int line = 0; line < rowBatch; ++line)
                    Add(workUb[line * pitch], scoreUb[line * pitch], biasUb, pitch);
            }
            PipeBarrier<PIPE_V>();
            Compare(maskUb, finite, finite, CMPMODE::EQ, pairWidth);
            PipeBarrier<PIPE_V>();
            if (fast) {
                auto rankUb = workUb;
                Compare(maskUb[512], rankUb, rankUb, CMPMODE::EQ, pairWidth);
                PipeBarrier<PIPE_V>();
                Duplicate(finite, -__builtin_inff(), pairWidth);
                PipeBarrier<PIPE_V>();
                Select(rankUb, maskUb[512], rankUb, finite, SELMODE::VSEL_TENSOR_TENSOR_MODE, pairWidth);
                PipeBarrier<PIPE_V>();
                // SDK 可能将对齐列纳入排序，显式清除每行尾部。
                if (pitch != plan.n) {
                    for (int line = 0; line < rowBatch; ++line)
                        Duplicate(rankUb[line * pitch + plan.n], -__builtin_inff(), pitch - plan.n);
                    PipeBarrier<PIPE_V>();
                }
                if (twoCopies && plan.n % 128 == 0) {
                    // 每 32 项内部先排好序，只保留前八。各级按原列顺序稳定归并。
                    const int groups = plan.n / 128;
                    auto tuples = workUb[pairWidth];
                    auto packed = workUb[3 * pairWidth];
                    auto indices = workUb[5 * pairWidth].ReinterpretCast<int32_t>();
                    Sort32<float>(tuples, rankUb, indices.ReinterpretCast<uint32_t>(), pairWidth / 32);
                    PipeBarrier<PIPE_V>();
                    DataCopy(packed, tuples, DataCopyParams{static_cast<uint16_t>(pairWidth / 32), 2, 6, 0});
                    PipeBarrier<PIPE_V>();
                    uint16_t lengths[4] = {8, 8, 8, 8};
                    MrgSort4Info first(lengths, false, 15, 8 * groups);
                    MrgSortSrcList<float> firstSrc(packed, packed[16], packed[32], packed[48]);
                    MrgSort<float>(tuples, firstSrc, first);
                    PipeBarrier<PIPE_V>();
                    if (groups > 1) {
                        DataCopy(packed, tuples, DataCopyParams{static_cast<uint16_t>(8 * groups), 2, 6, 0});
                        PipeBarrier<PIPE_V>();
                        uint16_t lens[4] = {8, 8, static_cast<uint16_t>(groups > 2 ? 8 : 0),
                                            static_cast<uint16_t>(groups > 3 ? 8 : 0)};
                        // 非四路归并逐行发射，避免多次重复隐含的四路跨度。
                        if (groups == 4) {
                            MrgSort4Info merged(lens, false, 15, 8);
                            MrgSortSrcList<float> src4(packed, packed[16], packed[32], packed[48]);
                            MrgSort<float>(tuples, src4, merged);
                        } else
                            for (int line = 0; line < 8; line++) {
                                auto part = packed[line * groups * 16];
                                MrgSort4Info last(lens, false, (1 << groups) - 1, 1);
                                MrgSortSrcList<float> lastSrc(part, part[16], part[32], part[48]);
                                MrgSort<float>(tuples[line * groups * 16], lastSrc, last);
                            }
                        PipeBarrier<PIPE_V>();
                    }
                    Gather(sortedIds, tuples.ReinterpretCast<int32_t>(), offsets[384], 0, 64);
                    PipeBarrier<PIPE_V>();
                } else {
                    LocalTensor<int32_t> unusedIndex;
                    LocalTensor<bool> unusedFinish;
                    const TopKInfo info{rowBatch, pitch, plan.n};
                    TopK<float, false, false, false, TopKMode::TOPK_NORMAL>(sortedValues, sortedIds, rankUb,
                                                                            unusedIndex, unusedFinish, selectTmp,
                                                                            plan.t, plan.select, info, true);
                }
            }
            // 八行按 [行,8] 存放，末两项仅占位，不参与归一化。
            if (twoCopies && pair == 8 && ((row + i) & 1) == 0) {
                auto idx = workUb.ReinterpretCast<int32_t>();
                auto addr = idx[64];
                auto raw = workUb[128];
                auto sum = workUb[192];
                auto divisor = workUb[200];
                auto norm = workUb[264];
                auto low = idx[328];
                auto high = idx[392];
                PipeBarrier<PIPE_V>();
                Gather(idx, sortedIds, offsets, 0, 64);
                PipeBarrier<PIPE_V>();
                ShiftLeft(idx, idx, int32_t{2}, 64);
                PipeBarrier<PIPE_V>();
                Add(addr, idx, offsets[64].ReinterpretCast<int32_t>(), 64);
                PipeBarrier<PIPE_V>();
                Gather(raw, scoreUb, addr.ReinterpretCast<uint32_t>(), 0, 64);
                PipeBarrier<PIPE_V>();
                Add(addr, idx, offsets[128].ReinterpretCast<int32_t>(), 64);
                // 每列含八行，同一行严格按第 0 到 5 项累加。
                auto columns = workUb[456];
                Gather(columns, raw, offsets[336], 0, 48);
                PipeBarrier<PIPE_V>();
                Add(sum, columns, columns[8], 8);
#pragma unroll
                for (int j = 2; j < 6; ++j) {
                    PipeBarrier<PIPE_V>();
                    Add(sum, sum, columns[8 * j], 8);
                }
                PipeBarrier<PIPE_V>();
                Gather(low, lookup, addr.ReinterpretCast<uint32_t>(), 0, 64);
                Adds(sum, sum, 1.0e-20f, 8);
                PipeBarrier<PIPE_V>();
                ShiftRight(high, low, int32_t{31}, 64);
                Brcb(divisor, sum, 1, {1, 8});
                PipeBarrier<PIPE_V>();
                auto packed = idsUb.ReinterpretCast<int32_t>();
                Gather(packed, low, offsets[240], 0, 96);
                Div(norm, raw, divisor, 64);
                PipeBarrier<PIPE_V>();
                Muls(norm, norm, plan.scale, 64);
                PipeBarrier<PIPE_V>();
                Gather(weightsUb, norm, offsets[192], 0, 48);
                Fence<HardEvent::V_S>();
                for (int j = 0; j < pairWidth / 64; ++j) {
                    if (maskUb.ReinterpretCast<uint64_t>().GetValue(j) != ~0ULL) trap();
                }
                Fence<HardEvent::V_MTE3>();
            } else {
                Fence<HardEvent::V_S>();
                for (int32_t line = 0; line < pair; ++line) {
                    const int64_t globalRow = static_cast<int64_t>(row) + i + line;
                    if (fast) {
                        for (int j = 0; j < plan.n / 64; j++) {
                            if (maskUb.ReinterpretCast<uint64_t>().GetValue(line * pitch / 64 + j) != ~0ULL) trap();
                        }
                        if (plan.n % 64 &&
                            (maskUb.ReinterpretCast<uint64_t>().GetValue(line * pitch / 64 + plan.n / 64) &
                             ((1ULL << (plan.n % 64)) - 1)) != ((1ULL << (plan.n % 64)) - 1))
                            trap();
                        float sum = 0;
                        float selected[6];
#pragma unroll
                        for (int j = 0; j < 6; j++) {
                            int id = sortedIds.GetValue(line * rankPad + j);
                            if (id < 0 || id >= plan.n) trap();
                            float v = scoreUb.GetValue(line * pitch + id);
                            sum += v;
                            selected[j] = v;
                            int c = plan.cacheBytes ? table.GetValue(id)
                                                    : reinterpret_cast<__gm__ const int32_t*>(count)[id];
                            if (c <= 0 || c > plan.mapWidth) trap();
                            const int64_t index = id * plan.mapWidth + (globalRow * 23333 + plan.rank) % c;
                            idsUb.SetValue(line * 6 + j, physical[index]);
                        }
                        // 先取齐六项再写回，归一化保留相同加法与除法顺序。
#pragma unroll
                        for (int j = 0; j < 6; j++)
                            weightsUb.SetValue(line * 6 + j, selected[j] / (sum + 1e-20f) * plan.scale);
                        continue;
                    }
                    // 原仓仅对未屏蔽且不随机的行检查原始 logits。
                    if ((!rowMask || rowMask[globalRow]) && (!e.random || !e.random[globalRow])) {
                        for (int j = 0; j < plan.n; j += 64) {
                            int bits = Minimum(64, plan.n - j);
                            uint64_t expected = ~0ULL >> (64 - bits);
                            if ((maskUb.ReinterpretCast<uint64_t>().GetValue((line * pitch + j) / 64) & expected) !=
                                expected)
                                trap();
                        }
                    }
                    FinishRow(plan, globalRow, scoreUb[line * pitch], bias, rowMask, physical, count,
                              idsUb[line * width], weightsUb[line * width], e, logical[e.logical ? line * kTop : 0],
                              rngBuffer.Get<uint32_t>(), workUb, maskUb[512]);
                }
            }
            Fence<HardEvent::S_MTE3>();
            const int64_t destination = (static_cast<int64_t>(row) + i) * width;
            const DataCopyExtParams idCopy{1, static_cast<uint32_t>(pair * width * sizeof(int64_t)), 0, 0, 0};
            const DataCopyExtParams weightCopy{1, static_cast<uint32_t>(pair * width * sizeof(float)), 0, 0, 0};
            DataCopyPad(idsGm[destination], idsUb, idCopy);
            DataCopyPad(weightsGm[destination], weightsUb, weightCopy);
            if (e.logical) {
                GlobalTensor<int64_t> out;
                out.SetGlobalBuffer(e.logical);
                for (int j = 0; j < pair; j++)
                    DataCopyPad(out[(row + i + j) * plan.stride], logical[j * kTop],
                                DataCopyExtParams{1, static_cast<uint32_t>(plan.t * 8), 0, 0, 0});
            }
            Fence<HardEvent::MTE3_S>();
            Fence<HardEvent::MTE3_V>();
        }
    }
    if (wave > 1) CrossCoreSetFlag<2, PIPE_MTE2>(kRelease + ((wave - 1) & 1));
}
}  // namespace
