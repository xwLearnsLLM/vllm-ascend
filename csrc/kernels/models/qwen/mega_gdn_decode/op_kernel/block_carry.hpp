#pragma once
namespace mega {
// S_end = product(alpha)*S_start + U^T * (suffix_decay * normalized_K).
// Cube computes independent 32-row tiles in FP32. Vector adds the initial
// state in a disjoint private page. The public checkpoint is never written.
__aicore__ inline void carryProduct(const MegaArgs& d, uint64_t pairs, uint64_t keys, uint64_t delta, int chunk)
{
    using namespace Catlass;
    using LA = layout::ColumnMajor;
    using L = layout::RowMajor;
    using A = Gemm::GemmType<float, LA>;
    using BC = Gemm::GemmType<float, L>;
    using Block = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>, GemmShape<32, 128, 64>,
                                         GemmShape<32, 128, 32>, A, BC, BC>;
    SetHF32Mode(false);
    Arch::Resource<typename Block::ArchTag> res;
    Block mul(res);
    for (int64_t job = GetBlockIdx(); job < int64_t(d.N) * d.V * 4; job += GetBlockNum()) {
        int row = job / (4 * d.V), head = (job / 4) % d.V, off = (job % 4) * 32;
        int start = index(d.starts, row, d.offset64), end = index(d.starts, row + 1, d.offset64);
        int64_t first = int64_t(start) + int64_t(chunk) * 64;
        int64_t page = index(d.ids, row, d.page64);
        if (first + 64 >= end || page <= 0 || page >= d.M) continue;
        int64_t slot = carrySlot(d, row, start) * d.V + head;
        LA a(32, 64, 2 * d.Z);
        L b(64, 128), c(32, 128);
        mul(gm<float>(pairs)[first * 2 * d.Z + head * 128 + off], a, gm<float>(keys)[slot * (64 * 128 + 8)], b,
            gm<float>(delta)[(slot * 128 + off) * 128], c, GemmCoord(32, 128, 64));
    }
    sync();
}
template <class Args>
__aicore__ inline void advanceCarry(const Args& d, uint64_t keys, uint64_t delta, uint64_t working, int chunk, int id,
                                    int workers)
{
    constexpr int rows = 16, D = 128;
    auto state = local<float>(0, rows * D), add = local<float>(8192, rows * D);
    auto blockDecay = local<float>(16 * 1024, 8);
    for (int64_t job = id; job < int64_t(d.N) * d.V * 8; job += workers) {
        int row = job / (8 * d.V), head = (job / 8) % d.V, off = (job % 8) * rows;
        int start = index(d.starts, row, d.offset64), end = index(d.starts, row + 1, d.offset64);
        int64_t page = index(d.ids, row, d.page64);
        if (int64_t(start) + (int64_t(chunk) + 1) * 64 >= end || page <= 0 || page >= d.M) continue;
        int64_t slot = carrySlot(d, row, start) * d.V + head, at = (slot * D + off) * D;
        const int64_t origin = checkpointHead(d, page, head, off);
        if (chunk) {
            load(state, gm<float>(working)[at], rows * D);
            sync();
        } else if (d.cp32) {
            load(state, gm<float>(d.cp)[origin], rows * D);
            sync();
        } else
            bfload(state, d.cp, origin, rows * D);
        load(add, gm<float>(delta)[at], rows * D);
        sync();
        // This address is overwritten by a Vector DMA on every carry.
        // A scalar GM GetValue may retain the first block in the scalar cache.
        load(blockDecay, gm<float>(keys)[slot * (64 * D + 8) + 64 * D], 1);
        sync();
        float scale = blockDecay.GetValue(0);
        Muls(state, state, scale, rows * D);
        sync();
        Add(state, state, add, rows * D);
        sync();
        store(gm<float>(working)[at], state, rows * D);
        sync();
    }
}
}  // namespace mega
