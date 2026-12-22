#pragma once
namespace mega {
// Share QK and KK dot products across value heads belonging to the same Q/K head.
template <class E>
__aicore__ inline void gramProducts(const MegaArgs& d, uint64_t packed, uint64_t gram, int pitch, int chunk = 0)
{
    using namespace Catlass;
    using LA = layout::RowMajor;
    using LB = layout::ColumnMajor;
    using A = Gemm::GemmType<E, LA>;
    using B = Gemm::GemmType<E, LB>;
    using C = Gemm::GemmType<float, LA>;
    using Block =
        Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>, GemmShape<32, 64, 128>, GemmShape<32, 64, 64>, A, B, C>;
    Arch::Resource<typename Block::ArchTag> res;
    Block mul(res);
    const int hk = (d.C - d.Z) / 256, gstride = hk * pitch;
    for (int64_t job = GetBlockIdx(); job < int64_t(d.N) * hk; job += GetBlockNum()) {
        const int row = job / hk, head = job % hk;
        const int64_t first = index(d.starts, row, d.offset64) + int64_t(chunk) * 64,
                      end = index(d.starts, row + 1, d.offset64);
        const int64_t page = index(d.ids, row, d.page64);
        if (first >= end) continue;
        const int n = med(64, end - first);
        if (n <= 0 || page <= 0 || page >= d.M) continue;
        auto keys = gm<E>(packed)[(int64_t(first) * 2 * hk + hk + head) * 128];
        LB lb(128, n, 2 * hk * 128);
        for (int j = 0; j < n; j += 16) {
            const int nr = med(16, n - j);
            auto src = gm<E>(packed)[(int64_t(first + j) * 2 * hk + head) * 128];
            auto out = gm<float>(gram)[(int64_t(first + j) * 2 * hk + head) * pitch];
            LA la(2 * nr, 128, hk * 128), lc(2 * nr, n, gstride);
            mul(src, la, keys, lb, out, lc, GemmCoord(2 * nr, n, 128));
        }
    }
    sync();
}
}  // namespace mega
