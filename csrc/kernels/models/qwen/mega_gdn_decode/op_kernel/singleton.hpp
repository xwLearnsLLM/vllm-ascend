#pragma once
namespace mega {
// Locate the only token even when zero-length slots surround its request.
__aicore__ inline int64_t singlePage(const MegaArgs& d)
{
    if (d.N == 1) return index(d.ids, 0, d.page64);
    int lo = 0, hi = d.N;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (index(d.starts, mid + 1, d.offset64) == 0)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo < d.N ? index(d.ids, lo, d.page64) : 0;
}
template <class Args>
__aicore__ inline void singleHistory(const Args& d, uint64_t raw, int id, int workers, int64_t p = -1)
{
    if (p == -1) p = singlePage(d);
    if (p <= 0 || p >= d.M) return;
    constexpr int B = 128;
    auto history = gm<bf>(d.history)[historyPage(d, p)];
    auto tape = local<bf>(0, 3 * B);
    for (int col = id * B; col < d.C; col += workers * B) {
        readRows(tape, history[d.C + col], 2, B, d.C);
        load(tape[2 * B], gm<bf>(raw)[col], B);
        sync();
        writeRows(history[col], tape, 3, B, d.C);
    }
}
#include "resident_singleton.hpp"
}  // namespace mega
