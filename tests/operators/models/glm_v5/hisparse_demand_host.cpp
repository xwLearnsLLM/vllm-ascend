// SPDX-License-Identifier: Apache-2.0
// Exercise the production AICPU algorithms with ordinary host pointers.
#include "hisparse_pre_qlih/op_kernel_aicpu/hisparse_pre_qlih.h"
#include "hisparse_post_qlih/op_kernel_aicpu/hisparse_post_qlih.h"
#include <cassert>
#include <numeric>
#include <vector>

static void RoundTrip(int block, int routes, int nullPage)
{
    using namespace hisparse_slots;
    const int width = 2;
    const int pitch = std::max(128, width * block);
    const int depth = std::max(128, block);
    int starts[] = {0, routes, routes}, requests[14] = {}, lengths[] = {block + routes, 0}, states[] = {1, -1};
    int source[] = {1, 0, -88, 0, 0}, resident[] = {0, 0, -88, nullPage, 3}, hot[] = {5, -88, 0};
    int tables[12] = {}, valid = 0, ends[2] = {};
    int inverse[6] = {}, meta[12] = {};
    std::vector<int> tags(2 * depth, -7), empty(2 * depth);
    std::vector<int16_t> slots(2 * pitch);
    Batch b{
        2,           2,      routes, width, 2,     starts,  requests, lengths, states, {source, 2, 3}, {resident, 2, 3},
        {hot, 1, 2}, tables, &valid, ends,  block, nullPage};
    Demand d{depth, pitch, 3, tags.data(), inverse, slots.data(), empty.data(), meta};
    auto prepare = [&]() { assert(Prepare(b, d) && PrepareRow(b, d, 0) && PrepareRow(b, d, 1)); };
    prepare();
    assert(valid == 1 && ends[0] == routes && ends[1] == routes && meta[6] == -1);
    assert(tables[0] == 1 && tables[4] == nullPage && tables[5] == 6 && tables[8] == 10);
    assert(meta[0] == 1 && meta[1] == block && meta[2] == block && meta[3] == routes && meta[5] == block);
    assert(inverse[1] == 0 && slots[0] == -2 && slots[block] == -1 && tags[0] == -7);
    std::vector<int> src(32768), dst(32768);
    int count = 1;
    std::vector<uint16_t> scores(pitch);
    std::vector<uint32_t> scratch(depth);
    hisparse::demand::Batch fe{1,      2,       pitch,         depth,          3,          width,
                               0,      meta,    scores.data(), src.data(),     dst.data(), &count,
                               tables, inverse, tags.data(),   scratch.data(), 3,          block};
    assert(hisparse::demand::Commit(fe, 0) && tags[depth] == block);
    prepare();
    assert(slots[0] == 0 && meta[2] == block - 1);
    hot[0] = 6;
    tags[depth] = -1;  // The caller invalidates tags when reusing physical storage.
    prepare();
    assert(slots[0] == -2 && tags[depth] == -1);
    starts[1] = starts[2] = 15;
    b.tokenRows = 15;
    assert(!Prepare(b, d));
}

static void Evict(int routes, int group)
{
    constexpr int depth = 32768, length = depth + 128;
    int meta[] = {0, depth, 0, routes, length, length}, count = 0;
    std::vector<int> tags(depth), inverse(length / 128 + 1), pages(length / 128), plan(32768);
    std::iota(tags.begin(), tags.end(), 128);
    for (int i = 1; i <= length / 128; ++i) inverse[i] = (i - 1) * 128;
    std::vector<uint16_t> scores(length, 0);
    std::vector<uint32_t> scratch(depth);
    for (int i = 0; i < depth; ++i) scores[i] = depth - i;
    hisparse::demand::Batch b{1,
                              1,
                              length,
                              depth,
                              int(inverse.size()),
                              int(pages.size()),
                              2,
                              meta,
                              scores.data(),
                              plan.data(),
                              plan.data(),
                              &count,
                              pages.data(),
                              inverse.data(),
                              tags.data(),
                              scratch.data(),
                              group,
                              128};
    auto serial = [](int jobs, auto task) {
        for (int i = 0; i < jobs; ++i)
            if (!task(i)) return false;
        return true;
    };
    assert(hisparse::demand::Run(b, serial));
    assert(std::count(tags.begin(), tags.end(), -1) == 2);
    if (group >= 3) assert(tags[depth - 1] == -1 && tags[depth - 2] == -1 && tags[0] == 128);
}

// Two requests in reverse state order, plus graph padding. Host block IDs
// differ from logical pages. The second request fits in hot in its entirety.
static void TestDemandSlots(bool cached = false)
{
    constexpr int rows = 3, pages = 18, pitch = 128 * pages, depth = 128, host = 64;
    int starts[] = {0, 4, 5, 5}, ids[] = {0, 0, 0, 0, 1}, lengths[] = {pitch, pitch, 0}, states[] = {1, 0, -1};
    int hot[] = {8, 9, 0};
    int source[rows * pages]{}, resident[rows * pages]{}, tables[3 * rows * pages]{}, valid = 0, ends[rows]{};
    std::fill_n(resident, rows * pages, 1);
    for (int j = 0; j < pages; ++j) {
        source[j] = 50 - j;
        source[pages + j] = j + 2;
    }
    resident[pages] = resident[pages + 1] = resident[1] = 0;
    int tags[rows * depth]{}, inverse[rows * host]{}, empty[rows * depth]{}, meta[rows * 6]{};
    int16_t slots[rows * pitch]{};
    hisparse_slots::Batch b{rows,
                            rows,
                            5,
                            pages,
                            1,
                            starts,
                            ids,
                            lengths,
                            states,
                            {source, pages, pages},
                            {resident, pages, pages},
                            {hot, 1, 1},
                            tables,
                            &valid,
                            ends};
    hisparse_slots::Demand d{depth, pitch, host, tags, inverse, slots, empty, meta};
    std::fill_n(tags, rows * depth, -1);
    std::vector<int> projection(rows * (depth + 3), -1);
    if (cached) d.projection = projection.data();
    auto prepare = [&]() {
        assert(hisparse_slots::Prepare(b, d));
        for (int i = 0; i < rows; ++i) assert(hisparse_slots::PrepareRow(b, d, i));
        assert(valid == 2 && ends[0] == 4 && ends[1] == 5 && ends[2] == 5 && meta[12] == -1);
    };
    prepare();
    assert(meta[0] == 1 && meta[2] == depth && meta[5] == 256 && meta[11] == 128);
    assert(slots[0] == -2 && slots[256] == -1 && slots[pitch] == -1 && slots[pitch + 128] == -2);
    for (int j = 0; j < depth; ++j) assert(empty[j] == j && tags[depth + j] == -1);
    std::vector<uint16_t> scores(rows * pitch);
    std::vector<int> src(rows * 32768), dst(rows * 32768);
    int count[] = {128, 128, 0};
    for (int i = 0; i < depth; ++i) {
        src[i] = i;
        src[32768 + i] = 128 + i;
        dst[i] = dst[32768 + i] = i;
        scores[i] = i;
    }
    scores[0] = 999;
    hisparse::demand::Batch fe{
        rows,          rows,       pitch,      depth, host,   pages,   3,    meta,
        scores.data(), src.data(), dst.data(), count, tables, inverse, tags, reinterpret_cast<uint32_t*>(empty)};
    for (int i = 0; i < rows; ++i) assert(hisparse::demand::Commit(fe, i));
    prepare();
    assert(meta[2] == 3 && slots[0] == 0 && empty[0] == 1 && empty[1] == 2 && empty[2] == 3);
    assert(meta[8] == 0 && slots[pitch + 128] == 0 && tags[0] == 3 * 128);
    count[0] = -1;
    assert(!hisparse::demand::Commit(fe, 0));
    count[0] = 1;
    src[0] = 129;
    dst[0] = 1;
    fe.target = 0;
    assert(hisparse::demand::Commit(fe, 0));
    prepare();
    assert(slots[129] == 1 && meta[2] == 2);
    // Swap two tokens, invalidate another through the native Host tags, then
    // move it to a lower slot. The old projection must never leak a false hit.
    std::swap(tags[depth], tags[depth + 1]);
    tags[depth + 4] = -1;
    prepare();
    assert(slots[129] == 0 && slots[0] == 1 && slots[4] == -2);
    assert(meta[2] == 3 && empty[0] == 2 && empty[1] == 3 && empty[2] == 4);
    tags[depth + 2] = tags[depth + 5];
    tags[depth + 5] = -1;
    prepare();
    assert(slots[5] == 2 && slots[4] == -2);
    std::swap(source[0], source[1]);  // Same number of offloaded pages, different map.
    prepare();
    assert(slots[1] == 0 && slots[128] == 1 && slots[133] == 2 && slots[5] == -2);
    std::swap(source[0], source[1]);
    prepare();
    lengths[0] -= 3;
    prepare();
    assert(meta[2] == 3);  // A shorter resident tail does not change ownership.
    slots[pitch - 1] = -9;
    lengths[0] += 3;
    prepare();
    assert(slots[pitch - 1] == -1);
    hot[0]++;
    std::fill_n(tags + depth, depth, -1);  // Reassignment invalidates native tags before dispatch.
    prepare();
    assert(meta[2] == depth && meta[8] == 0);
    // FULL graphs can replay with an unbound last request even when Q > 0.
    states[1] = -1;
    assert(hisparse_slots::Prepare(b, d));
    assert(valid == 1 && ends[1] == 4 && ends[2] == 4);
    for (int i = 1; i < rows; ++i) {
        assert(meta[i * 6] == -1);
        for (int j = 1; j < 6; ++j) assert(meta[i * 6 + j] == 0);
    }
    assert(!hisparse::demand::Commit(fe, 1));  // Stale copy count.
    count[1] = 0;
    assert(hisparse::demand::Commit(fe, 1));
    states[1] = 0;
    ids[4] = -1;
    assert(hisparse_slots::Prepare(b, d) && valid == 1);
    ids[4] = 1;
    starts[3] = 6;
    assert(!hisparse_slots::Prepare(b, d));
    starts[3] = 5;
    starts[0] = 1;
    assert(!hisparse_slots::Prepare(b, d));
    starts[0] = 0;
    prepare();
    assert(meta[8] == 0 && slots[pitch + 128] == 0);  // Returning after an idle step.
    std::fill_n(tags, depth, -1);                     // New owner, identical host and Hot page IDs.
    prepare();
    assert(meta[8] == depth && slots[pitch + 128] == -2);
    source[1] = source[0];
    assert(hisparse_slots::Prepare(b, d));
    assert(!hisparse_slots::PrepareRow(b, d, 0));
}

static void TestSampledEviction()
{
    // Ring wrap, holes, score ties, and a reserve larger than the live set.
    constexpr int depth = 1024, seq = 4096;
    int meta[] = {0, depth, 0, 1, seq, seq - 128};
    int count = 0, inverse[9]{}, dummy = 0, tags[depth];
    uint32_t scratch[depth];
    std::vector<uint16_t> score(seq);
    for (int i = 1; i <= 8; ++i) inverse[i] = (i - 1) * 128;
    hisparse::demand::Batch fe{1,      1,      seq,    depth,  9,       32,   0,      meta, score.data(),
                               &dummy, &dummy, &count, &dummy, inverse, tags, scratch};
    for (int size : {1, 2, 3, 4}) {
        fe.groupSize = size;
        for (int length : {seq - 1, seq - 3, seq}) {
            meta[4] = length;
            for (int need : {1, 64, 129, 256, 512}) {
                for (int i = 0; i < depth; ++i) {
                    tags[i] = i % 2 ? i + 128 : -1;
                    score[i] = (i * 31) % 17;
                }
                meta[2] = depth / 2;
                fe.target = depth / 2 + need;
                std::vector<std::pair<int, int>> pool;
                const int begin = (uint32_t(length) * 0x9e3779b9U) % depth;
                for (int i = 0; i < depth; ++i) {
                    int pos = (begin + i) % depth;
                    if (tags[pos] >= 0) pool.emplace_back(score[pos], pos);
                    if (size < 3 && int(pool.size()) == std::max(256, 2 * need)) break;
                }
                std::sort(pool.begin(), pool.end());
                assert(hisparse::demand::Commit(fe, 0));
                assert(std::count(tags, tags + depth, -1) == fe.target);
                for (int i = 0; i < need; ++i) assert(tags[pool[i].second] == -1);
            }
        }
    }
}

static void TestMixedEviction()
{
    // Each request ranks victims using a single score row, independent of Q.
    constexpr int batch = 14, depth = 128, seq = 4096, pages = 33;
    int meta[batch * 6]{}, count[batch]{}, inverse[batch * pages]{}, source[batch]{};
    int tags[batch * depth];
    uint32_t scratch[batch * depth];
    std::vector<uint16_t> score(batch * seq, UINT16_MAX);
    std::vector<int> plan(batch * 32768);
    hisparse::demand::Batch fe{batch,       batch,       seq,   depth,  pages,   1,    1,       meta, score.data(),
                               plan.data(), plan.data(), count, source, inverse, tags, scratch, 4};
    for (int i = 0; i < batch; ++i) {
        const int q = i + 1, row = batch - 1 - i;
        auto* s = meta + 6 * i;
        s[0] = row;
        s[1] = depth;
        s[3] = q;
        s[4] = s[5] = seq;
        inverse[i * pages + 1] = seq - depth;
        auto* keys = score.data() + i * seq;
        for (int j = 0; j < depth; ++j) {
            tags[row * depth + j] = depth + j;
            if (j < depth - q + (q >= 3 ? 2 : 1)) keys[seq - depth + j] = j == 1 ? 1 : 10;
        }
    }
    for (int i = 0; i < batch; ++i) {
        assert(hisparse::demand::Commit(fe, i));
        const auto* row = tags + (batch - 1 - i) * depth;
        const int victim = 1;
        for (int j = 0; j < depth; ++j) assert(row[j] == (j == victim ? -1 : depth + j));
    }
}

static void TestLargeQ1Sample()
{
    using namespace hisparse::demand;
    constexpr int rows = 32, depth = 1024, seq = 4098, pages = 9;
    std::vector<int> meta(rows * contract::META_WIDTH), count(rows), inverse(rows * pages);
    std::vector<int> plan(rows * qlih::PLAN_CAPACITY), source(rows), tags(rows * depth);
    std::vector<uint16_t> scores(rows * seq, 40000);
    std::vector<uint32_t> scratch(rows * depth);
    Batch b{rows,          rows,           seq,           depth,         pages,       1,
            131,           meta.data(),    scores.data(), plan.data(),   plan.data(), count.data(),
            source.data(), inverse.data(), tags.data(),   scratch.data()};
    for (int i = 0; i < rows; ++i) {
        auto* s = meta.data() + i * contract::META_WIDTH;
        s[0] = i;
        s[1] = depth;
        s[2] = 2;
        s[3] = 1;
        s[4] = s[5] = seq;
        for (int p = 1; p < pages; ++p) inverse[i * pages + p] = (p - 1) * 128;
        for (int j = 0; j < depth; ++j) tags[i * depth + j] = j + 128;
        tags[i * depth + 5] = tags[i * depth + 900] = -1;
        scores[i * seq + 600] = 0;  // Outside the wrapped sample.
    }
    b.groupSize = 3;
    assert(!PrefetchSampledQ1(b));
    for (int group : {1, 2}) {
        b.groupSize = group;
        meta[0] = -1;
        assert(!PrefetchSampledQ1(b));
        meta[0] = 0;
        assert(PrefetchSampledQ1(b));
        auto expected = tags;
        b.tags = expected.data();
        for (int i = 0; i < rows; ++i) assert(Commit(b, i));
        auto actual = tags;
        b.tags = actual.data();
        assert(Run(b, [](int n, auto task) {
            for (int i = n - 1; i >= 0; --i)
                if (!task(i)) return false;
            return true;
        }));
        assert(actual == expected);
    }
}

static void TestQ1FullScan()
{
    // Graph padding must not force slot sharding. With a second, wider request
    // the same Q1 row must produce identical victims across three slot shards.
    constexpr int rows = 3, depth = 12288, seq = 16384, pages = seq / 128 + 1;
    int meta[] = {1, depth, 1, 1, seq, seq, 0, depth, 1, 1, seq, seq, -1, 0, 0, 0, 0, 0};
    int counts[rows]{}, inverse[rows * pages]{}, source[rows]{};
    std::vector<int> plan(rows * qlih::PLAN_CAPACITY), tags(rows * depth, -1);
    std::vector<uint16_t> scores(rows * seq, 40000);
    std::vector<uint32_t> scratch(rows * depth);
    hisparse::demand::Batch batch{
        rows,   rows,   seq,     depth,       pages,          1, 4, meta, scores.data(), plan.data(), plan.data(),
        counts, source, inverse, tags.data(), scratch.data(), 3};
    for (int i = 0; i < 2; ++i) {
        for (int p = 1; p < pages; ++p) inverse[i * pages + p] = (p - 1) * 128;
        scores[i * seq + depth - 1 - i] = 0;
    }
    for (int q : {1, 7}) {
        meta[qlih::demand::META_WIDTH + qlih::demand::QUERY_COUNT] = q;
        for (int i = 0; i < 2; ++i)
            for (int j = 1; j < depth; ++j) tags[i * depth + j] = j + 128;
        std::vector<int> jobs;
        auto parallel = [&](int n, auto task) {
            jobs.push_back(n);
            for (int i = n - 1; i >= 0; --i)
                if (!task(i)) return false;
            return true;
        };
        assert(hisparse::demand::Run(batch, parallel));
        assert(jobs == (q == 1 ? std::vector<int>{rows} : std::vector<int>{rows, rows * 3, rows}));
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < depth; ++j) {
                const bool empty = j <= 2 || j == depth - 1 - i;
                assert(tags[(1 - i) * depth + j] == (empty ? -1 : j + 128));
            }
        }
    }
}

static void TestDemandGeometry()
{
    for (int n : {0, 1, 31, 32, 33, 127, 128, 129}) {
        std::vector<int16_t> slots(n + 2, 7);
        hisparse_slots::FillSlots(slots.data() + 1, n, hisparse_slots::kMiss);
        assert(slots.front() == 7 && slots.back() == 7);
        for (int i = 1; i <= n; ++i) assert(slots[i] == hisparse_slots::kMiss);
    }
    for (int k : {1, 16, 128, 4096}) {
        const int pages = 32768 / k;
        const int width = pages + 1;
        int starts[] = {0, 14}, ids[15]{}, seq[] = {32768 + k}, states[] = {0};
        int valid = 0, ends[1]{}, meta[6]{};
        std::vector<int> source(width), resident(width, -1), hot(pages);
        std::vector<int> tables(3 * width), tags(32768, -1), inverse(width), empty(32768);
        std::vector<int16_t> slots(32768 + ((k + 127) / 128) * 128);
        for (int i = 0; i < pages; ++i) source[i] = hot[i] = i + 1;
        resident.back() = 0;  // With a -1 sentinel, physical page zero is valid.
        hisparse_slots::Batch batch{1,
                                    1,
                                    15,
                                    width,
                                    2,
                                    starts,
                                    ids,
                                    seq,
                                    states,
                                    {source.data(), width, width},
                                    {resident.data(), width, width},
                                    {hot.data(), pages, pages},
                                    tables.data(),
                                    &valid,
                                    ends,
                                    k,
                                    -1};
        hisparse_slots::Demand demand{32768,          int(slots.size()), width,        tags.data(),
                                      inverse.data(), slots.data(),      empty.data(), meta};
        assert(hisparse_slots::Prepare(batch, demand) && hisparse_slots::PrepareRow(batch, demand, 0));
        assert(valid == 1 && ends[0] == 14 && meta[2] == 32768 && empty.back() == 32767);
        assert(tables[width] == -1 && tables[2 * width] == 2 && slots[32768] == -1);
        tags.back() = k;
        assert(hisparse_slots::Prepare(batch, demand) && hisparse_slots::PrepareRow(batch, demand, 0));
        assert(slots[0] == 32767 && meta[2] == 32767);
        if (k > 1) {
            // The final physical row is padding, even though it has a valid page ID.
            demand.depth = 32767;
            empty.back() = -99;
            assert(hisparse_slots::Prepare(batch, demand) && hisparse_slots::PrepareRow(batch, demand, 0));
            assert(meta[1] == 32767 && meta[2] == 32767 && slots[0] == hisparse_slots::kMiss);
            assert(empty.back() == -99);
        }
        starts[1] = 15;
        assert(!hisparse_slots::Prepare(batch, demand));
        starts[1] = 14;
        batch.block = 3;
        assert(!hisparse_slots::Prepare(batch, demand));
    }
}

int main()
{
    TestDemandGeometry();
    TestDemandSlots();
    TestDemandSlots(true);
    TestMixedEviction();
    TestSampledEviction();
    TestQ1FullScan();
    TestLargeQ1Sample();

    RoundTrip(1, 1, -1);
    RoundTrip(128, 14, 0);
    RoundTrip(4096, 5, -1);
    for (int q = 1; q <= 14; ++q) {
        Evict(q, 3);
        Evict(q, 1);
    }
}
