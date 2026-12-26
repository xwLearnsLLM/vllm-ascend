// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
// Exercise the request reader and FE commit with vLLM's extra scratch row.
#include <cassert>
#include <vector>

#include "hisparse_prepare_plan/op_kernel_aicpu/hisparse_prepare_plan.h"
#include "hisparse_find_evict/op_kernel_aicpu/hisparse_find_evict.h"
#include "hisparse_find_evict_v1/op_kernel_aicpu/hisparse_find_evict_v1.h"

#define __aicore__
#define __gm__
#include "hisparse_fused_quant_lightning_indexer_hit_v1/op_kernel/arch22/qlih_workspace.h"
#include "hisparse_fused_quant_lightning_indexer_hit_v1/op_kernel/arch35/qlih_schedule.h"
#define __ubuf__
#include "hisparse_fused_quant_lightning_indexer_hit_v1/op_kernel/qlih_arch22_plan.h"
#undef __ubuf__
#undef __gm__
#undef __aicore__

// Two overlapping routes, one all-hit route and an independent miss.
// The FE list includes a hit on a different route and a duplicate slot.
static void TestArch22Merge() {
  using namespace qlih22;
  std::vector<int32_t> src(kUnion, -1), slots(kUnion, -1), ids(kUnion), dest(kUnion);
  src[0] = 100;
  src[1] = src[kTop] = 300;
  src[kTop + 1] = 500;
  src[3 * kTop] = 200;
  slots[2 * kTop] = 3;
  slots[2 * kTop + 1] = 7;
  uint32_t used[2]{}, previous[2]{0xFFFFFFFFu, 0xFFFFFFFEu};
  int32_t candidates[] = {3, 5, 5, 7, 63};
  Merge merge{src.data(), slots.data(), ids.data(), dest.data(), used, previous,
              candidates, {2, 2, 0, 1}, 4,          64,          5,    61};
  assert(merge.MarkHits(64));
  int n = merge.MergePrefixes(512);
  assert(n == 4 && ids[0] == 100 && ids[1] == 200 && ids[2] == 300 && ids[3] == 500);
  assert(merge.AssignSteady(n));
  merge.ResolveRanks();
  assert(slots[0] == 5 && slots[3 * kTop] == 63);
  assert(slots[1] == 32 && slots[kTop] == 32 && slots[kTop + 1] == 61);
  assert(slots[2 * kTop] == 3 && slots[2 * kTop + 1] == 7);
  assert(used[0] == 0xA8u && used[1] == 0xA0000001u);
  src[1] = 99;
  assert(merge.MergePrefixes(512) == -1);
}

// Two requests in reverse state order, plus graph padding. Host block IDs
// differ from logical pages. The second request fits in hot in its entirety.
static void TestDemandSlots() {
  constexpr int rows = 3, pages = 18, pitch = 128 * pages, depth = 128, host = 64;
  int starts[] = {0, 4, 5, 5}, ids[] = {0, 0, 0, 0, 1}, lengths[] = {pitch, pitch, 0}, states[] = {1, 0, -1};
  int hot[] = {8, 9, 0}, previousHot[4]{}, previousPages[4] = {-1, -1, -1, -1}, previousSeq[4]{};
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
                          previousHot,
                          previousPages,
                          previousSeq,
                          tables,
                          &valid,
                          ends};
  hisparse_slots::Demand d{depth, pitch, host, tags, inverse, slots, empty, meta};
  auto prepare = [&]() {
#ifdef VLLM_HISPARSE_PREPARE_A3
    assert(hisparse_slots::Prepare(b, d, [](int64_t jobs, auto stage) {
      while (jobs > 0) {
        if (!stage(--jobs)) return false;
      }
      return true;
    }));
#else
    assert(hisparse_slots::Prepare(b, d));
#endif
    for (int i = 0; i < rows; ++i) assert(hisparse_slots::PrepareRow(b, d, i));
    assert(valid == 2 && ends[0] == 4 && ends[1] == 5 && ends[2] == 5 && meta[12] == -1);
  };
  prepare();
  assert(meta[0] == 1 && meta[2] == depth && meta[5] == 256 && meta[11] == 128);
  assert(slots[0] == -2 && slots[256] == -1 && slots[pitch] == -1 && slots[pitch + 128] == -2);
  for (int j = 0; j < depth; ++j) assert(empty[j] == j && tags[depth + j] == -1);
  std::vector<uint16_t> scores(rows * 4 * pitch);
  std::vector<int> src(rows * 32768), dst(rows * 32768);
  int count[] = {128, 128, 0};
  for (int i = 0; i < depth; ++i) {
    src[i] = i;
    src[32768 + i] = 128 + i;
    dst[i] = dst[32768 + i] = i;
    scores[i] = i;
  }
  scores[qlih::demand::POOL_SCORES ? 0 : 3 * pitch] = 999;
  hisparse::demand::Batch fe{rows,
                             rows,
                             pitch,
                             4,
                             depth,
                             host,
                             pages,
                             3,
                             meta,
                             scores.data(),
                             src.data(),
                             dst.data(),
                             count,
                             tables,
                             inverse,
                             tags,
                             reinterpret_cast<uint32_t*>(empty)};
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
  hot[0]++;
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
  assert(meta[8] == depth);  // Rebinding must clear the old request's tags.
  resident[1] = 9;
  slots[pitch + 128] = 123;
  prepare();
  assert(meta[7] == 0 && meta[8] == 0 && meta[11] == 0);
#ifdef VLLM_HISPARSE_PREPARE_A3
  assert(slots[pitch + 128] == 123);
#else
  assert(slots[pitch + 128] == -1);
#endif
  resident[1] = 0;
  prepare();
  assert(slots[pitch + 128] == -2 && meta[8] == depth);
  source[1] = source[0];
  assert(hisparse_slots::Prepare(b, d));
  assert(!hisparse_slots::PrepareRow(b, d, 0));
}

static void TestSampledEviction() {
  // Ring wrap, holes, score ties, and a reserve larger than the live set.
  constexpr int depth = 1024, seq = 4096;
  int meta[] = {0, depth, 0, 1, seq, seq - 128};
  int count = 0, inverse[9]{}, dummy = 0, tags[depth];
  uint32_t scratch[depth];
  std::vector<uint16_t> score(seq);
  for (int i = 1; i <= 8; ++i) inverse[i] = (i - 1) * 128;
  hisparse::demand::Batch fe{1,      1,      seq,    1,      depth,   9,    32,     0, meta, score.data(),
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

static void TestSplitEviction() {
  using namespace hisparse::demand;
  constexpr int cap = 10240, length = 2 * cap, pages = length / 128 + 1;
  int meta[] = {0, cap, 0, 4, length, length}, count = 0, source = 1;
  std::vector<int> tags(cap), inverse(pages), plan(32768);
  std::vector<uint16_t> scores(4 * length, 0);
  std::vector<uint32_t> scratch(cap);
  for (int i = 0; i < cap; ++i) {
    tags[i] = i % 9 ? 128 + i : -1;
    inverse[i / 128 + 1] = i / 128 * 128;
    scores[i] = (i * 7) % 31;
  }
  Batch b{1,
          1,
          length,
          4,
          cap,
          pages,
          1,
          425,
          meta,
          scores.data(),
          plan.data(),
          plan.data(),
          &count,
          &source,
          inverse.data(),
          tags.data(),
          scratch.data(),
          4};
  auto initial = tags;
  assert(Commit(b, 0));
  auto expected = tags;
  for (int workers : {1, 8}) {
    std::copy(initial.begin(), initial.end(), tags.begin());
    int largest = 0;
    assert(Run(
        b,
        [&](int jobs, auto fn) {
          largest = std::max(largest, jobs);
          for (int i = jobs - 1; i >= 0; --i)
            if (!fn(i)) return false;
          return true;
        },
        workers));
    assert(tags == expected);
    assert(largest == (qlih::demand::POOL_SCORES && workers > 1 ? 2 : 1));
  }
}

static void TestMixedEviction() {
  // The same scores are reused for each group. A stale high score in an
  // unused route or past a causal boundary must never protect a victim.
  constexpr int batch = 14, depth = 128, seq = 4096, pages = 33;
  int meta[batch * 6]{}, count[batch]{}, inverse[batch * pages]{}, source[batch]{};
  int tags[batch * depth];
  uint32_t scratch[batch * depth];
  std::vector<uint16_t> score(batch * batch * seq, UINT16_MAX);
  std::vector<int> plan(batch * 32768);
  hisparse::demand::Batch fe{batch,        batch,       seq,         batch, depth,  pages,   1,    1,       meta,
                             score.data(), plan.data(), plan.data(), count, source, inverse, tags, scratch, 4};
  for (int i = 0; i < batch; ++i) {
    const int q = i + 1, row = batch - 1 - i;
    auto* s = meta + 6 * i;
    s[0] = row;
    s[1] = depth;
    s[3] = q;
    s[4] = s[5] = seq;
    inverse[i * pages + 1] = seq - depth;
    auto* keys = score.data() + i * batch * seq;
    for (int j = 0; j < depth; ++j) {
      tags[row * depth + j] = depth + j;
      if (qlih::demand::POOL_SCORES) {
        // All other rows retain poison. Only the first row ranks the slots.
        if (j < depth - q + (q >= 3 ? 2 : 1)) keys[seq - depth + j] = j == 1 ? 1 : 10;
        continue;
      }
      for (int r = 0; r < q; ++r) {
        const int token = seq - depth + j;
        if (token <= seq - q + r) keys[r * seq + token] = j == depth - 1 ? 1 : 10;
      }
    }
    // Token zero within the page is valuable to route zero alone.
    for (int r = 1; r < q; ++r) keys[r * seq + seq - depth] = 0;
  }
  for (int i = 0; i < batch; ++i) {
    assert(hisparse::demand::Commit(fe, i));
    const auto* row = tags + (batch - 1 - i) * depth;
    const int victim = qlih::demand::POOL_SCORES ? 1 : depth - 1;
    for (int j = 0; j < depth; ++j) assert(row[j] == (j == victim ? -1 : depth + j));
  }
}

static void TestDemandGeometry() {
  for (int k : {1, 16, 128, 4096}) {
    const int pages = 32768 / k;
    const int width = pages + 1;
    int starts[] = {0, 14}, ids[15]{}, seq[] = {32768 + k}, states[] = {0};
    int lastPages[] = {-1}, lastSeq[] = {0}, valid = 0, ends[1]{}, meta[6]{};
    std::vector<int> source(width), resident(width, -1), hot(pages), lastHot(pages);
    std::vector<int> tables(3 * width), tags(32768), inverse(width), empty(32768);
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
                                lastHot.data(),
                                lastPages,
                                lastSeq,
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
    starts[1] = 15;
    assert(!hisparse_slots::Prepare(batch, demand));
    starts[1] = 14;
    batch.block = 3;
    assert(!hisparse_slots::Prepare(batch, demand));
  }
}

int main() {
  TestSplitEviction();
  TestDemandGeometry();
  TestDemandSlots();
  TestMixedEviction();
  TestSampledEviction();
  TestArch22Merge();
  // DMA updates to the final count must never share a line with scalar length reads.
  for (uint32_t scoreRoutes : {4U, 5U, 14U}) {
    using namespace MtpC8Workspace;
    assert(ScoreBufferCount(scoreRoutes) == (scoreRoutes == 4 ? 4U : 2U));
    const auto counts = RouteCountOffset(24, 32, 1, scoreRoutes);
    for (uint64_t rows : {1, 2, 3, 4, 5, 24}) {
      const auto last = counts + rows * ROUTE_COUNT_STRIDE * sizeof(int32_t) - 1;
      const auto lengths = counts + RouteCountBytes(rows);
      assert(last / 128 < lengths / 128);
    }
  }
  namespace fe = hisparse::fe;
  // Wide masks use bit 4 for route 5, and causally invisible scores
  // must not make a slot eligible for eviction.
  const int wideSnapshot[] = {fe::kSteady, 0, 1, 14, 20, 4096, (1 << 14) - 1, 20};
  const fe::Snapshot wide(wideSnapshot);
  assert(wide.HasAllScores() && !wide.UseHotKeys());
  std::vector<uint16_t> wideScores(14 * 32, 100);
  wideScores[12 * 32] = 7;
  wideScores[19] = 1;
  wideScores[13 * 32 + 19] = 50;
  assert(fe::ReadScore<14>(wideScores.data(), 32, 20, 0) == 7);
  assert(fe::ReadScore<14>(wideScores.data(), 32, 20, 19) == 50);

  QlihTilingData t{};
  t.poolSize = 4;
  t.poolEpochs = 1;
  t.totalQueryRows = 5;
  t.sourceCapacity = 512;
  const int ends[] = {4, 5};
  const int lengths[] = {256, 128};
  const int rows[] = {2, 3};
  const int reset[] = {1, 0};
  int epochs[] = {7, 8, 9, -1};

  qlih_v1::Request req{};
  assert(!req.Read(1, t, ends, lengths, rows, reset, epochs));
  assert(req.Read(0, t, ends, lengths, rows, reset, epochs));
  assert(req.epoch == 9 && req.q == 4);

  int snapshot[] = {fe::kFill, 2, int(req.epoch), 4, 256, 256, 0, 128};
  int forward[4 * 512]{}, reverse[4 * 256]{}, state[4 * fe::kStateWidth]{};
  int used[4 * 8]{}, counts[4]{}, candidates[4 * fe::kCandidates]{};
  int copies = 128;
  std::vector<int> src(fe::kPlan), dst(fe::kPlan);
  for (int i = 0; i < copies; ++i) src[i] = dst[i] = i;
  fe::Batch batch{1,          4,       512,     256,     snapshot, nullptr,    used,  src.data(),
                  dst.data(), &copies, forward, reverse, state,    candidates, counts};
  fe::ProcessRow(batch, 0);
  assert(state[8] == 9 && state[9] == 1 && state[10] == 128);
  assert(forward[2 * 512 + 127] == 127 && reverse[2 * 256 + 127] == 127);
  assert(forward[2 * 512 + 128] == fe::kNotCached && forward[127] == 0);

  // Admission reuses the same physical pages. A stale append must fail, and
  // a first fill at the new epoch must drop the old request's forward map.
  epochs[2]++;
  assert(req.Read(0, t, ends, lengths, rows, reset, epochs));
  snapshot[2] = int(req.epoch);
  snapshot[0] = fe::kAppend;
  copies = 0;
  fe::ProcessRow(batch, 0);
  assert(state[9] < 0);
  snapshot[0] = fe::kFill;
  copies = 128;
  for (int i = 0; i < copies; ++i) src[i] = 128 + i;
  fe::ProcessRow(batch, 0);
  assert(state[8] == 10 && state[9] == 1);
  assert(forward[2 * 512 + 127] == fe::kNotCached && reverse[2 * 256 + 127] == 255);

  t.poolEpochs = 0;
  assert(req.Read(0, t, ends, lengths, rows, reset, epochs) && req.epoch == 7);
}
