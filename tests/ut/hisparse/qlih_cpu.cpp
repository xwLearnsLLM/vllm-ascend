// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
// Exercise the actual AICPU plan and eviction logic on a CPU.
#include <cassert>
#include <vector>

#include "hisparse_pre_qlih/op_kernel_aicpu/hisparse_pre_qlih.h"
#include "hisparse_post_qlih/op_kernel_aicpu/hisparse_post_qlih.h"

// Two requests in reverse state order, plus graph padding. Host block IDs
// differ from logical pages. The second request fits in hot in its entirety.
static void TestDemandSlots(bool cached = false) {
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

static void TestSampledEviction() {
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

static void TestMixedEviction() {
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

static void TestDemandGeometry() {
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

int main() {
  TestDemandGeometry();
  TestDemandSlots();
  TestDemandSlots(true);
  TestMixedEviction();
  TestSampledEviction();
}
