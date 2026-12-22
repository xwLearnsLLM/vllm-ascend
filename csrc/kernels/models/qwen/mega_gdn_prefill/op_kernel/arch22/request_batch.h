// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once
namespace mega_gdn {
namespace request_batch {
// Bounds local descriptors for one group. Larger batches stream through the same pipeline.
struct BatchWindow {
    // offset indexes dense projections; chunkOffset and endRow bound the request's valid tiled rows.
    uint32_t size, totalRows, chunkRows;
    uint32_t start[kMaxBatchRequests], rows[kMaxBatchRequests], offset[kMaxBatchRequests],
        chunkOffset[kMaxBatchRequests], endRow[kMaxBatchRequests];
    uint64_t slot[kMaxBatchRequests];
    bool warm[kMaxBatchRequests];
};
struct BatchCursor {
    uint32_t first, end, row, rowsPerRequest, longest;
};

__aicore__ inline BatchWindow NextWindow(const BlockArgs& args, const BlockTiling& t, BatchCursor& cursor)
{
    BatchWindow current{};
    auto starts = GlobalView<int32_t>(args.starts), slots = GlobalView<int32_t>(args.indices);
    auto initial = GlobalView<uint8_t>(args.initial);
    while (current.size == 0) {
        if (cursor.row >= cursor.longest) {
            cursor.first = cursor.end;
            if (cursor.first == t.requests) return current;
            // Balance the number of descriptors across groups, including the last group.
            const uint32_t remaining = t.requests - cursor.first;
            const uint32_t groups = (remaining + kMaxBatchRequests - 1) / kMaxBatchRequests;
            const uint32_t count = (remaining + groups - 1) / groups;
            cursor.longest = 0;
            cursor.row = 0;
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t req = cursor.end++;
                const uint32_t length = static_cast<uint32_t>(starts.GetValue(req + 1) - starts.GetValue(req));
                if (length > cursor.longest) cursor.longest = length;
            }
            if (!cursor.longest) continue;
            const uint32_t groupRows =
                static_cast<uint32_t>(starts.GetValue(cursor.end) - starts.GetValue(cursor.first));
            cursor.rowsPerRequest =
                groupRows <= t.workspace.rows ? cursor.longest : t.workspace.rows / (count * kChunkRows) * kChunkRows;
        }
        for (uint32_t req = cursor.first; req < cursor.end; ++req) {
            const uint32_t start = static_cast<uint32_t>(starts.GetValue(req));
            const uint32_t length = static_cast<uint32_t>(starts.GetValue(req + 1)) - start;
            if (cursor.row >= length) continue;
            const uint32_t i = current.size++, remaining = length - cursor.row;
            current.start[i] = start + cursor.row;
            current.rows[i] = remaining < cursor.rowsPerRequest ? remaining : cursor.rowsPerRequest;
            current.offset[i] = current.totalRows;
            current.chunkOffset[i] = current.chunkRows;
            current.endRow[i] = current.chunkRows + current.rows[i];
            current.chunkRows += (current.rows[i] + kChunkRows - 1) / kChunkRows * kChunkRows;
            current.slot[i] = static_cast<uint64_t>(slots.GetValue(req));
            current.warm[i] = cursor.row != 0 || initial.GetValue(req);
            current.totalRows += current.rows[i];
        }
        cursor.row += cursor.rowsPerRequest;
    }
    return current;
}

__aicore__ inline bool CanBatch(const BlockTiling& t)
{
    // A pair uses the per-request time split regardless of where its packed boundary falls.
    return t.valueHeads == 24 && (t.quantMask & 7) == 7 && t.requests > 2 && t.tokens >= 1024 && t.cubeCores <= 32;
}
__aicore__ inline uint32_t ContiguousEnd(const BatchWindow& window, uint32_t first, uint32_t end)
{
    uint32_t next = first + 1;
    while (next < end && window.start[next - 1] + window.rows[next - 1] == window.start[next]) ++next;
    return next;
}
__aicore__ inline void QuantizeRequests(const BlockArgs& a, const BlockTiling& t, const BatchWindow& current,
                                        GM_ADDR xq, GM_ADDR xs, uint32_t worker, uint32_t coreCount, uint32_t first = 0,
                                        uint32_t end = kMaxBatchRequests)
{
    uint32_t h = t.hidden;
    end = end < current.size ? end : current.size;
    while (first < end) {
        const uint32_t next = ContiguousEnd(current, first, end);
        const uint32_t rows = current.start[next - 1] + current.rows[next - 1] - current.start[first];
        QuantizeInput(a.x + 2UL * current.start[first] * h, xq + current.offset[first] * h,
                      xs + 4 * current.offset[first], rows, h, worker, coreCount);
        first = next;
    }
}
__aicore__ inline void ConvolveRequests(const BlockArgs& a, const BlockTiling& t, const BatchWindow& current,
                                        GM_ADDR qp, GM_ADDR xs, GM_ADDR qkv, uint32_t first, uint32_t last,
                                        uint32_t worker, uint32_t coreCount)
{
    uint32_t z = t.valueHeads * 128, c = (2 * t.keyHeads + t.valueHeads) * 128;
    for (uint32_t i = first; i < last; ++i) {
        uint32_t off = current.offset[i];
        auto hist = a.convCache + 2UL * current.slot[i] * t.convSlotStride;
        PrepareConv(qp + 4UL * off * (c + z), xs + 4 * off, a.qkvzScale, a.convWeight, a.convCache, hist, hist,
                    qkv + 2UL * current.chunkOffset[i] * c, t, current.slot[i], current.rows[i], true, current.warm[i],
                    worker, coreCount);
    }
}
__aicore__ inline void UpdateRequestStates(const BlockArgs& a, GM_ADDR ws, GM_ADDR beta, const BlockTiling& t,
                                           const BatchWindow& current, uint32_t coreCount)
{
    using namespace paired;
    const auto& w = t.workspace;
    uint32_t v = t.valueHeads, k = t.keyHeads, core = GetBlockIdx(), sub = 0;
    if ASCEND_IS_AIV {
        core /= GetSubBlockNum();
        sub = GetSubBlockIdx();
    }

    for (uint32_t firstTask = 2 * core; firstTask < current.size * v; firstTask += 2 * coreCount) {
        uint32_t count = 2, longestRequest = 0;
        Slice slices[2];
        uint32_t requests[2];
        for (uint32_t l = 0; l < count; ++l) {
            uint32_t task = firstTask + l, i = task / v, h = task % v, worker = 2 * core + l;
            slices[l] = {h, 0, d, l, worker};
            requests[l] = i;
            if (current.rows[i] > longestRequest) longestRequest = current.rows[i];
            if ASCEND_IS_AIV {
                slices[l].start = sub * d / 2;
                slices[l].width = d / 2;
                linear::Open(a.ssmCache + 4UL * (current.slot[i] * t.ssmSlotStride + h * d * d),
                             ws + w.splitMirror + 2UL * worker * d * d, current.warm[i], slices[l]);
            }
        }
        for (uint32_t off = 0; off < longestRequest; off += b) {
            for (uint32_t l = 0; l < count; ++l) {
                uint32_t i = requests[l];
                if (off >= current.rows[i]) continue;
                uint32_t j = (current.chunkOffset[i] + off) / b,
                         n = current.rows[i] - off < b ? current.rows[i] - off : b;
                if ASCEND_IS_AIC {
                    if (n == b && slices[0].head / (v / k) == slices[1].head / (v / k)) {
                        if (!l)
                            PredictSiblings(ws + w.activations, ws + w.splitMirror + 4UL * core * d * d,
                                            ws + w.predictions, j, slices[0].head, k, v, false);
                    } else
                        Predict(ws + w.activations, ws + w.splitMirror, ws + w.predictions, j, n, k, v, slices[l]);
                } else
                    Solve(ws + w.activations, ws + w.decays, beta, ws + w.predictions, ws + w.innovations, j, n, k, v,
                          slices[l]);
            }
            for (uint32_t l = 0; l < count; ++l) {
                uint32_t i = requests[l];
                if (off >= current.rows[i]) continue;
                uint32_t j = (current.chunkOffset[i] + off) / b,
                         n = current.rows[i] - off < b ? current.rows[i] - off : b, worker = slices[l].StateHead();
                if ASCEND_IS_AIC
                    UpdateProducts(ws + w.innovations, ws + w.coefficients, ws + w.weighted, ws + w.localOutput,
                                   ws + w.splitDelta, j, n, v, slices[l]);
                else
                    linear::Commit(a.ssmCache + 4UL * (current.slot[i] * t.ssmSlotStride + slices[l].head * d * d),
                                   ws + w.splitMirror + 2UL * worker * d * d, ws + w.splitDelta + 4UL * worker * d * d,
                                   n, off + n == current.rows[i], slices[l]);
            }
        }
        if ASCEND_IS_AIC
            for (uint32_t l = 0; l < count; ++l) CrossCoreWaitFlag(slices[l].Flag(3));
    }
}
__aicore__ inline void RunBatched(const BlockArgs& a, GM_ADDR ws, const BlockTiling& t)
{
    const auto& w = t.workspace;
    uint32_t R = w.rows, v = t.valueHeads, k = t.keyHeads, z = v * 128, c = (2 * k + v) * 128, h = t.hidden;
    uint32_t worker = GetBlockIdx(), workers = t.cubeCores;
    if ASCEND_IS_AIV
        workers *= 2;
    auto xq = ws + w.xq, qp = ws + w.projections, bp = qp + 4UL * R * (c + z), qkv = ws + w.activations,
         Z = qkv + 2UL * w.chunkRows * c;
    auto g = ws + w.gates, beta = g + 4UL * w.chunkRows * v;
    BatchCursor cursor{};
    BatchWindow current = NextWindow(a, t, cursor);
    if ASCEND_IS_AIV {
        QuantizeRequests(a, t, current, xq, ws + w.xs, worker, workers);
        PackBA(a.baWeight, ws + w.baPacked, h, 2 * v, worker, workers);
    }
    WindowBarrier();
    // A single window consumes the original QKVZ weight in one dense projection.
    // Streaming windows reuse the packed weight after the first request.
    const bool streaming = current.totalRows < t.tokens;
    const uint32_t firstRows = streaming ? current.rows[0] : current.totalRows;
    if ASCEND_IS_AIC
        ProjectRows<bfloat16_t>(a.x, xq, a.qkvzWeight, qp, firstRows, h, c + z, true);
    else {
        if (streaming) PackWeight(a.qkvzWeight, ws + w.packQW, h, c + z, true, worker, workers);
        if (w.packedO) PackWeight(a.oWeight, ws + w.packedO, z, h, true, worker, workers);
    }
    WindowBarrier();
    if (streaming && current.size > 1) {
        if ASCEND_IS_AIC
            PackedProjection(a.x, xq + firstRows * h, ws + w.packQW, qp + 4UL * firstRows * (c + z),
                             current.totalRows - firstRows, h, c + z, true);
        else
            ConvolveRequests(a, t, current, qp, ws + w.xs, qkv, 0, 1, worker, workers);
        WindowBarrier();
    }
    if ASCEND_IS_AIC
        NarrowBA(a.x, xq, a.baWeight, ws + w.baPacked, bp, current.totalRows, h, 2 * v, true);
    else {
        ConvolveRequests(a, t, current, qp, ws + w.xs, qkv, streaming && current.size > 1 ? 1 : 0, current.size, worker,
                         workers);
        StoreZ(qp, ws + w.xs, a.qkvzScale, Z, current.totalRows, t, worker, workers);
    }
    WindowBarrier();
    uint32_t quantizedRequests = 0;
    for (uint32_t bank = 0; current.size; bank ^= 1) {
        auto xs = ws + w.xs + bank * 4 * R, nextXs = ws + w.xs + (1 - bank) * 4 * R;
        BatchWindow next = NextWindow(a, t, cursor);
        ChunkRows map{current.endRow, current.chunkOffset, current.offset};
        if ASCEND_IS_AIC
            ChunkGrams(qkv, ws + w.gram, current.chunkRows, k, v, worker, workers, map);
        else {
            PrepareGates(bp, xs, a.baScale, a.aLog, a.dtBias, g, beta, t, current.chunkRows, worker, workers, map);
            QuantizeRequests(a, t, next, xq, nextXs, worker, workers, quantizedRequests);
        }
        WindowBarrier();
        uint32_t lead = next.size > 2 ? 2 : 0, front = lead ? next.offset[lead] : 0;
        if ASCEND_IS_AIC {
            if (next.size) NarrowBA(a.x, xq, a.baWeight, ws + w.baPacked, bp, next.totalRows, h, 2 * v, true);
            if (front) PackedProjection(a.x, xq, ws + w.packQW, qp, front, h, c + z, true);
        } else
            ChunkCoefficients(ws + w.gram, g, beta, ws + w.coefficients, ws + w.decays, current.chunkRows, k, v, worker,
                              workers, qkv, ws + w.weighted, map);
        WindowBarrier();
        // Reserve workers only when the maximum recurrence depth per owner stays the same.
        // UpdateRequestStates dispatches 2 value-head tasks per Cube core per wave.
        const uint32_t tasks = current.size * v;
        const uint32_t lanes = 2U * t.cubeCores;
        const uint32_t waves = (tasks + lanes - 1U) / lanes;
        const uint32_t needed = (tasks + 2U * waves - 1U) / (2U * waves);
        constexpr uint32_t sideRows = 256;
        const uint32_t side = next.totalRows > front + sideRows && t.cubeCores > needed ? (t.cubeCores - needed) : 0U;
        const uint32_t active = t.cubeCores - side;
        uint32_t owner = GetBlockIdx();
        if ASCEND_IS_AIV
            owner /= GetSubBlockNum();
        if (owner < active)
            UpdateRequestStates(a, ws, beta, t, current, active);
        else if ASCEND_IS_AIC
            ProjectOnSubset<Catlass::layout::zN, 256, 128>(xq + front * h, ws + w.packQW, qp + 4UL * front * (c + z),
                                                           sideRows, c + z, h, owner - active, side);
        if (side) front += sideRows;
        WindowBarrier();
        if ASCEND_IS_AIC {
            if (next.size)
                PackedProjection(a.x, xq + front * h, ws + w.packQW, qp + 4UL * front * (c + z), next.totalRows - front,
                                 h, c + z, true);
        } else {
            for (uint32_t base = worker * 8; base < current.chunkRows; base += workers * 8) {
                const uint32_t j = base / kChunkRows, rr = base % kChunkRows;
                const uint32_t valid = map.Valid(j * kChunkRows, current.chunkRows);
                if (rr >= valid) continue;
                const uint32_t endRow = rr + 8 < valid ? rr + 8 : valid;
                GateChunk(ws + w.localOutput + 4UL * j * kChunkRows * z, ws + w.predictions + 8UL * j * kChunkRows * z,
                          ws + w.decays, Z, a.gatedNorm, ws + w.gated, ws + w.oq, ws + w.os, j, rr, endRow, t,
                          (current.totalRows + 15) / 16 * 16, map.Padding());
            }
            ConvolveRequests(a, t, next, qp, nextXs, qkv, 0, lead, worker, workers);
        }
        WindowBarrier();
        if ASCEND_IS_AIC {
            if (w.packedO)
                Projection<int8_t, int32_t, Catlass::layout::zN, 128, 256, Catlass::layout::zN>(
                    ws + w.oq, ws + w.packedO, ws + w.outAccumulator, current.totalRows, h, z);
            else
                Projection<int8_t, int32_t, Catlass::layout::RowMajor, 128, 256, Catlass::layout::zN>(
                    ws + w.oq, a.oWeight, ws + w.outAccumulator, current.totalRows, h, z);
        } else {
            ConvolveRequests(a, t, next, qp, nextXs, qkv, lead, next.size, worker, workers);
            if (next.size) StoreZ(qp, nextXs, a.qkvzScale, Z, next.totalRows, t, worker, workers);
            // Only the Vector peers need the second lookahead window. Keeping its
            // scan in this branch avoids an empty counted loop on the Cube.
            BatchCursor lookaheadCursor = cursor;
            BatchWindow following = NextWindow(a, t, lookaheadCursor);
            const uint32_t lookahead = following.size < 4 ? following.size : 4;
            QuantizeRequests(a, t, following, xq, xs, worker, workers, 0, lookahead);
            quantizedRequests = lookahead;
        }
        WindowBarrier();
        if ASCEND_IS_AIV {
            for (uint32_t first = 0; first < current.size;) {
                const uint32_t next = ContiguousEnd(current, first, current.size);
                const uint32_t rows = current.start[next - 1] + current.rows[next - 1] - current.start[first];
                PanelDequant(ws + w.outAccumulator + 4UL * current.offset[first] * h,
                             ws + w.os + 4 * current.offset[first], a.oScale,
                             a.attention + 2UL * current.start[first] * h, rows, h, 1, 0, worker, workers);
                first = next;
            }
        }
        WindowBarrier();

        current = next;
    }
}
}  // namespace request_batch
}  // namespace mega_gdn
