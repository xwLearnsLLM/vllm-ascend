// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "layout.h"

namespace copy_sfa_pipeline {
template <class Context, int QueryHeads = Heads>
class CubePipeline {
    static_assert(QueryHeads == 32 || QueryHeads == Heads);
    static constexpr int MBlocks = QueryHeads / 16;
    const Context& a;
    int aCursor = 0, bCursor = 0, kvCursor = 0;

    __aicore__ inline void LoadQuery(int query)
    {
        // Keep the NZ pitch and dual-AIV contract fixed. Do not read
        // nonexistent heads or the following query for a short M tile.
        const int rows = QueryHeads == 32 ? a.heads : 32;
        const int width = QueryHeads == 32 ? a.heads : QueryHeads;
#pragma unroll
        for (int half = 0; half < QueryHeads / 32; ++half) {
            asc_lock(PIPE_MTE2, half);
            set_mte2_nz_para((uint64_t(32) << 32) | (uint64_t(1) << 16) | 1);
            if (a.queryRope != nullptr) {
                // The same 32 NZ rows as the packed path. A full 512 columns
                // end on a C0 boundary. MTE1 sees both pieces after unlock.
                const int token = PlanRow(a, query);
                const int64_t head = int64_t(query - (token << a.groupShift)) * QueryHeads + half * 32;
                auto nope = a.query + int64_t(token) * a.queryTokenStride + head * a.queryHeadStride;
                auto rope = a.queryRope + int64_t(token) * a.ropeTokenStride + head * a.ropeHeadStride;
                asc_copy_gm2l1_nd2nz(Q(half), nope, 2 * a.queryHeadStride, 4, rows, ValueDim, 0, false);
                asc_copy_gm2l1_nd2nz(Q(half) + 32 * ValueDim, rope, 2 * a.ropeHeadStride, 4, rows, Dim - ValueDim, 0,
                                     false);
            } else {
                asc_copy_gm2l1_nd2nz(Q(half), a.query + int64_t(query) * width * Dim + half * 32 * Dim, 1152, 4, rows,
                                     Dim, 0, false);
            }
            asc_unlock(PIPE_MTE2, half);
        }
    }

    __aicore__ inline int QueryKey()
    {
        const int kv = kvCursor;
        kvCursor = (kvCursor + 1) % KvDepth;
        asc_set_mmad_direction_m();
#pragma unroll
        for (int feature = 0; feature < 9; ++feature) {
            const int ai = aCursor, bi = bCursor;
            aCursor = (aCursor + 1) % L0Depth;
            bCursor = (bCursor + 1) % L0Depth;
            asc_lock(PIPE_MTE1, 2 + ai);
#pragma unroll
            for (int half = 0; half < QueryHeads / 32; ++half) {
                if (feature == 0 || feature == 8) asc_lock(PIPE_MTE1, half);
                asc_copy_l12l0a(L0a(ai) + half * 512, Q(half), 0, feature * 4, 2, 4, 2, MBlocks);
                if (feature == 0 || feature == 8) asc_unlock(PIPE_MTE1, half);
            }
            asc_unlock(PIPE_MTE1, 2 + ai);
            // Both halves fill one L0B slot consumed by a single MMAD.
            asc_lock(PIPE_MTE1, 6 + bi);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                if (feature == 0) CubeWait<PIPE_MTE1>(half * 3 + kv);
                asc_copy_l12l0b(L0b(bi) + half * 1024, Kv(half, kv), 0, feature * 4, 4, 4, 4, 8);
            }
            asc_unlock(PIPE_MTE1, 6 + bi);
            asc_lock(PIPE_M, 2 + ai);
            asc_lock(PIPE_M, 6 + bi);
            asc_mmad(L0c(8), L0a(ai), L0b(bi), QueryHeads, 64, TileRows, feature == 8 ? 3 : 2, true, false,
                     feature == 0);
            asc_unlock(PIPE_M, 6 + bi);
            asc_unlock(PIPE_M, 2 + ai);
        }
        CubeWait<PIPE_FIX>(14);
        cannbotdsl_92::StoreTile(Scores(), L0c(8), 128, QueryHeads, 128, 3);
        CubeSignal<PIPE_FIX>(14);
        return kv;
    }

    __aicore__ inline void ProbabilityValue(int kv, bool first)
    {
        const int ai = aCursor;
        aCursor = (aCursor + 1) % L0Depth;
        asc_set_mmad_direction_n();
#pragma unroll
        for (int feature = 0; feature < 8; ++feature) {
            const int bi = bCursor;
            bCursor = (bCursor + 1) % L0Depth;
            asc_lock(PIPE_MTE1, 6 + bi);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                asc_copy_l12l0b_transpose(L0b(bi) + half * 4096, Kv(half, kv), 0, feature * 4, 4, 4, 4, 4);
                if (feature == 7) CubeSignal<PIPE_MTE1>(half * 3 + kv);
            }
            asc_unlock(PIPE_MTE1, 6 + bi);
            if (feature == 0) {
                asc_lock(PIPE_MTE1, 2 + ai);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    CubeWait<PIPE_MTE1>(6 + half * 3 + kv);
                    asc_copy_l12l0a(L0a(ai) + half * QueryHeads * 64, Kv(half, kv) + ProbabilityOffset, 0, 0, MBlocks,
                                    4, MBlocks, MBlocks);
                    CubeSignal<PIPE_MTE1>(6 + half * 3 + kv);
                }
                asc_unlock(PIPE_MTE1, 2 + ai);
            }
            asc_lock(PIPE_M, 10 + feature);
            asc_lock(PIPE_M, 2 + ai);
            asc_lock(PIPE_M, 6 + bi);
            asc_mmad(L0c(feature), L0a(ai), L0b(bi), QueryHeads, TileRows, 64, 0, true, false, true);
            asc_unlock(PIPE_M, 6 + bi);
            asc_unlock(PIPE_M, 2 + ai);
            asc_unlock(PIPE_M, 10 + feature);
            int half = feature / 4;
            if (feature % 4 == 0) CubeWait<PIPE_FIX>(12 + half);
            asc_lock(PIPE_FIX, 10 + feature);
            cannbotdsl_92::StoreTile(Pv(half) + (first ? 0 : 8192) + (feature % 4) * 64, L0c(feature), 64, QueryHeads,
                                     256, 0);
            asc_unlock(PIPE_FIX, 10 + feature);
            if (feature % 4 == 3) CubeSignal<PIPE_FIX>(12 + half);
        }
    }

public:
    __aicore__ inline CubePipeline(const Context& args) : a(args) {}
    __aicore__ inline void Run(QueryRange range)
    {
#pragma unroll
        for (int id = 11; id >= 0; --id) CubeSignal<PIPE_MTE1>(id);
        int query = NextQuery(a, range.begin, range.end);
        if (query < range.end) {
            LoadQuery(query);
            int kv = QueryKey();
            while (query < range.end) {
                const int tiles = (ValidCount(a, query) + 127) / 128;
                for (int tile = 0; tile + 1 < tiles; ++tile) {
                    int previous = kv;
                    kv = QueryKey();
                    ProbabilityValue(previous, tile == 0);
                }
                int previous = kv;
                int next = NextQuery(a, query + 1, range.end);
                if (next < range.end) {
                    LoadQuery(next);
                    kv = QueryKey();
                }
                ProbabilityValue(previous, tiles == 1);
                query = next;
            }
        }
#pragma unroll
        for (int id = 12; id <= 14; ++id) CubeWait<PIPE_FIX>(id);
    }
};
}  // namespace copy_sfa_pipeline
