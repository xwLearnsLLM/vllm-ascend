"""CATLASS DSL implementation of the Kimi V3.1 indexer prologue.

Fixed-tile Q/K projection, fused K LayerNorm/Hadamard, FP8 dynamic
quantization, and paged K-cache scatter for T=1..256. The Q and K reduction
orders are independent of T so tail padding does not change real-token
accumulation.
"""

from __future__ import annotations

import threading
import weakref

import torch
import torch_npu
from catlass import tla
from catlass.tla.runtime import from_dlpack

HIDDEN = 7168
KW_WIDTH = 160
HEAD_DIM = 128
NUM_HEADS = 32
Q_LORA = 1536
MX_GROUP = 32
FP8_MAX = 448.0
LN_EPS = 1e-6
CACHE_ROWS = 128
# Deterministic public tiling. These values are intentionally independent of T
# so tail padding and different batch lengths use the same FP32 accumulation
# order for every real token.
DETERMINISTIC_Q_TN = 256
DETERMINISTIC_Q_TK = 128
DETERMINISTIC_K_TM = 32
DETERMINISTIC_K_TN = 48
DETERMINISTIC_K_TK = 256
DETERMINISTIC_Q_BLOCK_M = 128
DETERMINISTIC_K_BLOCK_M = 16
_QHAD_FULL_BF16_SRC = '\n#include <cstdint>\n#include "kernel_operator.h"\n\nconstexpr AscendC::FixpipeConfig IPQW_CFG_ROW_MAJOR_UB = {\n    AscendC::CO2Layout::ROW_MAJOR, true};\n\nextern "C" {\n__aicore__ __attribute__((always_inline)) void ipqw_qhad_full(\n    uint64_t a_gm, uint64_t b_gm, uint64_t a_l1, uint64_t b_l1,\n    uint64_t a_l0, uint64_t b_l0, uint64_t c_l0, uint64_t ub) {\n  using namespace AscendC;\n  constexpr int32_t M = 128;\n  constexpr int32_t N = 128;\n  constexpr int32_t K = 128;\n\n  GlobalTensor<bfloat16_t> srcA;\n  GlobalTensor<bfloat16_t> srcB;\n  srcA.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(a_gm), M * K);\n  srcB.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(b_gm), K * N);\n  LocalTensor<bfloat16_t> aL1(\n      TPosition::A1, static_cast<uint32_t>(a_l1), M * K);\n  LocalTensor<bfloat16_t> bL1(\n      TPosition::B1, static_cast<uint32_t>(b_l1), K * N);\n  LocalTensor<bfloat16_t> aL0(\n      TPosition::A2, static_cast<uint32_t>(a_l0), M * K);\n  LocalTensor<bfloat16_t> bL0(\n      TPosition::B2, static_cast<uint32_t>(b_l0), K * N);\n  LocalTensor<float> cL0(\n      TPosition::CO1, static_cast<uint32_t>(c_l0), M * N);\n  LocalTensor<float> ubF(\n      TPosition::VECCALC, static_cast<uint32_t>(ub), M * N);\n\n  Nd2NzParams ap0;\n  ap0.ndNum = 1;\n  ap0.nValue = M;\n  ap0.dValue = K;\n  ap0.srcNdMatrixStride = 0;\n  ap0.srcDValue = K;\n  ap0.dstNzC0Stride = M;\n  ap0.dstNzNStride = 1;\n  ap0.dstNzMatrixStride = 0;\n  DataCopy(aL1, srcA, ap0);\n\n  Nd2NzParams bp0;\n  bp0.ndNum = 1;\n  bp0.nValue = K;\n  bp0.dValue = N;\n  bp0.srcNdMatrixStride = 0;\n  bp0.srcDValue = N;\n  bp0.dstNzC0Stride = K;\n  bp0.dstNzNStride = 1;\n  bp0.dstNzMatrixStride = 0;\n  DataCopy(bL1, srcB, bp0);\n\n  SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);\n  WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);\n\n  LoadData2DParamsV2 ap1;\n  ap1.mStartPosition = 0;\n  ap1.kStartPosition = 0;\n  ap1.mStep = M / 16;\n  ap1.kStep = K / 16;\n  ap1.srcStride = 8;\n  ap1.dstStride = 8;\n  ap1.ifTranspose = false;\n  LoadData(aL0, aL1, ap1);\n\n  LoadData2DParamsV2 bp1;\n  bp1.mStartPosition = 0;\n  bp1.kStartPosition = 0;\n  bp1.mStep = K / 16;\n  bp1.kStep = N / 16;\n  bp1.srcStride = 8;\n  bp1.dstStride = 8;\n  bp1.ifTranspose = true;\n  LoadData(bL0, bL1, bp1);\n\n  SetFlag<HardEvent::MTE1_M>(EVENT_ID0);\n  WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);\n\n  MmadParams mp;\n  mp.m = M;\n  mp.n = N;\n  mp.k = K;\n  mp.unitFlag = 3;\n  mp.cmatrixInitVal = true;\n  mp.cmatrixSource = false;\n  mp.disableGemv = true;\n  Mmad(cL0, aL0, bL0, mp);\n\n  SetFlag<HardEvent::M_FIX>(EVENT_ID0);\n  WaitFlag<HardEvent::M_FIX>(EVENT_ID0);\n\n  FixpipeParamsC310<CO2Layout::ROW_MAJOR> fp;\n  fp.nSize = N;\n  fp.mSize = M;\n  fp.srcStride = N;\n  fp.dstStride = N;\n  fp.unitFlag = 3;\n  fp.dualDstCtl = 1;\n  fp.subBlockId = 0;\n  Fixpipe<float, float, IPQW_CFG_ROW_MAJOR_UB>(ubF, cL0, fp);\n  PipeBarrier<PIPE_FIX>();\n}\n}\n'


@tla.extern(source=_QHAD_FULL_BF16_SRC, name="ipqw_qhad_full")
def _ipqw_qhad_full(
    a_gm: tla.Pointer[tla.BFloat16, tla.AddressSpace.gm],
    b_gm: tla.Pointer[tla.BFloat16, tla.AddressSpace.gm],
    a_l1: tla.Pointer[tla.BFloat16, tla.AddressSpace.l1],
    b_l1: tla.Pointer[tla.BFloat16, tla.AddressSpace.l1],
    a_l0: tla.Pointer[tla.BFloat16, tla.AddressSpace.l0a],
    b_l0: tla.Pointer[tla.BFloat16, tla.AddressSpace.l0b],
    c_l0: tla.Pointer[tla.Float32, tla.AddressSpace.l0c],
    ub: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
) -> None: ...


_KPOST_FULL_BF16_SRC = '\n#include <cstdint>\n#include "kernel_operator.h"\n\nextern "C" {\n__aicore__ __attribute__((always_inline)) void ipqw_kpost_full(\n    uint64_t a_gm, uint64_t b_gm, uint64_t a_l1, uint64_t b_l1,\n    uint64_t a_l0, uint64_t b_l0, uint64_t c_l0) {\n  using namespace AscendC;\n  constexpr int32_t M = 16;\n  constexpr int32_t N = 128;\n  constexpr int32_t K = 128;\n\n  GlobalTensor<bfloat16_t> srcA;\n  GlobalTensor<bfloat16_t> srcB;\n  srcA.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(a_gm), M * K);\n  srcB.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(b_gm), K * N);\n  LocalTensor<bfloat16_t> aL1(\n      TPosition::A1, static_cast<uint32_t>(a_l1), M * K);\n  LocalTensor<bfloat16_t> bL1(\n      TPosition::B1, static_cast<uint32_t>(b_l1), K * N);\n  LocalTensor<bfloat16_t> aL0(\n      TPosition::A2, static_cast<uint32_t>(a_l0), M * K);\n  LocalTensor<bfloat16_t> bL0(\n      TPosition::B2, static_cast<uint32_t>(b_l0), K * N);\n  LocalTensor<float> cL0(\n      TPosition::CO1, static_cast<uint32_t>(c_l0), M * N);\n\n  Nd2NzParams ap0;\n  ap0.ndNum = 1;\n  ap0.nValue = M;\n  ap0.dValue = K;\n  ap0.srcNdMatrixStride = 0;\n  ap0.srcDValue = K;\n  ap0.dstNzC0Stride = M;\n  ap0.dstNzNStride = 1;\n  ap0.dstNzMatrixStride = 0;\n  DataCopy(aL1, srcA, ap0);\n\n  Nd2NzParams bp0;\n  bp0.ndNum = 1;\n  bp0.nValue = K;\n  bp0.dValue = N;\n  bp0.srcNdMatrixStride = 0;\n  bp0.srcDValue = N;\n  bp0.dstNzC0Stride = K;\n  bp0.dstNzNStride = 1;\n  bp0.dstNzMatrixStride = 0;\n  DataCopy(bL1, srcB, bp0);\n\n  SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);\n  WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);\n\n  LoadData2DParamsV2 ap1;\n  ap1.mStartPosition = 0;\n  ap1.kStartPosition = 0;\n  ap1.mStep = M / 16;\n  ap1.kStep = K / 16;\n  ap1.srcStride = 1;\n  ap1.dstStride = 1;\n  ap1.ifTranspose = false;\n  LoadData(aL0, aL1, ap1);\n\n  LoadData2DParamsV2 bp1;\n  bp1.mStartPosition = 0;\n  bp1.kStartPosition = 0;\n  bp1.mStep = K / 16;\n  bp1.kStep = N / 16;\n  bp1.srcStride = 8;\n  bp1.dstStride = 8;\n  bp1.ifTranspose = true;\n  LoadData(bL0, bL1, bp1);\n\n  SetFlag<HardEvent::MTE1_M>(EVENT_ID0);\n  WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);\n\n  MmadParams mp;\n  mp.m = M;\n  mp.n = N;\n  mp.k = K;\n  mp.unitFlag = 3;\n  mp.cmatrixInitVal = true;\n  mp.cmatrixSource = false;\n  mp.disableGemv = true;\n  Mmad(cL0, aL0, bL0, mp);\n  PipeBarrier<PIPE_M>();\n}\n}\n'


@tla.extern(source=_KPOST_FULL_BF16_SRC, name="ipqw_kpost_full")
def _ipqw_kpost_full(
    a_gm: tla.Pointer[tla.BFloat16, tla.AddressSpace.gm],
    b_gm: tla.Pointer[tla.BFloat16, tla.AddressSpace.gm],
    a_l1: tla.Pointer[tla.BFloat16, tla.AddressSpace.l1],
    b_l1: tla.Pointer[tla.BFloat16, tla.AddressSpace.l1],
    a_l0: tla.Pointer[tla.BFloat16, tla.AddressSpace.l0a],
    b_l0: tla.Pointer[tla.BFloat16, tla.AddressSpace.l0b],
    c_l0: tla.Pointer[tla.Float32, tla.AddressSpace.l0c],
) -> None: ...
@tla.jit
def _qk_q_pairs_q128(
    gm_q_b,
    gm_q_sb,
    t_q_l1a,
    t_q_l1sa,
    t_q_l1b0,
    t_q_l1sb0,
    t_q_l1b1,
    t_q_l1sb1,
    q_l0a0,
    q_l0a1,
    q_l0b0,
    q_l0b1,
    t_q_l0a0,
    t_q_l0b0,
    t_q_l0c,
    q_col,
    q_tile_n,
    q_m_valid,
):
    q_tk = 128
    q_sk = q_tk // MX_GROUP
    q_k_tiles = Q_LORA // q_tk
    for pair in tla.range_constexpr(q_k_tiles // 2):
        even = pair * 2
        odd = even + 1
        gm_q_b1 = tla.tile_view(
            gm_q_b,
            tla.make_shape(q_tk, q_tile_n),
            tla.make_coord(odd, q_col),
        )
        gm_q_sb1 = tla.tile_view(
            gm_q_sb,
            tla.make_shape(q_sk, q_tile_n),
            tla.make_coord(odd, q_col),
        )
        t_q_l1b1_task = tla.tile_view(
            t_q_l1b1,
            tla.make_shape(q_tk, q_tile_n),
            tla.make_coord(0, 0),
        )
        t_q_l1sb1_task = tla.tile_view(
            t_q_l1sb1,
            tla.make_shape(q_sk, q_tile_n),
            tla.make_coord(0, 0),
        )
        tla.copy(t_q_l1b1_task, gm_q_b1)
        tla.copy(t_q_l1sb1_task, gm_q_sb1)
        t_q_l1a1 = tla.tile_view(
            t_q_l1a,
            tla.make_shape(q_m_valid, q_tk),
            tla.make_coord(0, odd),
        )
        t_q_l1sa1 = tla.tile_view(
            t_q_l1sa,
            tla.make_shape(q_m_valid, q_sk),
            tla.make_coord(0, odd),
        )
        t_q_l0a1 = tla.make_tensor_like(q_l0a1, t_q_l1a1, tla.arch.zN)
        t_q_l0b1 = tla.make_tensor_like(q_l0b1, t_q_l1b1_task, tla.arch.nZ)
        tla.copy(t_q_l0a1, t_q_l1a1, scale=t_q_l1sa1)
        tla.copy(t_q_l0b1, t_q_l1b1_task, scale=t_q_l1sb1_task)
        tla.mmad_mx(
            t_q_l0c,
            t_q_l0a0,
            t_q_l0b0,
            init_c=(even == 0),
            unit_flag=0b10,
        )
        if even + 2 < q_k_tiles:
            nxt = odd + 1
            gm_q_b_next = tla.tile_view(
                gm_q_b,
                tla.make_shape(q_tk, q_tile_n),
                tla.make_coord(nxt, q_col),
            )
            gm_q_sb_next = tla.tile_view(
                gm_q_sb,
                tla.make_shape(q_sk, q_tile_n),
                tla.make_coord(nxt, q_col),
            )
            tla.copy(t_q_l1b0, gm_q_b_next)
            tla.copy(t_q_l1sb0, gm_q_sb_next)
            t_q_l1a_next = tla.tile_view(
                t_q_l1a,
                tla.make_shape(q_m_valid, q_tk),
                tla.make_coord(0, nxt),
            )
            t_q_l1sa_next = tla.tile_view(
                t_q_l1sa,
                tla.make_shape(q_m_valid, q_sk),
                tla.make_coord(0, nxt),
            )
            tla.copy(t_q_l0a0, t_q_l1a_next, scale=t_q_l1sa_next)
            tla.copy(
                t_q_l0b0,
                t_q_l1b0,
                scale=t_q_l1sb0,
            )
        tla.mmad_mx(
            t_q_l0c,
            t_q_l0a1,
            t_q_l0b1,
            init_c=False,
            unit_flag=0b11 if odd == q_k_tiles - 1 else 0b10,
        )


@tla.jit
def _qk_projection_low_t_body(
    gm_q_a: tla.Tensor,
    gm_q_b: tla.Tensor,
    gm_q_sa: tla.Tensor,
    gm_q_sb: tla.Tensor,
    gm_q_c: tla.Tensor,
    gm_k_a: tla.Tensor,
    gm_k_b: tla.Tensor,
    gm_k_c: tla.Tensor,
    _q_tn: tla.Constexpr[int],
    _q_tk: tla.Constexpr[int],
    _q_head_major: tla.Constexpr[int],
    _q_split_tiles: tla.Constexpr[int],
    _q_small_tn: tla.Constexpr[int],
    _interleave_qk: tla.Constexpr[int],
    _k_tm: tla.Constexpr[int],
    _k_tn: tla.Constexpr[int],
    _k_tk: tla.Constexpr[int],
    _static_qk_pairs: tla.Constexpr[int],
    _q_b_native_zn: tla.Constexpr[int],
    _q_b_flat_storage: tla.Constexpr[int],
) -> None:
    """Task table for fused Q MXFP8 and BF16 K projections."""
    q_tm = 128
    q_tn = _q_tn
    q_tk = _q_tk
    q_sk = q_tk // MX_GROUP
    q_k_tiles = Q_LORA // q_tk
    q_dtype = gm_q_a.ptr.dtype
    gm_q_b_view = gm_q_b
    if tla.const_expr(_q_b_native_zn == 1):
        gm_q_b_view = tla.make_tensor(
            gm_q_b.ptr,
            tla.make_layout(
                tla.make_shape((16, 96), (32, 128)),
                tla.make_stride((32, 512), (1, 49152)),
                origin_shape=tla.make_shape(Q_LORA, NUM_HEADS * HEAD_DIM),
                layoutTag=tla.arch.zN,
            ),
        )
    elif tla.const_expr(_q_b_flat_storage == 1):
        gm_q_b_view = tla.make_tensor(
            gm_q_b.ptr,
            tla.make_layout(
                tla.make_shape((32, 48), (16, 256)),
                tla.make_stride((1, 131072), (32, 512)),
                origin_shape=tla.make_shape(Q_LORA, NUM_HEADS * HEAD_DIM),
                layoutTag=tla.arch.nZ,
            ),
        )
    q_grid_m = (gm_q_a.origin_shape[0] + q_tm - 1) // q_tm
    q_grid_n = gm_q_b_view.origin_shape[1] // q_tn
    q_base_tasks = q_grid_m * q_grid_n
    q_tasks = q_base_tasks + _q_split_tiles
    k_tm = _k_tm
    k_tn = _k_tn
    k_tk = _k_tk
    k_dtype = gm_k_a.ptr.dtype
    k_tiles = gm_k_a.origin_shape[1] // k_tk
    k_grid_m = (gm_k_a.origin_shape[0] + k_tm - 1) // k_tm
    k_grid_n = (gm_k_b.origin_shape[1] + k_tn - 1) // k_tn
    k_tasks = k_grid_m * k_grid_n
    block_idx = tla.arch.block_idx()
    q_l1a = tla.allocate(q_tm * Q_LORA, q_dtype, tla.AddressSpace.l1, 512)
    q_l1sa = tla.allocate(
        q_tm * (Q_LORA // MX_GROUP),
        tla.Float8E8M0,
        tla.AddressSpace.l1,
        512,
    )
    q_l1b0 = tla.allocate(q_tk * q_tn, q_dtype, tla.AddressSpace.l1, 512)
    q_l1sb0 = tla.allocate(q_sk * q_tn, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    q_l1b1 = tla.allocate(q_tk * q_tn, q_dtype, tla.AddressSpace.l1, 512)
    q_l1sb1 = tla.allocate(q_sk * q_tn, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    q_l0a_slot = max(q_tm * q_tk, k_tm * k_tk * 2)
    q_l0a0 = tla.allocate(q_l0a_slot, q_dtype, tla.AddressSpace.l0a, 1024)
    q_l0b_slot = max(q_tk * q_tn, k_tk * k_tn * 2)
    q_l0b0 = tla.allocate(q_l0b_slot, q_dtype, tla.AddressSpace.l0b, 1024)
    q_l0a1 = tla.allocate(q_l0a_slot, q_dtype, tla.AddressSpace.l0a, 1024)
    q_l0b1 = tla.allocate(q_l0b_slot, q_dtype, tla.AddressSpace.l0b, 1024)
    q_l0c = tla.allocate(q_tm * q_tn, tla.Float32, tla.AddressSpace.l0c, 1024)
    t_q_l1a = tla.make_tensor(
        q_l1a,
        tla.make_layout_with_tag((q_tm, Q_LORA), q_dtype, tla.arch.zN),
    )
    t_q_l1sa = tla.make_tensor(
        q_l1sa,
        tla.make_layout_with_tag(
            (q_tm, Q_LORA // MX_GROUP),
            tla.Float8E8M0,
            tla.arch.zZMxScale,
        ),
    )
    if tla.const_expr(_q_b_native_zn == 1):
        t_q_l1b0 = tla.make_tensor(
            q_l1b0,
            tla.make_layout_with_tag((q_tk, q_tn), q_dtype, tla.arch.zN),
        )
    else:
        t_q_l1b0 = tla.make_tensor(
            q_l1b0,
            tla.make_layout_with_tag((q_tk, q_tn), q_dtype, tla.arch.nZ),
        )
    t_q_l1sb0 = tla.make_tensor(
        q_l1sb0,
        tla.make_layout_with_tag((q_sk, q_tn), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    if tla.const_expr(_q_b_native_zn == 1):
        t_q_l1b1 = tla.make_tensor(
            q_l1b1,
            tla.make_layout_with_tag((q_tk, q_tn), q_dtype, tla.arch.zN),
        )
    else:
        t_q_l1b1 = tla.make_tensor(
            q_l1b1,
            tla.make_layout_with_tag((q_tk, q_tn), q_dtype, tla.arch.nZ),
        )
    t_q_l1sb1 = tla.make_tensor(
        q_l1sb1,
        tla.make_layout_with_tag((q_sk, q_tn), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    k_l1a0 = tla.allocate(k_tm * k_tk, k_dtype, tla.AddressSpace.l1, 512)
    k_l1b0 = tla.allocate(k_tk * k_tn, k_dtype, tla.AddressSpace.l1, 512)
    k_l1a1 = tla.allocate(k_tm * k_tk, k_dtype, tla.AddressSpace.l1, 512)
    k_l1b1 = tla.allocate(k_tk * k_tn, k_dtype, tla.AddressSpace.l1, 512)
    k_l0a0 = tla.recast_ptr(q_l0a0, dtype=k_dtype)
    k_l0a1 = tla.recast_ptr(q_l0a1, dtype=k_dtype)
    k_l0b0 = tla.recast_ptr(q_l0b0, dtype=k_dtype)
    k_l0b1 = tla.recast_ptr(q_l0b1, dtype=k_dtype)
    k_l0c = tla.allocate(k_tm * k_tn, tla.Float32, tla.AddressSpace.l0c, 1024)
    t_k_l1a0 = tla.make_tensor(
        k_l1a0,
        tla.make_layout_with_tag((k_tm, k_tk), k_dtype, tla.arch.zN),
    )
    t_k_l1b0 = tla.make_tensor(
        k_l1b0,
        tla.make_layout_with_tag((k_tk, k_tn), k_dtype, tla.arch.nZ),
    )
    t_k_l1a1 = tla.make_tensor(
        k_l1a1,
        tla.make_layout_with_tag((k_tm, k_tk), k_dtype, tla.arch.zN),
    )
    t_k_l1b1 = tla.make_tensor(
        k_l1b1,
        tla.make_layout_with_tag((k_tk, k_tn), k_dtype, tla.arch.nZ),
    )
    t_k_l0a0 = tla.make_tensor(
        k_l0a0,
        tla.make_layout_with_tag((k_tm, k_tk), k_dtype, tla.arch.zN),
    )
    t_k_l0a1 = tla.make_tensor(
        k_l0a1,
        tla.make_layout_with_tag((k_tm, k_tk), k_dtype, tla.arch.zN),
    )
    t_k_l0b0 = tla.make_tensor(
        k_l0b0,
        tla.make_layout_with_tag((k_tk, k_tn), k_dtype, tla.arch.nZ),
    )
    t_k_l0b1 = tla.make_tensor(
        k_l0b1,
        tla.make_layout_with_tag((k_tk, k_tn), k_dtype, tla.arch.nZ),
    )
    t_k_l0c = tla.make_tensor(
        k_l0c,
        tla.make_layout_with_tag((k_tm, k_tn), tla.Float32, tla.arch.L0Clayout),
    )
    with tla.cube():
        task_id = block_idx
        if tla.const_expr(_interleave_qk == 1):
            interleave_group = 4
            paired_groups = min(q_tasks, k_tasks) // interleave_group
            paired_tasks = paired_groups * interleave_group * 2
            if block_idx < paired_tasks:
                group = block_idx // (interleave_group * 2)
                within = block_idx % (interleave_group * 2)
                if within < interleave_group:
                    task_id = group * interleave_group + within
                else:
                    task_id = q_tasks + group * interleave_group + within - interleave_group
            else:
                remainder = block_idx - paired_tasks
                q_remainder = q_tasks - paired_groups * interleave_group
                if remainder < q_remainder:
                    task_id = paired_groups * interleave_group + remainder
                else:
                    task_id = q_tasks + paired_groups * interleave_group + remainder - q_remainder
        if task_id < q_tasks:
            q_task = task_id
            q_row = 0
            q_col = 0
            q_tile_n = q_tn
            if tla.const_expr(_q_split_tiles > 0):
                if q_task < 2 * _q_split_tiles:
                    q_col = q_task
                    q_tile_n = _q_small_tn
                else:
                    q_col = _q_split_tiles + q_task - 2 * _q_split_tiles
            else:
                q_row = q_task // q_grid_n
                q_col = q_task % q_grid_n
            if tla.const_expr(_q_head_major == 1):
                q_b_head_split = q_tn // q_tile_n
                q_b_head_col = q_col // q_b_head_split
                q_b_head_sub = (q_col % q_b_head_split) * q_tile_n
                q_b_head_base = q_b_head_col.to(tla.Int64) * tla.Int64(Q_LORA * q_tn)
                gm_q_b_task = tla.make_tensor(
                    gm_q_b_view.ptr + q_b_head_base,
                    tla.make_layout_with_tag(
                        (Q_LORA, q_tn),
                        q_dtype,
                        tla.arch.nZ,
                    ),
                )
                q_b_col = q_b_head_sub
            else:
                gm_q_b_task = gm_q_b_view
                q_b_col = q_col
            gm_q_a_full = tla.tile_view(
                gm_q_a,
                tla.make_shape(q_tm, Q_LORA),
                tla.make_coord(q_row, 0),
            )
            gm_q_sa_full = tla.tile_view(
                gm_q_sa,
                tla.make_shape(q_tm, Q_LORA // MX_GROUP),
                tla.make_coord(q_row, 0),
            )
            q_m_valid = gm_q_a_full.origin_shape[0]
            tla.copy(
                tla.tile_view(
                    t_q_l1a,
                    tla.make_shape(q_m_valid, Q_LORA),
                    tla.make_coord(0, 0),
                ),
                gm_q_a_full,
            )
            tla.copy(
                tla.tile_view(
                    t_q_l1sa,
                    tla.make_shape(q_m_valid, Q_LORA // MX_GROUP),
                    tla.make_coord(0, 0),
                ),
                gm_q_sa_full,
            )
            gm_q_c_t = tla.tile_view(
                gm_q_c,
                tla.make_shape(q_tm, q_tile_n),
                tla.make_coord(q_row, q_col),
            )
            t_q_l0c = tla.make_tensor_like(q_l0c, gm_q_c_t, tla.arch.L0Clayout)
            gm_q_b0 = tla.tile_view(
                gm_q_b_task,
                tla.make_shape(q_tk, q_tile_n),
                tla.make_coord(0, q_b_col),
            )
            gm_q_sb0 = tla.tile_view(
                gm_q_sb,
                tla.make_shape(q_sk, q_tile_n),
                tla.make_coord(0, q_col),
            )
            t_q_l1b0_task = tla.tile_view(
                t_q_l1b0,
                tla.make_shape(q_tk, q_tile_n),
                tla.make_coord(0, 0),
            )
            t_q_l1sb0_task = tla.tile_view(
                t_q_l1sb0,
                tla.make_shape(q_sk, q_tile_n),
                tla.make_coord(0, 0),
            )
            tla.copy(t_q_l1b0_task, gm_q_b0)
            tla.copy(t_q_l1sb0_task, gm_q_sb0)
            t_q_l1a0 = tla.tile_view(
                t_q_l1a,
                tla.make_shape(q_m_valid, q_tk),
                tla.make_coord(0, 0),
            )
            t_q_l1sa0 = tla.tile_view(
                t_q_l1sa,
                tla.make_shape(q_m_valid, q_sk),
                tla.make_coord(0, 0),
            )
            t_q_l0a0 = tla.make_tensor_like(q_l0a0, t_q_l1a0, tla.arch.zN)
            t_q_l0b0 = tla.make_tensor_like(q_l0b0, t_q_l1b0_task, tla.arch.nZ)
            tla.copy(t_q_l0a0, t_q_l1a0, scale=t_q_l1sa0)
            tla.copy(t_q_l0b0, t_q_l1b0_task, scale=t_q_l1sb0_task)
            if tla.const_expr(_static_qk_pairs == 1):
                _qk_q_pairs_q128(
                    gm_q_b_task,
                    gm_q_sb,
                    t_q_l1a,
                    t_q_l1sa,
                    t_q_l1b0_task,
                    t_q_l1sb0_task,
                    t_q_l1b1,
                    t_q_l1sb1,
                    q_l0a0,
                    q_l0a1,
                    q_l0b0,
                    q_l0b1,
                    t_q_l0a0,
                    t_q_l0b0,
                    t_q_l0c,
                    q_b_col,
                    q_tile_n,
                    q_m_valid,
                )
            else:
                for pair in tla.range(0, q_k_tiles // 2, 1):
                    even = pair * 2
                    odd = even + 1
                    gm_q_b1 = tla.tile_view(
                        gm_q_b_task,
                        tla.make_shape(q_tk, q_tile_n),
                        tla.make_coord(odd, q_b_col),
                    )
                    gm_q_sb1 = tla.tile_view(
                        gm_q_sb,
                        tla.make_shape(q_sk, q_tile_n),
                        tla.make_coord(odd, q_col),
                    )
                    t_q_l1b1_task = tla.tile_view(
                        t_q_l1b1,
                        tla.make_shape(q_tk, q_tile_n),
                        tla.make_coord(0, 0),
                    )
                    t_q_l1sb1_task = tla.tile_view(
                        t_q_l1sb1,
                        tla.make_shape(q_sk, q_tile_n),
                        tla.make_coord(0, 0),
                    )
                    tla.copy(t_q_l1b1_task, gm_q_b1)
                    tla.copy(t_q_l1sb1_task, gm_q_sb1)
                    t_q_l1a1 = tla.tile_view(
                        t_q_l1a,
                        tla.make_shape(q_m_valid, q_tk),
                        tla.make_coord(0, odd),
                    )
                    t_q_l1sa1 = tla.tile_view(
                        t_q_l1sa,
                        tla.make_shape(q_m_valid, q_sk),
                        tla.make_coord(0, odd),
                    )
                    t_q_l0a1 = tla.make_tensor_like(q_l0a1, t_q_l1a1, tla.arch.zN)
                    t_q_l0b1 = tla.make_tensor_like(q_l0b1, t_q_l1b1_task, tla.arch.nZ)
                    tla.copy(t_q_l0a1, t_q_l1a1, scale=t_q_l1sa1)
                    tla.copy(
                        t_q_l0b1,
                        t_q_l1b1_task,
                        scale=t_q_l1sb1_task,
                    )
                    tla.mmad_mx(
                        t_q_l0c,
                        t_q_l0a0,
                        t_q_l0b0,
                        init_c=(even == 0),
                        unit_flag=0b10,
                    )
                    if even + 2 < q_k_tiles:
                        nxt = odd + 1
                        gm_q_b_next = tla.tile_view(
                            gm_q_b_task,
                            tla.make_shape(q_tk, q_tile_n),
                            tla.make_coord(nxt, q_b_col),
                        )
                        gm_q_sb_next = tla.tile_view(
                            gm_q_sb,
                            tla.make_shape(q_sk, q_tile_n),
                            tla.make_coord(nxt, q_col),
                        )
                        tla.copy(t_q_l1b0_task, gm_q_b_next)
                        tla.copy(t_q_l1sb0_task, gm_q_sb_next)
                        t_q_l1a_next = tla.tile_view(
                            t_q_l1a,
                            tla.make_shape(q_m_valid, q_tk),
                            tla.make_coord(0, nxt),
                        )
                        t_q_l1sa_next = tla.tile_view(
                            t_q_l1sa,
                            tla.make_shape(q_m_valid, q_sk),
                            tla.make_coord(0, nxt),
                        )
                        tla.copy(
                            t_q_l0a0,
                            t_q_l1a_next,
                            scale=t_q_l1sa_next,
                        )
                        tla.copy(
                            t_q_l0b0,
                            t_q_l1b0_task,
                            scale=t_q_l1sb0_task,
                        )
                    tla.mmad_mx(
                        t_q_l0c,
                        t_q_l0a1,
                        t_q_l0b1,
                        init_c=False,
                        unit_flag=0b11 if odd == q_k_tiles - 1 else 0b10,
                    )
            tla.copy(
                tla.tile_view(
                    gm_q_c_t,
                    tla.make_shape(q_m_valid, q_tile_n),
                    tla.make_coord(0, 0),
                ),
                tla.tile_view(
                    t_q_l0c,
                    tla.make_shape(q_m_valid, q_tile_n),
                    tla.make_coord(0, 0),
                ),
                tla.params.CopyL0C2DstParams(unit_flag=0b11),
            )
        else:
            k_task = task_id - q_tasks
            k_row = k_task // k_grid_n
            k_col = k_task % k_grid_n
            gm_k_c_t = tla.tile_view(
                gm_k_c,
                tla.make_shape(k_tm, k_tn),
                tla.make_coord(k_row, k_col),
            )
            gm_k_a0 = tla.tile_view(
                gm_k_a,
                tla.make_shape(k_tm, k_tk),
                tla.make_coord(k_row, 0),
            )
            gm_k_b0 = tla.tile_view(
                gm_k_b,
                tla.make_shape(k_tk, k_tn),
                tla.make_coord(0, k_col),
            )
            k_m_valid = gm_k_a0.origin_shape[0]
            if k_m_valid < k_tm:
                t_k_l1a0.fill(0)
                t_k_l1a1.fill(0)
            tla.copy(
                tla.tile_view(
                    t_k_l1a0,
                    tla.make_shape(k_m_valid, k_tk),
                    tla.make_coord(0, 0),
                ),
                gm_k_a0,
            )
            tla.copy(t_k_l1b0, gm_k_b0)
            tla.copy(t_k_l0a0, t_k_l1a0)
            tla.copy(t_k_l0b0, t_k_l1b0)
            for pair in tla.range(0, k_tiles // 2, 1):
                even = pair * 2
                odd = even + 1
                gm_k_a1 = tla.tile_view(
                    gm_k_a,
                    tla.make_shape(k_tm, k_tk),
                    tla.make_coord(k_row, odd),
                )
                gm_k_b1 = tla.tile_view(
                    gm_k_b,
                    tla.make_shape(k_tk, k_tn),
                    tla.make_coord(odd, k_col),
                )
                tla.copy(
                    tla.tile_view(
                        t_k_l1a1,
                        tla.make_shape(k_m_valid, k_tk),
                        tla.make_coord(0, 0),
                    ),
                    gm_k_a1,
                )
                tla.copy(t_k_l1b1, gm_k_b1)
                tla.copy(t_k_l0a1, t_k_l1a1)
                tla.copy(t_k_l0b1, t_k_l1b1)
                tla.mmad(
                    t_k_l0c,
                    t_k_l0a0,
                    t_k_l0b0,
                    init_c=(even == 0),
                    unit_flag=0b10,
                )
                if even + 2 < k_tiles:
                    nxt = odd + 1
                    gm_k_a_next = tla.tile_view(
                        gm_k_a,
                        tla.make_shape(k_tm, k_tk),
                        tla.make_coord(k_row, nxt),
                    )
                    gm_k_b_next = tla.tile_view(
                        gm_k_b,
                        tla.make_shape(k_tk, k_tn),
                        tla.make_coord(nxt, k_col),
                    )
                    tla.copy(
                        tla.tile_view(
                            t_k_l1a0,
                            tla.make_shape(k_m_valid, k_tk),
                            tla.make_coord(0, 0),
                        ),
                        gm_k_a_next,
                    )
                    tla.copy(t_k_l1b0, gm_k_b_next)
                    tla.copy(t_k_l0a0, t_k_l1a0)
                    tla.copy(t_k_l0b0, t_k_l1b0)
                tla.mmad(
                    t_k_l0c,
                    t_k_l0a1,
                    t_k_l0b1,
                    init_c=False,
                    unit_flag=0b11 if odd == k_tiles - 1 else 0b10,
                )
            tla.copy(
                tla.tile_view(
                    gm_k_c_t,
                    tla.make_shape(k_m_valid, k_tn),
                    tla.make_coord(0, 0),
                ),
                tla.tile_view(
                    t_k_l0c,
                    tla.make_shape(k_m_valid, k_tn),
                    tla.make_coord(0, 0),
                ),
                tla.params.CopyL0C2DstParams(unit_flag=0b11),
            )


@tla.kernel(auto_sync="v0")
def qk_projection_low_t_kernel(
    gm_q_a: tla.Tensor,
    gm_q_b: tla.Tensor,
    gm_q_sa: tla.Tensor,
    gm_q_sb: tla.Tensor,
    gm_q_c: tla.Tensor,
    gm_k_a: tla.Tensor,
    gm_k_b: tla.Tensor,
    gm_k_c: tla.Tensor,
    _q_tn: tla.Constexpr[int],
    _q_tk: tla.Constexpr[int],
    _q_head_major: tla.Constexpr[int],
    _q_split_tiles: tla.Constexpr[int],
    _q_small_tn: tla.Constexpr[int],
    _interleave_qk: tla.Constexpr[int],
    _k_tm: tla.Constexpr[int],
    _k_tn: tla.Constexpr[int],
    _k_tk: tla.Constexpr[int],
    _static_qk_pairs: tla.Constexpr[int],
    _q_b_native_zn: tla.Constexpr[int],
    _q_b_flat_storage: tla.Constexpr[int],
) -> None:
    _qk_projection_low_t_body(
        gm_q_a,
        gm_q_b,
        gm_q_sa,
        gm_q_sb,
        gm_q_c,
        gm_k_a,
        gm_k_b,
        gm_k_c,
        _q_tn,
        _q_tk,
        _q_head_major,
        _q_split_tiles,
        _q_small_tn,
        _interleave_qk,
        _k_tm,
        _k_tn,
        _k_tk,
        _static_qk_pairs,
        _q_b_native_zn,
        _q_b_flat_storage,
    )


@tla.jit
def _store64_fp8(p_reg, ub_q, chunk):
    """Narrow 64 FP32 lanes to 64 contiguous E4M3 bytes."""
    full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
    cast = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ZERO,
        sat_mode=tla.params.SatMode.SAT,
        round_mode=tla.params.RoundMode.CAST_RINT,
    )
    packed = p_reg.to(tla.Float8E4M3FN, cast, mask=full).bitcast(tla.UInt8)
    tla.tile_view(ub_q, tla.make_shape(1, 64), tla.make_coord(0, chunk)).store(
        packed,
        tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK4_B32),
    )


@tla.jit
def _layer_norm_simd_hoisted_rows8(
    gm_kw,
    ub_rows,
    ub_w,
    ub_b,
    ub_y_rows,
    gm_k_norm,
    row_start,
    input_slot,
):
    """LayerNorm eight complete kw rows with one input and one output copy."""
    gm_kw_block = tla.make_tensor(
        gm_kw.ptr + row_start.to(tla.Int64) * tla.Int64(KW_WIDTH),
        tla.make_layout(
            tla.make_shape(8, KW_WIDTH),
            tla.make_stride(KW_WIDTH, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    input_slot.lock(pipe=tla.pipes.MTE2)
    tla.copy(
        tla.tile_view(
            ub_rows,
            tla.make_shape(8, KW_WIDTH),
            tla.make_coord(0, 0),
        ),
        gm_kw_block,
    )
    input_slot.unlock(pipe=tla.pipes.MTE2)
    input_slot.lock(pipe=tla.pipes.VECTOR)
    with tla.vec.func(mode="simd"):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        w_even, w_odd = tla.tile_view(
            ub_w,
            tla.make_shape(1, HEAD_DIM),
            tla.make_coord(0, 0),
        ).load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B32))
        b_even, b_odd = tla.tile_view(
            ub_b,
            tla.make_shape(1, HEAD_DIM),
            tla.make_coord(0, 0),
        ).load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B32))
        for local_row in tla.range_constexpr(8):
            x = tla.tile_view(
                ub_rows,
                tla.make_shape(1, HEAD_DIM),
                tla.make_coord(local_row, 0),
            ).load()
            x_even = x.to(tla.Float32, tla.params.CastParams())
            x_odd = x.to(
                tla.Float32,
                tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE),
            )
            total = tla.add(
                x_even.reduce(tla.ReductionOp.ADD, mask=mask),
                x_odd.reduce(tla.ReductionOp.ADD, mask=mask),
                mask=mask,
            )
            square_total = tla.add(
                tla.mul(x_even, x_even, mask=mask).reduce(tla.ReductionOp.ADD, mask=mask),
                tla.mul(x_odd, x_odd, mask=mask).reduce(tla.ReductionOp.ADD, mask=mask),
                mask=mask,
            )
            mean = tla.full(
                tla.mul(total, 1.0 / 128.0, mask=mask),
                dtype=tla.Float32,
            )
            variance = tla.sub(
                tla.full(
                    tla.mul(square_total, 1.0 / 128.0, mask=mask),
                    dtype=tla.Float32,
                ),
                tla.mul(mean, mean, mask=mask),
                mask=mask,
            )
            rstd = tla.div(
                tla.full(1.0, dtype=tla.Float32),
                tla.sqrt(tla.add(variance, LN_EPS, mask=mask), mask=mask),
                mask=mask,
            )
            y_even = tla.add(
                tla.mul(
                    tla.mul(
                        tla.sub(x_even, mean, mask=mask),
                        rstd,
                        mask=mask,
                    ),
                    w_even,
                    mask=mask,
                ),
                b_even,
                mask=mask,
            )
            y_odd = tla.add(
                tla.mul(
                    tla.mul(
                        tla.sub(x_odd, mean, mask=mask),
                        rstd,
                        mask=mask,
                    ),
                    w_odd,
                    mask=mask,
                ),
                b_odd,
                mask=mask,
            )
            y = tla.add(
                y_even.to(
                    tla.BFloat16,
                    tla.params.CastParams(
                        reg_slot=tla.params.RegSlot.ZERO,
                        sat_mode=tla.params.SatMode.NOSAT,
                        round_mode=tla.params.RoundMode.CAST_ROUND,
                    ),
                ),
                y_odd.to(
                    tla.BFloat16,
                    tla.params.CastParams(
                        reg_slot=tla.params.RegSlot.ONE,
                        sat_mode=tla.params.SatMode.NOSAT,
                        round_mode=tla.params.RoundMode.CAST_ROUND,
                    ),
                ),
            )
            tla.tile_view(
                ub_y_rows,
                tla.make_shape(1, HEAD_DIM),
                tla.make_coord(local_row, 0),
            ).store(y)
    input_slot.unlock(pipe=tla.pipes.VECTOR)
    input_slot.lock(pipe=tla.pipes.MTE3)
    gm_k_norm_block = tla.make_tensor(
        gm_k_norm.ptr + row_start.to(tla.Int64) * tla.Int64(HEAD_DIM),
        tla.make_layout(
            tla.make_shape(8, HEAD_DIM),
            tla.make_stride(HEAD_DIM, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(
        gm_k_norm_block,
        tla.tile_view(
            ub_y_rows,
            tla.make_shape(8, HEAD_DIM),
            tla.make_coord(0, 0),
        ),
    )
    input_slot.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def _copy_ln_weight_rows_simt_valid(
    gm_kw,
    gm_weights,
    row_start,
    valid_rows,
    weights_fp32,
):
    """Copy valid kw tail rows into BF16 or FP32 indexer_weights."""
    with tla.vec.func(mode="simt", thread_block_dim=HEAD_DIM):
        tid, _, _ = tla.arch.thread_idx()
        for chunk in tla.range_constexpr(2):
            index = tid + chunk * HEAD_DIM
            row = row_start + index // 32
            col = index % 32
            if row < valid_rows:
                value = gm_kw[row, HEAD_DIM + col]
                if tla.const_expr(weights_fp32 == 1):
                    gm_weights[row, col] = value.to(tla.Float32)
                else:
                    gm_weights[row, col] = value


@tla.jit
def _quantize_k_cache_rows_paged8(
    gm_k_out,
    gm_cache,
    gm_scale_cache,
    gm_slots,
    row_start,
    valid_rows,
    ub_x_rows,
    ub_q_rows,
    ub_scale_rows,
    input_slot,
    output_slot,
    cache_page_stride,
    cache_scale_page_stride,
    total_slots,
):
    """Quantize eight completed K rows with coalesced input and lock windows."""
    row_layout = tla.make_layout(
        tla.make_shape(1, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    scalar_layout = tla.make_layout(
        tla.make_shape(1, 1),
        tla.make_stride(1, 1),
        layoutTag=tla.arch.RowMajor,
    )
    input_slot.lock(pipe=tla.pipes.MTE2)
    gm_k_out_block = tla.make_tensor(
        gm_k_out.ptr + row_start.to(tla.Int64) * tla.Int64(HEAD_DIM),
        tla.make_layout(
            tla.make_shape(8, HEAD_DIM),
            tla.make_stride(HEAD_DIM, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(
        tla.tile_view(
            ub_x_rows,
            tla.make_shape(8, HEAD_DIM),
            tla.make_coord(0, 0),
        ),
        gm_k_out_block,
    )
    input_slot.unlock(pipe=tla.pipes.MTE2)
    input_slot.lock(pipe=tla.pipes.VECTOR)
    output_slot.lock(pipe=tla.pipes.VECTOR)
    for local_row in tla.range_constexpr(8):
        with tla.vec.func(mode="simd"):
            mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            x0 = (
                tla.tile_view(
                    ub_x_rows,
                    tla.make_shape(1, 64),
                    tla.make_coord(local_row, 0),
                )
                .load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16))
                .to(tla.Float32, tla.params.CastParams())
            )
            x1 = (
                tla.tile_view(
                    ub_x_rows,
                    tla.make_shape(1, 64),
                    tla.make_coord(local_row, 1),
                )
                .load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16))
                .to(tla.Float32, tla.params.CastParams())
            )
            amax = tla.max(
                tla.abs(x0, mask=mask),
                tla.abs(x1, mask=mask),
                mask=mask,
            ).reduce(tla.ReductionOp.MAX, mask=mask)
            scale = tla.mul(amax, 1.0 / FP8_MAX)
            amax_v = tla.full(amax, dtype=tla.Float32)
            positive = tla.cmp(amax_v, 0.0, "gt", mask=mask)
            inv = tla.div(
                tla.where(
                    positive,
                    tla.full(FP8_MAX, dtype=tla.Float32),
                    tla.full(0.0, dtype=tla.Float32),
                ),
                tla.where(
                    positive,
                    amax_v,
                    tla.full(1.0, dtype=tla.Float32),
                ),
                mask=mask,
            )
            _store64_fp8(
                tla.mul(x0, inv, mask=mask),
                tla.tile_view(
                    ub_q_rows,
                    tla.make_shape(1, HEAD_DIM),
                    tla.make_coord(local_row, 0),
                ),
                0,
            )
            _store64_fp8(
                tla.mul(x1, inv, mask=mask),
                tla.tile_view(
                    ub_q_rows,
                    tla.make_shape(1, HEAD_DIM),
                    tla.make_coord(local_row, 0),
                ),
                1,
            )
            tla.tile_view(
                ub_scale_rows,
                tla.make_shape(1, 1),
                tla.make_coord(local_row, 0),
            ).store(scale)
    output_slot.unlock(pipe=tla.pipes.VECTOR)
    input_slot.unlock(pipe=tla.pipes.VECTOR)
    output_slot.lock(pipe=tla.pipes.MTE3)
    for local_row in tla.range_constexpr(8):
        row = row_start + local_row
        if row < valid_rows:
            slot = gm_slots[row, 0].to(tla.Int64)
            if slot >= tla.Int64(0):  # noqa: SIM102
                if slot < total_slots:
                    page = slot // tla.Int64(CACHE_ROWS)
                    page_row = slot % tla.Int64(CACHE_ROWS)
                    gm_cache_row = tla.make_tensor(
                        gm_cache.ptr + page * cache_page_stride + page_row * tla.Int64(HEAD_DIM),
                        row_layout,
                    )
                    gm_scale = tla.make_tensor(
                        gm_scale_cache.ptr + page * cache_scale_page_stride + page_row,
                        scalar_layout,
                    )
                    tla.copy(
                        gm_cache_row,
                        tla.tile_view(
                            ub_q_rows,
                            tla.make_shape(1, HEAD_DIM),
                            tla.make_coord(local_row, 0),
                        ),
                    )
                    tla.copy(
                        gm_scale,
                        tla.tile_view(
                            ub_scale_rows,
                            tla.make_shape(1, 1),
                            tla.make_coord(local_row, 0),
                        ),
                    )
    output_slot.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def _combined_qk_post_body(
    gm_post: tla.Tensor,
    gm_kw: tla.Tensor,
    gm_ln_w: tla.Tensor,
    gm_ln_b: tla.Tensor,
    gm_k_norm: tla.Tensor,
    gm_weights: tla.Tensor,
    gm_had: tla.Tensor,
    gm_q_fp8: tla.Tensor,
    gm_q_scale: tla.Tensor,
    gm_k_out: tla.Tensor,
    gm_cache: tla.Tensor,
    gm_scale_cache: tla.Tensor,
    gm_slots: tla.Tensor,
    _l0_k: tla.Constexpr[int],
    _k_first: tla.Constexpr[int],
    q_rows: tla.Int32,
    _q_block_m: tla.Constexpr[int],
    _q_split_m: tla.Constexpr[int],
    _piggyback_k: tla.Constexpr[int],
    _bulk_pig_k: tla.Constexpr[int],
    k_rows: tla.Int32,
    _weights_fp32: tla.Constexpr[int],
    cache_page_stride: tla.Int64,
    cache_scale_page_stride: tla.Int64,
    total_slots: tla.Int64,
) -> None:
    """Shape-independent combined post with K-first block ownership."""
    q_block_m = _q_block_m
    q_half_m = q_block_m // 2
    k_block_m = 16
    q_cube_m = max(q_block_m, k_block_m)
    k_half_m = 8
    l0_k = _l0_k
    q_blocks = (q_rows + q_block_m - 1) // q_block_m
    k_alloc_rows = gm_k_out.origin_shape[0]
    k_blocks = (k_alloc_rows + k_block_m - 1) // k_block_m
    dtype_ab = gm_post.ptr.dtype
    block_idx = tla.arch.block_idx()
    is_k_block = False
    has_k_block = block_idx < k_blocks
    q_block = block_idx
    k_block = block_idx
    if tla.const_expr(_piggyback_k == 0):
        is_k_block = block_idx >= q_blocks
        has_k_block = False
        q_block = block_idx
        k_block = block_idx - q_blocks
        if _k_first:
            is_k_block = block_idx < k_blocks
            q_block = block_idx - k_blocks
            k_block = block_idx
    l1_loaded = tla.flag("qkl_l1", tla.pipes.MTE2, tla.pipes.MTE1)
    l0_ready = tla.flag("qkl_l0", tla.pipes.MTE1, tla.pipes.CUBE)
    l0_free = tla.flag("qkl_l0_free", tla.pipes.CUBE, tla.pipes.MTE1)
    q_had_ready = tla.cross_flag("qkl_q_ready")
    k_had_ready = tla.cross_flag("qkl_k_ready")
    norm_ready0 = tla.cross_flag("qkl_norm0", mode=4)
    norm_ready1 = tla.cross_flag("qkl_norm1", mode=4)
    scale_ready = tla.flag("qkl_scale_ready", tla.pipes.VECTOR, tla.pipes.MTE3)
    input_slot = tla.mutex(resource="qkl_input", id=0)
    output_slot = tla.mutex(resource="qkl_output", id=1)
    ln_input0 = tla.mutex(resource="qkl_ln_input0", id=2)
    ln_input1 = tla.mutex(resource="qkl_ln_input1", id=3)
    l1a_ptr = tla.allocate(q_cube_m * HEAD_DIM, dtype_ab, tla.AddressSpace.l1, 512)
    l1b_ptr = tla.allocate(HEAD_DIM * HEAD_DIM, dtype_ab, tla.AddressSpace.l1, 512)
    l0a_ptr = tla.allocate(q_cube_m * HEAD_DIM, dtype_ab, tla.AddressSpace.l0a, 512)
    l0b_ptr = tla.allocate(HEAD_DIM * HEAD_DIM, dtype_ab, tla.AddressSpace.l0b, 512)
    l0c_ptr = tla.allocate(q_cube_m * HEAD_DIM, tla.Float32, tla.AddressSpace.l0c, 1024)
    ub_had_ptr = tla.allocate(q_block_m * HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256)
    ub_q_ptr = tla.allocate(q_half_m * HEAD_DIM, tla.UInt8, tla.AddressSpace.ub, 256)
    ub_scale_ptr = tla.allocate(q_half_m, tla.Float32, tla.AddressSpace.ub, 256)
    ub_ln_rows_ptr = tla.allocate(
        (k_half_m + 1) * 256,
        tla.BFloat16,
        tla.AddressSpace.ub,
        256,
    )
    ub_ln_y_rows_ptr = tla.allocate(
        (k_half_m + 1) * HEAD_DIM,
        tla.BFloat16,
        tla.AddressSpace.ub,
        256,
    )
    ub_k_x_rows_ptr = tla.allocate(
        (k_half_m + 1) * HEAD_DIM,
        tla.BFloat16,
        tla.AddressSpace.ub,
        256,
    )
    ub_k_q_rows_ptr = tla.allocate(
        (k_half_m + 1) * HEAD_DIM,
        tla.UInt8,
        tla.AddressSpace.ub,
        256,
    )
    ub_k_scale_rows_ptr = tla.allocate(
        (k_half_m + 1) * 64,
        tla.Float32,
        tla.AddressSpace.ub,
        256,
    )
    ln_scratch_ptr = tla.allocate(2048, tla.UInt8, tla.AddressSpace.ub, 256)
    ub_ln_w_ptr = tla.recast_ptr(ln_scratch_ptr + 512, dtype=tla.Float32)
    ub_ln_b_ptr = tla.recast_ptr(ln_scratch_ptr + 1024, dtype=tla.Float32)
    row_layout = tla.make_layout(
        tla.make_shape(1, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    ub_ln_w = tla.make_tensor(ub_ln_w_ptr, row_layout)
    ub_ln_b = tla.make_tensor(ub_ln_b_ptr, row_layout)
    ub_ln_rows = tla.make_tensor(
        ub_ln_rows_ptr,
        tla.make_layout(
            tla.make_shape(k_half_m, 256),
            tla.make_stride(256, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_ln_y_rows = tla.make_tensor(
        ub_ln_y_rows_ptr,
        tla.make_layout(
            tla.make_shape(k_half_m, HEAD_DIM),
            tla.make_stride(HEAD_DIM, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_k_x_rows = tla.make_tensor(
        ub_k_x_rows_ptr,
        tla.make_layout(
            tla.make_shape(k_half_m, HEAD_DIM),
            tla.make_stride(HEAD_DIM, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_k_q_rows = tla.make_tensor(
        ub_k_q_rows_ptr,
        tla.make_layout(
            tla.make_shape(k_half_m, HEAD_DIM),
            tla.make_stride(HEAD_DIM, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_k_scale_rows = tla.make_tensor(
        ub_k_scale_rows_ptr,
        tla.make_layout(
            tla.make_shape(k_half_m, 1),
            tla.make_stride(64, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    l1_b = tla.make_tensor(
        l1b_ptr,
        tla.make_layout_with_tag((HEAD_DIM, HEAD_DIM), dtype_ab, tla.arch.zN),
    )
    with tla.cube():
        if is_k_block:
            tla.cross_core_wait_flag(norm_ready0, tla.pipes.SCALAR, aiv_id=0)
            tla.cross_core_wait_flag(norm_ready1, tla.pipes.SCALAR, aiv_id=1)
            k_base = k_block * k_block_m
            l0_ck = tla.make_tensor(
                l0c_ptr,
                tla.make_layout_with_tag(
                    (k_block_m, HEAD_DIM),
                    tla.Float32,
                    tla.arch.L0Clayout,
                ),
            )
            _ipqw_kpost_full(
                gm_k_norm.ptr + k_base.to(tla.Int64) * tla.Int64(HEAD_DIM),
                gm_had.ptr,
                l1a_ptr,
                l1b_ptr,
                l0a_ptr,
                l0b_ptr,
                l0c_ptr,
            )
            tla.copy(
                tla.tile_view(
                    gm_k_out,
                    tla.make_shape(k_block_m, HEAD_DIM),
                    tla.make_coord(k_block, 0),
                ),
                tla.tile_view(
                    l0_ck,
                    tla.make_shape(k_block_m, HEAD_DIM),
                    tla.make_coord(0, 0),
                ),
                tla.params.CopyL0C2DstParams(unit_flag=0b11),
            )
            tla.pipe_barrier(tla.pipes.FIX)
        else:
            if tla.const_expr(_q_split_m == 1):
                _ipqw_qhad_full(
                    gm_post.ptr + q_block.to(tla.Int64) * tla.Int64(q_block_m * HEAD_DIM),
                    gm_had.ptr,
                    l1a_ptr,
                    l1b_ptr,
                    l0a_ptr,
                    l0b_ptr,
                    l0c_ptr,
                    ub_had_ptr,
                )
            else:
                l1_a = tla.make_tensor(
                    l1a_ptr,
                    tla.make_layout_with_tag((q_block_m, HEAD_DIM), dtype_ab, tla.arch.zN),
                )
                gm_a = tla.tile_view(
                    gm_post,
                    tla.make_shape(q_block_m, HEAD_DIM),
                    tla.make_coord(q_block, 0),
                )
                m_valid = gm_a.origin_shape[0]
                tla.copy(
                    tla.tile_view(
                        l1_a,
                        tla.make_shape(m_valid, HEAD_DIM),
                        tla.make_coord(0, 0),
                    ),
                    gm_a,
                )
                if m_valid < q_block_m:
                    tla.tile_view(
                        l1_a,
                        tla.make_shape(q_block_m - m_valid, HEAD_DIM),
                        tla.make_coord(m_valid, 0),
                    ).fill(0)
                tla.copy(
                    l1_b,
                    tla.tile_view(
                        gm_had,
                        tla.make_shape(HEAD_DIM, HEAD_DIM),
                        tla.make_coord(0, 0),
                    ),
                )
                tla.set_flag(l1_loaded)
                tla.wait_flag(l1_loaded)
                l0_c = tla.make_tensor(
                    l0c_ptr,
                    tla.make_layout_with_tag(
                        (q_block_m, HEAD_DIM),
                        tla.Float32,
                        tla.arch.L0Clayout,
                    ),
                )
                tla.set_flag(l0_free)
                for kk in tla.range(0, HEAD_DIM // l0_k, 1):
                    l1_a_k = tla.tile_view(
                        l1_a,
                        tla.make_shape(q_block_m, l0_k),
                        tla.make_coord(0, kk),
                    )
                    l1_b_k = tla.tile_view(
                        l1_b,
                        tla.make_shape(l0_k, HEAD_DIM),
                        tla.make_coord(kk, 0),
                    )
                    l0_a = tla.make_tensor_like(l0a_ptr, l1_a_k, tla.arch.zN)
                    l0_b = tla.make_tensor_like(l0b_ptr, l1_b_k, tla.arch.nZ)
                    tla.wait_flag(l0_free)
                    tla.copy(l0_a, l1_a_k)
                    tla.copy(l0_b, l1_b_k)
                    tla.set_flag(l0_ready)
                    tla.wait_flag(l0_ready)
                    tla.mmad(
                        l0_c,
                        l0_a,
                        l0_b,
                        init_c=(kk == 0),
                        unit_flag=0b11 if kk == HEAD_DIM // l0_k - 1 else 0b10,
                    )
                    tla.set_flag(l0_free)
                tla.wait_flag(l0_free)
                ub_had = tla.make_tensor(
                    ub_had_ptr,
                    tla.make_layout(
                        tla.make_shape(q_block_m, HEAD_DIM),
                        tla.make_stride(HEAD_DIM, 1),
                        layoutTag=tla.arch.RowMajor,
                    ),
                )
                tla.copy(
                    ub_had,
                    l0_c,
                    tla.params.CopyL0C2DstParams(
                        unit_flag=0b11,
                        l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M,
                    ),
                )
            tla.pipe_barrier(tla.pipes.FIX)
        if is_k_block:
            tla.cross_core_set_flag(k_had_ready, tla.pipes.FIX)
        else:
            tla.cross_core_set_flag(q_had_ready, tla.pipes.FIX)
        tla.pipe_barrier(tla.pipes.ALL)
        pig_k_base = k_block * k_block_m
        pig_l0_ck = tla.make_tensor(
            l0c_ptr,
            tla.make_layout_with_tag(
                (k_block_m, HEAD_DIM),
                tla.Float32,
                tla.arch.L0Clayout,
            ),
        )
        if tla.const_expr(_piggyback_k):  # noqa: SIM102
            if has_k_block:
                tla.cross_core_wait_flag(norm_ready0, tla.pipes.SCALAR, aiv_id=0)
                tla.cross_core_wait_flag(norm_ready1, tla.pipes.SCALAR, aiv_id=1)
                _ipqw_kpost_full(
                    gm_k_norm.ptr + pig_k_base.to(tla.Int64) * tla.Int64(HEAD_DIM),
                    gm_had.ptr,
                    l1a_ptr,
                    l1b_ptr,
                    l0a_ptr,
                    l0b_ptr,
                    l0c_ptr,
                )
                tla.copy(
                    tla.tile_view(
                        gm_k_out,
                        tla.make_shape(k_block_m, HEAD_DIM),
                        tla.make_coord(k_block, 0),
                    ),
                    tla.tile_view(
                        pig_l0_ck,
                        tla.make_shape(k_block_m, HEAD_DIM),
                        tla.make_coord(0, 0),
                    ),
                    tla.params.CopyL0C2DstParams(unit_flag=0b11),
                )
                tla.pipe_barrier(tla.pipes.FIX)
                tla.cross_core_set_flag(k_had_ready, tla.pipes.FIX)
                tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        vec_idx = tla.arch.sub_block_idx()
        if is_k_block or has_k_block:
            k_block_ln = k_block
            if vec_idx == 0:
                ln_input0.lock(pipe=tla.pipes.MTE2)
                tla.copy(ub_ln_w, gm_ln_w)
                tla.copy(ub_ln_b, gm_ln_b)
                ln_input0.unlock(pipe=tla.pipes.MTE2)
                ln_row_base0 = k_block_ln * k_block_m
                _layer_norm_simd_hoisted_rows8(
                    gm_kw,
                    ub_ln_rows,
                    ub_ln_w,
                    ub_ln_b,
                    ub_ln_y_rows,
                    gm_k_norm,
                    ln_row_base0,
                    ln_input0,
                )
                _copy_ln_weight_rows_simt_valid(
                    gm_kw,
                    gm_weights,
                    ln_row_base0,
                    k_rows,
                    _weights_fp32,
                )
                tla.data_sync_barrier(tla.params.DsbTarget.GM)
                tla.pipe_barrier(tla.pipes.MTE3)
                tla.cross_core_set_flag(norm_ready0, tla.pipes.MTE3, aiv_id=0)
            else:
                ln_input1.lock(pipe=tla.pipes.MTE2)
                tla.copy(ub_ln_w, gm_ln_w)
                tla.copy(ub_ln_b, gm_ln_b)
                ln_input1.unlock(pipe=tla.pipes.MTE2)
                ln_row_base1 = k_block_ln * k_block_m + k_half_m
                _layer_norm_simd_hoisted_rows8(
                    gm_kw,
                    ub_ln_rows,
                    ub_ln_w,
                    ub_ln_b,
                    ub_ln_y_rows,
                    gm_k_norm,
                    ln_row_base1,
                    ln_input1,
                )
                _copy_ln_weight_rows_simt_valid(
                    gm_kw,
                    gm_weights,
                    ln_row_base1,
                    k_rows,
                    _weights_fp32,
                )
                tla.data_sync_barrier(tla.params.DsbTarget.GM)
                tla.pipe_barrier(tla.pipes.MTE3)
                tla.cross_core_set_flag(norm_ready1, tla.pipes.MTE3, aiv_id=1)
        if is_k_block:
            tla.cross_core_wait_flag(k_had_ready, tla.pipes.VECTOR)
        else:
            tla.cross_core_wait_flag(q_had_ready, tla.pipes.VECTOR)
        tla.pipe_barrier(tla.pipes.ALL)
        if is_k_block:
            quant_row_base = k_block * k_block_m + vec_idx * k_half_m
            _quantize_k_cache_rows_paged8(
                gm_k_out,
                gm_cache,
                gm_scale_cache,
                gm_slots,
                quant_row_base,
                k_rows,
                ub_k_x_rows,
                ub_k_q_rows,
                ub_k_scale_rows,
                input_slot,
                output_slot,
                cache_page_stride,
                cache_scale_page_stride,
                total_slots,
            )
        else:
            if tla.const_expr(_q_split_m == 1):
                start = q_block * q_block_m + vec_idx * q_half_m
                _quantize_q_ub_tile32_valid(
                    ub_had_ptr,
                    gm_q_fp8,
                    gm_q_scale,
                    start,
                    q_rows,
                    ub_q_ptr,
                    ub_scale_ptr,
                    output_slot,
                    scale_ready,
                    q_half_m,
                )
            else:
                q_vector_m = q_block_m // 2
                start = q_block * q_block_m + vec_idx * q_vector_m
                _quantize_q_ub_tile32_valid(
                    ub_had_ptr,
                    gm_q_fp8,
                    gm_q_scale,
                    start,
                    q_rows,
                    ub_q_ptr,
                    ub_scale_ptr,
                    output_slot,
                    scale_ready,
                    q_vector_m,
                )
        if has_k_block:
            tla.cross_core_wait_flag(k_had_ready, tla.pipes.VECTOR)
            tla.pipe_barrier(tla.pipes.ALL)
            pig_row_base = k_block * k_block_m + vec_idx * k_half_m
            _quantize_k_cache_rows_paged8(
                gm_k_out,
                gm_cache,
                gm_scale_cache,
                gm_slots,
                pig_row_base,
                k_rows,
                ub_k_x_rows,
                ub_k_q_rows,
                ub_k_scale_rows,
                input_slot,
                output_slot,
                cache_page_stride,
                cache_scale_page_stride,
                total_slots,
            )
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def combined_qk_post_t96_ln_kernel(
    gm_post: tla.Tensor,
    gm_kw: tla.Tensor,
    gm_ln_w: tla.Tensor,
    gm_ln_b: tla.Tensor,
    gm_k_norm: tla.Tensor,
    gm_weights: tla.Tensor,
    gm_had: tla.Tensor,
    gm_q_fp8: tla.Tensor,
    gm_q_scale: tla.Tensor,
    gm_k_out: tla.Tensor,
    gm_cache: tla.Tensor,
    gm_scale_cache: tla.Tensor,
    gm_slots: tla.Tensor,
    _l0_k: tla.Constexpr[int],
    _k_first: tla.Constexpr[int],
    _q_rows: tla.Constexpr[int],
    _q_block_m: tla.Constexpr[int],
    _q_split_m: tla.Constexpr[int],
    _piggyback_k: tla.Constexpr[int],
    _bulk_pig_k: tla.Constexpr[int],
    _k_valid_rows: tla.Constexpr[int],
    _weights_fp32: tla.Constexpr[int],
    cache_page_stride: tla.Int64,
    cache_scale_page_stride: tla.Int64,
    total_slots: tla.Int64,
) -> None:
    _combined_qk_post_body(
        gm_post,
        gm_kw,
        gm_ln_w,
        gm_ln_b,
        gm_k_norm,
        gm_weights,
        gm_had,
        gm_q_fp8,
        gm_q_scale,
        gm_k_out,
        gm_cache,
        gm_scale_cache,
        gm_slots,
        _l0_k,
        _k_first,
        tla.Int32(_q_rows),
        _q_block_m,
        _q_split_m,
        _piggyback_k,
        _bulk_pig_k,
        tla.Int32(_k_valid_rows),
        _weights_fp32,
        cache_page_stride,
        cache_scale_page_stride,
        total_slots,
    )


@tla.jit
def _quantize_q_ub_tile32_valid(
    ub_had_ptr,
    gm_q,
    gm_scale,
    start,
    valid_rows,
    ub_q_ptr,
    ub_scale_ptr,
    output_slot,
    scale_ready,
    tile_rows,
):
    row_layout = tla.make_layout(
        tla.make_shape(1, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    tile_layout = tla.make_layout(
        tla.make_shape(tile_rows, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    ub_had = tla.make_tensor(ub_had_ptr, tile_layout)
    ub_q = tla.make_tensor(ub_q_ptr, tile_layout)
    ub_scale = tla.make_tensor(
        ub_scale_ptr,
        tla.make_layout(
            tla.make_shape(tile_rows),
            tla.make_stride(1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    cast_bf16 = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ZERO,
        sat_mode=tla.params.SatMode.NOSAT,
        round_mode=tla.params.RoundMode.CAST_ROUND,
    )
    widen = tla.params.CastParams()
    output_slot.lock(pipe=tla.pipes.VECTOR)
    with tla.vec.func(mode="simd"):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        scale_mask, _ = tla.update_mask(1, dtype=tla.Float32)
        for local_row in tla.range(0, tile_rows, 1):
            ub_q_row = tla.make_tensor(
                ub_q_ptr + local_row * HEAD_DIM,
                row_layout,
            )
            x0 = tla.tile_view(
                ub_had,
                tla.make_shape(1, 64),
                tla.make_coord(local_row, 0),
            ).load()
            x1 = tla.tile_view(
                ub_had,
                tla.make_shape(1, 64),
                tla.make_coord(local_row, 1),
            ).load()
            x0 = x0.to(tla.BFloat16, cast_bf16, mask=mask).to(tla.Float32, widen)
            x1 = x1.to(tla.BFloat16, cast_bf16, mask=mask).to(tla.Float32, widen)
            amax = tla.max(
                tla.abs(x0, mask=mask).reduce(tla.ReductionOp.MAX, mask=mask),
                tla.abs(x1, mask=mask).reduce(tla.ReductionOp.MAX, mask=mask),
                mask=mask,
            )
            scale = tla.mul(amax, 1.0 / FP8_MAX)
            amax_v = tla.full(amax, dtype=tla.Float32)
            positive = tla.cmp(amax_v, 0.0, "gt", mask=mask)
            inv = tla.div(
                tla.where(
                    positive,
                    tla.full(FP8_MAX, dtype=tla.Float32),
                    tla.full(0.0, dtype=tla.Float32),
                ),
                tla.where(
                    positive,
                    amax_v,
                    tla.full(1.0, dtype=tla.Float32),
                ),
                mask=mask,
            )
            _store64_fp8(tla.mul(x0, inv, mask=mask), ub_q_row, 0)
            _store64_fp8(tla.mul(x1, inv, mask=mask), ub_q_row, 1)
            tla.scatter(
                ub_scale,
                tla.full(scale, dtype=tla.Float32),
                tla.full(local_row, dtype=tla.UInt32),
                mask=scale_mask,
            )
    output_slot.unlock(pipe=tla.pipes.VECTOR)
    tla.set_flag(scale_ready)
    tla.wait_flag(scale_ready)
    output_slot.lock(pipe=tla.pipes.MTE3)
    for q_chunk in tla.range(0, tile_rows // 8, 1):
        chunk_row = start + q_chunk * 8
        if chunk_row < valid_rows:
            gm_q_chunk = tla.tile_view(
                gm_q,
                tla.make_shape(8, HEAD_DIM),
                tla.make_coord(start // 8 + q_chunk, 0),
            )
            ub_q_chunk = tla.tile_view(
                ub_q,
                tla.make_shape(8, HEAD_DIM),
                tla.make_coord(q_chunk, 0),
            )
            tla.copy(gm_q_chunk, ub_q_chunk)
            scale_layout = tla.make_layout(
                tla.make_shape(8),
                tla.make_stride(1),
                layoutTag=tla.arch.RowMajor,
            )
            gm_scale_chunk = tla.make_tensor(
                gm_scale.ptr + chunk_row.to(tla.Int64),
                scale_layout,
            )
            ub_scale_chunk = tla.make_tensor(
                ub_scale_ptr + q_chunk * 8,
                scale_layout,
            )
            tla.copy(gm_scale_chunk, ub_scale_chunk)
    output_slot.unlock(pipe=tla.pipes.MTE3)


def _bind(value, layout, origin_shape=None, element_type=None):
    return from_dlpack(
        value,
        layout_tag=layout,
        origin_shape=origin_shape,
        element_type=element_type,
    ).mark_layout_dynamic()


def _bind_static(value, layout, origin_shape=None, element_type=None):
    return from_dlpack(
        value,
        layout_tag=layout,
        origin_shape=origin_shape,
        element_type=element_type,
    )


def _bind_fp8_weight_raw(weight, native_layout):
    """Bind native FRACTAL_NZ storage as a flat byte pointer without repacking.

    The kernel parameter itself must remain a regular RowMajor host tensor for
    ABI lowering. The device body reconstructs the physical zN view from this
    pointer, so no 6 MiB transient copy is created.
    """
    if int(weight.element_size()) != 1:
        raise ValueError("FP8 NZ weight must use a one-byte element dtype")
    if native_layout not in ("nz", "nz_transposed"):
        raise ValueError(f"unsupported native FP8 weight layout: {native_layout}")
    bits = weight.view(torch.uint8)
    flat = torch.as_strided(
        bits,
        (bits.numel(),),
        (1,),
        storage_offset=bits.storage_offset(),
    )
    return _bind(
        flat,
        tla.arch.RowMajor,
        (flat.numel(),),
        tla.Float8E4M3FN,
    )


def _cache_layout(k_cache, k_scale_cache):
    """Validate page-local contiguity and return dynamic page strides."""
    if len(k_cache.shape) != 4 or tuple(k_cache.shape[1:]) != (
        CACHE_ROWS,
        1,
        HEAD_DIM,
    ):
        raise ValueError("k_cache must have shape [pages,128,1,128]")
    pages = int(k_cache.shape[0])
    if pages < 1:
        raise ValueError("k_cache must contain at least one page")
    if tuple(k_scale_cache.shape) != (pages, CACHE_ROWS, 1, 1):
        raise ValueError("k_scale_cache must have shape [pages,128,1,1] matching k_cache")
    if int(k_cache.stride(1)) != HEAD_DIM or int(k_cache.stride(3)) != 1:
        raise ValueError("k_cache pages must be internally contiguous")
    if int(k_scale_cache.stride(1)) != 1:
        raise ValueError("k_scale_cache pages must be internally contiguous")
    cache_page_stride = int(k_cache.stride(0))
    cache_scale_page_stride = int(k_scale_cache.stride(0))
    if cache_page_stride < CACHE_ROWS * HEAD_DIM:
        raise ValueError("k_cache page stride overlaps adjacent pages")
    if cache_scale_page_stride < CACHE_ROWS:
        raise ValueError("k_scale_cache page stride overlaps adjacent pages")
    return cache_page_stride, cache_scale_page_stride


def _validate_slot_values(values, total_slots):
    """Reject duplicate or out-of-range cache slots before any device write."""
    if len(values) > total_slots:
        raise ValueError("slots exceed cache capacity")
    seen = set()
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("slots must have an integer dtype")  # noqa: TRY004
        if value < 0 or value >= total_slots:
            raise ValueError(f"slot {value} is outside cache slot range [0,{total_slots})")
        if value in seen:
            raise ValueError(f"duplicate cache slot: {value}")
        seen.add(value)


def _validate_slots(slots, total_slots):
    """Validate the host-visible slot namespace used by the cache scatter."""
    if slots.ndim != 1:
        raise ValueError("slots must be one-dimensional")
    values = slots.detach().to(device="cpu", copy=True).tolist()
    if not isinstance(values, list):
        raise ValueError("slots must be a one-dimensional tensor")  # noqa: TRY004
    _validate_slot_values(values, total_slots)


def _as_uint8_fp8(tensor, name):
    """Accept uint8 or native 8-bit FP8/E8M0 tensors without a device copy."""
    if tensor.dtype == torch.uint8:
        return tensor
    dtype_name = str(tensor.dtype).lower()
    if int(tensor.element_size()) == 1 and ("float8" in dtype_name or "e4m3" in dtype_name or "e8m0" in dtype_name):
        return tensor.view(torch.uint8)
    raise TypeError(f"{name} must be uint8 or an 8-bit FP8/E8M0 dtype")


def _npu_format(tensor):
    npu_ops = getattr(torch.ops, "npu", None)
    raw_op = getattr(npu_ops, "get_npu_format", None) if npu_ops is not None else None
    if raw_op is not None:
        try:
            return int(raw_op(tensor))
        except (AttributeError, RuntimeError, TypeError, ValueError):
            pass
    getter = getattr(torch_npu, "get_npu_format", None)
    if getter is not None:
        try:
            return int(getter(tensor))
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return None
    return None


def _detect_wq_b_native_layout(weight):
    shape = tuple(weight.shape)
    if _npu_format(weight) == 29:
        if shape in ((NUM_HEADS * HEAD_DIM, Q_LORA), (48, 256, 16, 32)):
            return "nz"
        if shape in ((Q_LORA, NUM_HEADS * HEAD_DIM), (128, 96, 16, 32)):
            return "nz_transposed"
        raise ValueError(f"unsupported wq_b FRACTAL_NZ shape: {shape}")
    if shape != (NUM_HEADS * HEAD_DIM, Q_LORA):
        raise ValueError("wq_b shape mismatch")
    return None


def _cache_storage_tensor(tensor):
    """Expose the full backing storage without copying a paged view."""
    element_size = int(tensor.element_size())
    storage_offset = int(tensor.storage_offset())
    offset_bytes = storage_offset * element_size
    storage_bytes = int(tensor.untyped_storage().nbytes())
    if storage_bytes <= offset_bytes:
        raise ValueError("cache view has no addressable backing storage")
    elements = (storage_bytes - offset_bytes) // element_size
    return torch.as_strided(
        tensor,
        (elements,),
        (1,),
        storage_offset=storage_offset,
    )


def _bind_cache_storage(value):
    return _bind_static(_cache_storage_tensor(value), tla.arch.RowMajor)


def _post_q_block_m(t):
    """Group more rows per block above T=192 without changing K reduction."""
    return 256 if t >= 193 else DETERMINISTIC_Q_BLOCK_M


_ARTIFACTS = {}
_SCALE_B_CACHE = {}
_PACKED_Q_WEIGHT_CACHE = {}
_PACKED_K_WEIGHT_CACHE = {}
_ARTIFACT_LOCK = threading.RLock()
_PACK_CACHE_LOCK = threading.RLock()
_PACK_CACHE_MAX_ENTRIES = 8


def _tensor_version(tensor):
    """Return a version counter, or -1 for immutable inference tensors."""
    try:
        return int(tensor._version)
    except RuntimeError:
        return -1


def _pack_cache_key(tensor):
    """Identify a tensor view by backing address and layout, not Python identity."""
    return (
        tensor.device,
        tensor.data_ptr(),
        int(tensor.storage_offset()),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        _tensor_version(tensor),
    )


def _cache_anchor(tensor):
    """Anchor cache lifetime on the backing storage, not a transient dtype view."""
    try:
        return tensor.untyped_storage()
    except RuntimeError:
        base = getattr(tensor, "_base", None)
        return tensor if base is None else base


def _pack_cache_get(cache, key):
    entry = cache.get(key)
    if entry is None:
        return None
    if entry[0]() is None:
        cache.pop(key, None)
        return None
    return entry[1]


def _pack_cache_put(cache, key, source, value):
    cache[key] = (weakref.ref(_cache_anchor(source)), value)
    while len(cache) > _PACK_CACHE_MAX_ENTRIES:
        cache.pop(next(iter(cache)))


def _synchronize_pack_stream(device):
    """Make a newly packed cache tensor visible to later streams."""
    torch.npu.current_stream(device).synchronize()


def _artifact(key, factory):
    with _ARTIFACT_LOCK:
        artifact = _ARTIFACTS.get(key)
        if artifact is None:
            artifact = factory()
            _ARTIFACTS[key] = artifact
        return artifact


def _launch(artifact, args, block_num, device):
    artifact(
        *args,
        block_num=block_num,
        stream=torch.npu.current_stream(device).npu_stream,
    )


def _fractal_scale_b(scale: torch.Tensor) -> torch.Tensor:
    key = _pack_cache_key(scale)
    with _PACK_CACHE_LOCK:
        cached = _pack_cache_get(_SCALE_B_CACHE, key)
        if cached is not None:
            return cached
        value = scale.permute(1, 0, 2).reshape(scale.shape[1], 48).contiguous()
        _synchronize_pack_stream(scale.device)
        _pack_cache_put(_SCALE_B_CACHE, key, scale, value)
        return value


def _packed_q_weight_nz(weight: torch.Tensor) -> torch.Tensor:
    """Cache Q FP8 weights in a reusable GM nZ representation."""
    cols = int(weight.shape[0])
    rows = int(weight.shape[1])
    if rows % 32 or cols % 16:
        raise ValueError("Q weight dimensions must be nZ-aligned")
    key = _pack_cache_key(weight)
    with _PACK_CACHE_LOCK:
        cached = _pack_cache_get(_PACKED_Q_WEIGHT_CACHE, key)
        if cached is not None:
            return cached
        packed = torch.empty(rows * cols, dtype=weight.dtype, device=weight.device)
        row_groups = rows // 32
        col_groups = cols // 16
        packed_nz = torch.as_strided(
            packed,
            (row_groups, 32, col_groups, 16),
            (col_groups * 512, 1, 512, 32),
        )
        packed_nz.copy_(weight.reshape(col_groups, 16, row_groups, 32).permute(2, 3, 0, 1))
        _synchronize_pack_stream(weight.device)
        _pack_cache_put(_PACKED_Q_WEIGHT_CACHE, key, weight, packed)
        return packed


def _packed_k_weight_nz(weight: torch.Tensor) -> torch.Tensor:
    """Cache BF16 K weights in 16x16 GM nZ fractals."""
    cols = int(weight.shape[0])
    rows = int(weight.shape[1])
    if rows % 16 or cols % 16:
        raise ValueError("K weight dimensions must be nZ-aligned")
    key = _pack_cache_key(weight)
    with _PACK_CACHE_LOCK:
        cached = _pack_cache_get(_PACKED_K_WEIGHT_CACHE, key)
        if cached is not None:
            return cached
        packed = torch.empty(rows * cols, dtype=weight.dtype, device=weight.device)
        packed.view(rows // 16, cols, 16).copy_(weight.view(cols, rows // 16, 16).permute(1, 0, 2))
        _synchronize_pack_stream(weight.device)
        _pack_cache_put(_PACKED_K_WEIGHT_CACHE, key, weight, packed)
        return packed


def _bind_bf16(value, origin_shape, layout=None):
    return _bind(value, layout or tla.arch.RowMajor, origin_shape)


def _run_qk_projection_low_t(
    hidden,
    wk_w,
    q_c,
    q_c_scale,
    wq_b,
    wq_b_scale,
    t,
    device_index,
    q_tn,
    q_tk,
    interleave_qk,
    k_tm,
    k_tn,
    k_tk,
    out=None,
    kw_out=None,
    q_b_native_layout=None,
):
    q_small_tn = 128
    q_split_tiles = 0
    q_head_major = 0
    q_a = _bind_static(
        q_c,
        tla.arch.RowMajor,
        (t, Q_LORA),
        tla.Float8E4M3FN,
    )
    if q_b_native_layout is None:
        q_b = _bind(
            _packed_q_weight_nz(wq_b),
            tla.arch.nZ,
            (Q_LORA, NUM_HEADS * HEAD_DIM),
            tla.Float8E4M3FN,
        )
    else:
        q_b = _bind_fp8_weight_raw(wq_b, q_b_native_layout)
    q_sa = _bind(
        q_c_scale.reshape(t, 48),
        tla.arch.RowMajorMxScaleA,
        (t, 48),
        tla.Float8E8M0,
    )
    q_sb = _bind(
        _fractal_scale_b(wq_b_scale).reshape(NUM_HEADS * HEAD_DIM, 48),
        tla.arch.ColMajorMxScaleB,
        (48, NUM_HEADS * HEAD_DIM),
        tla.Float8E8M0,
    )
    if out is None:
        out = torch.empty(
            (t, NUM_HEADS * HEAD_DIM),
            dtype=torch.bfloat16,
            device=q_c.device,
        )
    q_c_t = _bind_static(out, tla.arch.RowMajor, (t, NUM_HEADS * HEAD_DIM))
    if kw_out is None:
        kw_rows = (t + k_tm - 1) // k_tm * k_tm
        kw_out = torch.empty((kw_rows, KW_WIDTH), dtype=torch.bfloat16, device=q_c.device)
    k_a = _bind_static(
        hidden,
        tla.arch.RowMajor,
        (t, HIDDEN),
    )
    k_b = _bind_bf16(
        _packed_k_weight_nz(wk_w),
        (HIDDEN, KW_WIDTH),
        tla.arch.nZ,
    )
    k_c = _bind_static(
        kw_out,
        tla.arch.RowMajor,
        (kw_out.shape[0], KW_WIDTH),
    )
    artifact = _artifact(
        (
            "qk_projection_low_t",
            t,
            q_tn,
            q_tk,
            q_head_major,
            q_split_tiles,
            q_small_tn,
            interleave_qk,
            k_tm,
            k_tn,
            k_tk,
            device_index,
            q_b_native_layout,
        ),
        lambda: tla.compile(
            qk_projection_low_t_kernel,
            q_a,
            q_b,
            q_sa,
            q_sb,
            q_c_t,
            k_a,
            k_b,
            k_c,
            q_tn,
            q_tk,
            q_head_major,
            q_split_tiles,
            q_small_tn,
            interleave_qk,
            k_tm,
            k_tn,
            k_tk,
            0,
            1 if q_b_native_layout == "nz_transposed" else 0,
            1 if q_b_native_layout is not None else 0,
            options="--npu-arch 3510",
        ),
    )
    _launch(
        artifact,
        (q_a, q_b, q_sa, q_sb, q_c_t, k_a, k_b, k_c),
        ((t + 127) // 128) * (NUM_HEADS * HEAD_DIM // q_tn)
        + q_split_tiles
        + ((t + k_tm - 1) // k_tm) * ((KW_WIDTH + k_tn - 1) // k_tn),
        q_c.device,
    )
    return out, kw_out


def _run_combined_qk_post_t96_ln(
    post_input,
    kw,
    ln_w,
    ln_b,
    k_norm,
    weights,
    had,
    k_cache,
    k_scale_cache,
    slots,
    t,
    device_index,
    q_fp8_out=None,
    q_scale_out=None,
    k_bf16_out=None,
):
    rows = t * NUM_HEADS
    cache_page_stride, cache_scale_page_stride = _cache_layout(k_cache, k_scale_cache)
    cache_page_stride_t = tla.Int64(cache_page_stride)
    cache_scale_page_stride_t = tla.Int64(cache_scale_page_stride)
    total_slots = int(k_cache.shape[0]) * CACHE_ROWS
    total_slots_t = tla.Int64(total_slots)
    weights_fp32 = 1 if weights.dtype == torch.float32 else 0
    total_rows = post_input.shape[0]
    device = post_input.device
    if q_fp8_out is None:
        q_fp8_storage = torch.empty(
            (rows, HEAD_DIM),
            dtype=torch.uint8,
            device=device,
        )
    else:
        if tuple(q_fp8_out.shape) != (rows, HEAD_DIM):
            raise ValueError("q_fp8_out shape mismatch")
        q_fp8_storage = q_fp8_out
    if q_scale_out is None:
        q_scale_storage = torch.empty(
            (rows, 1),
            dtype=torch.float32,
            device=device,
        )
    else:
        if tuple(q_scale_out.shape) == (rows,):
            q_scale_storage = q_scale_out.view(rows, 1)
        elif tuple(q_scale_out.shape) == (rows, 1):
            q_scale_storage = q_scale_out
        else:
            raise ValueError("q_scale_out shape mismatch")
    k_storage_rows = k_norm.shape[0]
    k_bf16 = torch.empty(
        (k_storage_rows, HEAD_DIM),
        dtype=torch.bfloat16,
        device=device,
    )
    post_t = _bind_static(post_input, tla.arch.RowMajor, (total_rows, HEAD_DIM))
    kw_t = _bind_static(kw, tla.arch.RowMajor, (kw.shape[0], KW_WIDTH))
    ln_w_t = _bind_static(ln_w, tla.arch.RowMajor, (1, HEAD_DIM))
    ln_b_t = _bind_static(ln_b, tla.arch.RowMajor, (1, HEAD_DIM))
    kn_t = _bind_static(k_norm, tla.arch.RowMajor, (k_norm.shape[0], HEAD_DIM))
    weights_t = _bind_static(
        weights,
        tla.arch.RowMajor,
        (weights.shape[0], 32),
    )
    had_t = _bind_static(had, tla.arch.RowMajor, (HEAD_DIM, HEAD_DIM))
    q_t = _bind_static(
        q_fp8_storage,
        tla.arch.RowMajor,
        (q_fp8_storage.shape[0], HEAD_DIM),
    )
    qs_t = _bind_static(
        q_scale_storage,
        tla.arch.RowMajor,
        (q_scale_storage.shape[0], 1),
    )
    ko_t = _bind_static(
        k_bf16,
        tla.arch.RowMajor,
        (k_storage_rows, HEAD_DIM),
    )
    cache_t = _bind_cache_storage(k_cache)
    cache_scale_t = _bind_cache_storage(k_scale_cache)
    slots_t = _bind_static(slots, tla.arch.RowMajor, (t, 1))
    l0_k = 64
    k_first = 1
    k_storage_rows = int(k_norm.shape[0])
    q_blocks = (rows + DETERMINISTIC_Q_BLOCK_M - 1) // DETERMINISTIC_Q_BLOCK_M
    k_blocks = (k_storage_rows + DETERMINISTIC_K_BLOCK_M - 1) // DETERMINISTIC_K_BLOCK_M
    piggyback_k = 1 if q_blocks + k_blocks > 32 else 0
    bulk_pig_k = 0
    q_block_m = _post_q_block_m(t)
    q_split_m = 1 if q_block_m == DETERMINISTIC_Q_BLOCK_M else 0
    artifact = _artifact(
        (
            "combined_qk_post_t96_ln",
            t,
            l0_k,
            k_first,
            q_block_m,
            q_split_m,
            piggyback_k,
            bulk_pig_k,
            device_index,
            weights_fp32,
        ),
        lambda: tla.compile(
            combined_qk_post_t96_ln_kernel,
            post_t,
            kw_t,
            ln_w_t,
            ln_b_t,
            kn_t,
            weights_t,
            had_t,
            q_t,
            qs_t,
            ko_t,
            cache_t,
            cache_scale_t,
            slots_t,
            l0_k,
            k_first,
            rows,
            q_block_m,
            q_split_m,
            piggyback_k,
            bulk_pig_k,
            t,
            weights_fp32,
            cache_page_stride_t,
            cache_scale_page_stride_t,
            total_slots_t,
            options="--npu-arch 3510",
        ),
    )
    _launch(
        artifact,
        (
            post_t,
            kw_t,
            ln_w_t,
            ln_b_t,
            kn_t,
            weights_t,
            had_t,
            q_t,
            qs_t,
            ko_t,
            cache_t,
            cache_scale_t,
            slots_t,
            cache_page_stride_t,
            cache_scale_page_stride_t,
            total_slots_t,
        ),
        (rows + q_block_m - 1) // q_block_m + (0 if piggyback_k else (k_storage_rows + 15) // 16),
        device,
    )
    if k_bf16_out is not None:
        if tuple(k_bf16_out.shape) != (t, HEAD_DIM):
            raise ValueError("k_bf16_out shape mismatch")
        k_bf16_out.copy_(k_bf16[:t])
    return (
        q_fp8_out if q_fp8_out is not None else q_fp8_storage[:rows],
        q_scale_out if q_scale_out is not None else q_scale_storage[:rows].reshape(rows),
        k_bf16_out if k_bf16_out is not None else k_bf16[:t],
    )


def _run_deterministic(
    t,
    hidden,
    wk_w,
    q_c,
    q_c_scale,
    wq_b,
    wq_b_scale,
    ln_w,
    ln_b,
    had,
    k_cache,
    k_scale_cache,
    slots,
    device_index,
    q_fp8_out=None,
    q_scale_out=None,
    weights_out=None,
    k_bf16_out=None,
    sync=True,
    wq_b_native_layout=None,
):
    """Execute the shape-independent deterministic compute order."""
    device = hidden.device
    q_block_m = _post_q_block_m(t)
    q_storage_rows = (t * NUM_HEADS + q_block_m - 1) // q_block_m * q_block_m
    k_storage_rows = ((t + DETERMINISTIC_K_TM - 1) // DETERMINISTIC_K_TM) * DETERMINISTIC_K_TM
    post_input = torch.empty(
        (q_storage_rows + k_storage_rows, HEAD_DIM),
        dtype=torch.bfloat16,
        device=device,
    )
    q_li_out = post_input[: t * NUM_HEADS].view(t, NUM_HEADS * HEAD_DIM)
    kw_projection_storage = torch.empty(
        (k_storage_rows, KW_WIDTH),
        dtype=torch.bfloat16,
        device=device,
    )
    _, kw_projection_storage = _run_qk_projection_low_t(
        hidden,
        wk_w,
        q_c,
        q_c_scale,
        wq_b,
        wq_b_scale,
        t,
        device_index,
        DETERMINISTIC_Q_TN,
        DETERMINISTIC_Q_TK,
        1,
        DETERMINISTIC_K_TM,
        DETERMINISTIC_K_TN,
        DETERMINISTIC_K_TK,
        out=q_li_out,
        kw_out=kw_projection_storage,
        q_b_native_layout=wq_b_native_layout,
    )
    kw = kw_projection_storage[:k_storage_rows]
    k_norm = post_input[q_storage_rows : q_storage_rows + k_storage_rows]
    if weights_out is None:
        weights = torch.empty(
            (t, 32),
            dtype=torch.bfloat16,
            device=device,
        )
    else:
        if tuple(weights_out.shape) != (t, 32):
            raise ValueError("weights_out shape mismatch")
        if weights_out.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError("weights_out must be bfloat16 or float32")
        weights = weights_out
    q_fp8, q_scale, k_bf16 = _run_combined_qk_post_t96_ln(
        post_input,
        kw,
        ln_w,
        ln_b,
        k_norm,
        weights,
        had,
        k_cache,
        k_scale_cache,
        slots,
        t,
        device_index,
        q_fp8_out=q_fp8_out,
        q_scale_out=q_scale_out,
        k_bf16_out=k_bf16_out,
    )
    if sync:
        torch.npu.synchronize()
    return (
        q_fp8,
        q_scale.reshape(t * NUM_HEADS),
        k_bf16,
        weights,
    )


def run(
    hidden_states,
    wk_weights,
    q_c,
    q_c_scale,
    wqb_weights,
    wqb_weights_scale,
    ln_w,
    ln_b,
    hadamard,
    k_cache,
    k_scale_cache,
    slots,
):
    """Return deterministic ``(q_fp8, q_scale, k_bf16, indexer_weights)``.

    All T values use the same fixed Q/K projection and post-processing tile
    schedule. Tail padding therefore cannot change the FP32 accumulation
    order of any real token.
    """
    t = int(hidden_states.shape[0])
    device = hidden_states.device
    device_index = device.index or 0
    if t < 1 or t > 256:
        raise ValueError("T must be in 1..256")
    if tuple(q_c.shape) != (t, Q_LORA):
        raise ValueError("q_c shape mismatch")
    wqb_weights_native_layout = _detect_wq_b_native_layout(wqb_weights)
    if tuple(q_c_scale.shape) != (t, 24, 2):
        raise ValueError("q_c_scale shape mismatch")
    if tuple(wqb_weights_scale.shape) != (24, NUM_HEADS * HEAD_DIM, 2):
        raise ValueError("wqb_weights_scale shape mismatch")
    if tuple(wk_weights.shape) != (KW_WIDTH, HIDDEN):
        raise ValueError("wk_weights shape mismatch")
    if tuple(slots.shape) != (t,):
        raise ValueError("slots shape mismatch")
    q_c = _as_uint8_fp8(q_c, "q_c")
    q_c_scale = _as_uint8_fp8(q_c_scale, "q_c_scale")
    if wqb_weights_native_layout is None:
        wqb_weights = _as_uint8_fp8(wqb_weights, "wqb_weights")
    wqb_weights_scale = _as_uint8_fp8(wqb_weights_scale, "wqb_weights_scale")
    k_cache = _as_uint8_fp8(k_cache, "k_cache")
    _cache_layout(k_cache, k_scale_cache)
    _validate_slots(slots, int(k_cache.shape[0]) * CACHE_ROWS)
    return _run_deterministic(
        t,
        hidden_states,
        wk_weights,
        q_c,
        q_c_scale,
        wqb_weights,
        wqb_weights_scale,
        ln_w,
        ln_b,
        hadamard,
        k_cache,
        k_scale_cache,
        slots,
        device_index,
        wq_b_native_layout=wqb_weights_native_layout,
    )
