/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
*/

/*!
 * \file quant_flash_attn_block_cube_mxfp4.h
 * \brief
 */
#ifndef QUANT_FLASH_ATTN_BLOCK_CUBE_MXFP4_H_
#define QUANT_FLASH_ATTN_BLOCK_CUBE_MXFP4_H_

#include <type_traits>

#include "../../../common/op_kernel/buffers_policy.h"
#include "../../../common/op_kernel/arch35/flash_attention_score_common_regbase_arch35.h"
#include "../../../common/op_kernel/arch35/util_regbase.h"
#include "kernel_operator_list_tensor_intf.h"
#include "memory_copy_arch35_quant_flash_attn.h"
#include "quant_flash_attn_mxfp4_cross_buffer.h"
#include "c_api/cube_datamove/cube_datamove.h"
using namespace AscendC;
using namespace AscendC::Impl::Detail;
using namespace regbaseutil;
using namespace fa_base_matmul;
using namespace AttentionCommon;

namespace BaseApi {

template <typename INPUT_T, typename T, LayOutTypeEnum layout = LayOutTypeEnum::None,
          S1TemplateType s1TemplateType = S1TemplateType::Aligned128,
          S2TemplateType s2TemplateType = S2TemplateType::Aligned128,
          DTemplateType dTemplateType = DTemplateType::Aligned128,
          DTemplateType dVTemplateType = DTemplateType::Aligned128, uint8_t KvLayoutType = 0, bool useDn = false,
          bool isDAligned = true, bool enableQf322F32Pre = false, bool vDescaleMode = false>
class QuantFlashAttnBlockCubeMxfp4 {
public:
    // 基本参数
    static constexpr uint32_t mBaseSize = (uint32_t)s1TemplateType;
    static constexpr uint32_t s2BaseSize = (uint32_t)s2TemplateType;
    static constexpr uint32_t dBaseSize = (uint32_t)dTemplateType;
    static constexpr uint32_t dVBaseSize = (uint32_t)dVTemplateType;
    static_assert(dBaseSize == dVBaseSize, "MXFP4 requires Dv == D");
    static_assert(mBaseSize == 128 && (dBaseSize == 128 || dBaseSize == 256), "MXFP4 supports M128 and D128/D256 only");
    static_assert(s2BaseSize == (dBaseSize == 128 ? 256 : 128), "Unsupported MXFP4 task size");
    // CheckBlockSizeMxFp4 accepts power-of-two pages starting at 64 tokens.
    // Each task starts at a multiple of s2BaseSize.
    static constexpr uint32_t MIN_KV_PAGE_TOKENS = 64U;
    static_assert(s2BaseSize <= Mxfp4CubeTask::KV_PAGE_CAPACITY * MIN_KV_PAGE_TOKENS,
                  "MXFP4 S2 tile exceeds the KV page cache capacity");
    static_assert(KvLayoutType <= 3 && (layout == LayOutTypeEnum::LAYOUT_TND || layout == LayOutTypeEnum::LAYOUT_BSH ||
                                        layout == LayOutTypeEnum::LAYOUT_BNSD),
                  "MXFP4 requires Q in TND/BSND/BNSD and KV in non-PA or PA_BBND/PA_BNBD/PA_NZ");
    static_assert(layout != LayOutTypeEnum::LAYOUT_BNSD || useDn, "MXFP4 BNSD layout uses Prefill DN path only");
    static_assert(isDAligned, "MXFP4 unaligned D is not implemented");
    static_assert(std::is_same<T, float>::value && std::is_same<INPUT_T, fp4x2_e2m1_t>::value,
                  "MXFP4 requires FP4 E2M1 input and FP32 accumulation");
    static constexpr uint32_t s2SplitSize = 128U;
    static constexpr uint32_t MXFP_GROUP_SIZE = 32U;
    static constexpr uint32_t MXFP_DIVISOR_SIZE = 64U;
    // Cube L0C 使用 16x16 分形；FP4 L1 NZ 每行步进一个 32 字节块。
    static constexpr uint32_t FRACTAL_SIZE = 16U;
    static constexpr uint32_t FP4_L1_NZ_ROW_BYTES = 32U;
    static constexpr uint32_t MX_SCALE_ADDRESS_DIVISOR = 16U;  // L0 payload 与 scale 字节地址的比例因子。
    static constexpr uint32_t BYTES_PER_KIB = 1024U;
    static constexpr uint32_t L0_OPERAND_BUFFER_BYTES = 64U * BYTES_PER_KIB;  // L0A 或 L0B 容量。
    static constexpr uint32_t L0_RESULT_BUFFER_BYTES = 256U * BYTES_PER_KIB;  // L0C 容量。
    // V 槽 D 之后补的常数 1 通道数;紧凑补列模板与 L0 目的分形都按这个宽度组织
    static constexpr uint32_t PADDING_CHANNEL_COUNT = 16U;
    // 一个 64 token 块的补列分形:64 token x 16 通道 FP4 = 512B
    static constexpr uint32_t PAD_FRACTAL_BYTES = MXFP_DIVISOR_SIZE * PADDING_CHANNEL_COUNT / 2;
    static constexpr uint32_t PAD_SCALE_BYTES = MXFP_DIVISOR_SIZE * PADDING_CHANNEL_COUNT / MXFP_GROUP_SIZE;
    static constexpr LayOutTypeEnum LAYOUT = layout;
    static constexpr bool PAGE_ATTENTION = (KvLayoutType > 0);
    static constexpr bool USE_DN = useDn;
    static constexpr bool ENABLE_QF322F32_PRE = enableQf322F32Pre;
    // KV lookahead 预取：覆盖全部 paged KV 布局（PA_BBND/PA_BNBD/PA_NZ）、DN/ND、D128/D256。
    // K/V 分别使用奇数槽和偶数槽，每个槽容纳一份 payload 和 scale。
    static constexpr uint32_t KV_SLOT_COUNT = 4U;
    static constexpr FixpipeConfig FIXPIPE_CONFIG = {CO2Layout::ROW_MAJOR, true};

    using Q_T = INPUT_T;
    using KV_T = INPUT_T;
    using SCALE_T = fp8_e8m0_t;
    using MM_T = T;

    using CrossBufferType = CVCrossBuffer<20, s1TemplateType, s2TemplateType, dTemplateType, dVTemplateType>;
    static constexpr uint32_t QK_L0_SLOT_COUNT = dBaseSize == 256 ? 1U : 2U;
    static constexpr uint32_t QK_LEFT_L0_SLOT_COUNT = USE_DN ? 2U : QK_L0_SLOT_COUNT;

    static constexpr bool IS_TND_LAYOUT =
        (LAYOUT == LayOutTypeEnum::LAYOUT_TND || LAYOUT == LayOutTypeEnum::LAYOUT_NTD);

    static constexpr ActualSeqLensMode Q_PARSER_MODE = GetQActSeqMode<LAYOUT>();
    static constexpr ActualSeqLensMode KV_PARSER_MODE = GetKvActSeqMode<LAYOUT, PAGE_ATTENTION>();

    using QSeqParserType = typename std::conditional<IS_TND_LAYOUT, ActualSeqLensParser<Q_PARSER_MODE, int32_t, true>,
                                                     ActualSeqLensParser<Q_PARSER_MODE, int32_t>>::type;

    using KvSeqParserType = typename std::conditional<(!PAGE_ATTENTION && IS_TND_LAYOUT),
                                                      ActualSeqLensParser<KV_PARSER_MODE, int32_t, true>,
                                                      ActualSeqLensParser<KV_PARSER_MODE, int32_t>>::type;
    TPipe* tPipe_ = nullptr;

    /* =====================GM变量==================== */
    // 按搬运单位绑定：payload 为 packed FP4 字节，scale 为一对 E8M0；不做数值转换。
    GlobalTensor<uint8_t> queryGm_;
    GlobalTensor<uint8_t> keyGm_;
    GlobalTensor<uint8_t> valueGm_;
    GlobalTensor<uint16_t> queryScaleGm_;
    GlobalTensor<uint16_t> keyScaleGm_;
    GlobalTensor<uint16_t> valueScaleGm_;
    GlobalTensor<int32_t> blockTableGm_;
    GlobalTensor<uint16_t> wsQScaleGm_;

    QSeqParserType* qSeqParserPtr_ = nullptr;
    KvSeqParserType* kvSeqParserPtr_ = nullptr;

    /* =====================LocalBuffer变量====================*/
    BufferManager<BufferType::UB> ubBufferManager_;
    BufferManager<BufferType::L1> l1BufferManager_;
    BufferManager<BufferType::L0A> l0aBufferManager_;
    BufferManager<BufferType::L0B> l0bBufferManager_;
    BufferManager<BufferType::L0C> l0cBufferManager_;

    // L1 buffers
    CrossBufferType crossBuffers_;
    BuffersPolicySingleBuffer<BufferType::L1> l1QBuffers_;
    BuffersPolicy4buff<BufferType::L1> l1KVBuffers_;               // FP4 K/V payload + E8M0 scale（槽 0-3）
    BuffersPolicySingleBuffer<BufferType::L1> l1VPaddingBuffers_;  // rowsum需要的常数1

    // L0 buffers
    std::conditional_t<QK_LEFT_L0_SLOT_COUNT == 1, BuffersPolicySingleBuffer<BufferType::L0A>,
                       BuffersPolicyDB<BufferType::L0A>>
        mm1LeftBuffers_;                               // 在DN下，装K；在ND下，装Q
    BuffersPolicyDB<BufferType::L0A> mm2LeftBuffers_;  // P
    // 左槽的 MTE1<->M 事件保护两侧操作数。D256 DN 的两个 K 槽共用一个 Q 槽。
    // TPipe 在 C310 已保留 M_MTE1 的 0..2；四个左槽最多再申请 4 个事件。
    std::conditional_t<QK_L0_SLOT_COUNT == 1, BuffersPolicySingleBuffer<BufferType::L0B, SyncType::NO_SYNC>,
                       BuffersPolicyDB<BufferType::L0B, SyncType::NO_SYNC>>
        mm1RightBuffers_;                                                  // DN:Q，ND:K
    BuffersPolicyDB<BufferType::L0B, SyncType::NO_SYNC> mm2RightBuffers_;  // V
    std::conditional_t<QK_L0_SLOT_COUNT == 1, BuffersPolicySingleBuffer<BufferType::L0C>,
                       BuffersPolicyDB<BufferType::L0C>>
        mm1ResBuffers_;  // 两槽分别用 FIX_M/M_FIX 保护，允许 M 与 FIX 重叠。
    BuffersPolicySingleBuffer<BufferType::L0C> mm2ResBuffers_;  // pv的结果使用单槽累积

    static constexpr uint32_t P_SLOT_COUNT = 20;
    // 排空阶段中，连续的 PV Mmad 可能累加到同一个 L0C tile。
    // DN 使用完整 M tile；ND 最小非空 tile 按 32 行对齐。
    static constexpr uint32_t ND_MIN_ALIGNED_M_ROWS = 32U;
    static constexpr uint32_t MIN_CONSECUTIVE_PV_FRACTALS = 10U;  // C310 上无 barrier 连续累加所需的最小 L0C 分形数。
    static constexpr uint32_t MIN_PV_M_ROWS = USE_DN ? mBaseSize : ND_MIN_ALIGNED_M_ROWS;
    static_assert((MIN_PV_M_ROWS / FRACTAL_SIZE) * ((dVBaseSize + PADDING_CHANNEL_COUNT) / FRACTAL_SIZE) >=
                      MIN_CONSECUTIVE_PV_FRACTALS,
                  "Consecutive PV Mmad without PIPE_M requires at least 10 L0C fractals");
    static constexpr bool STREAM_QK_SCORE = USE_DN && dBaseSize == 256 && !ENABLE_QF322F32_PRE;
    static constexpr uint32_t QK_WINDOW_BYTES = 64U * BYTES_PER_KIB;
    static constexpr uint32_t QK_WINDOW_OVERLAP_BYTES = 8U * BYTES_PER_KIB;
    // 56 KiB 偏移在 L0C 中为 PV 留出 136 KiB 空间；部分 tile 共用一个 FIX_M 事件。
    static constexpr uint32_t QK_WINDOW_OFFSET = STREAM_QK_SCORE ? QK_WINDOW_BYTES - QK_WINDOW_OVERLAP_BYTES : 0U;
    static constexpr uint8_t QK_STREAM_UNIT_FLAG = 3U;  // 完成并释放当前流式 QK 块。
    // C310 Fixpipe 单/双 UB 目标控制硬件编码。
    static constexpr uint8_t FIXPIPE_SINGLE_DST = 0U;
    static constexpr uint8_t FIXPIPE_SPLIT_M = 1U;
    static constexpr uint8_t FIXPIPE_SPLIT_N = 2U;
    bool scoreStreaming_ = false;
    uint64_t scoreSequence_ = 0;
    uint32_t pvGroupTasks_ = 0;
    uint64_t pvGroupSequence_ = 0;  // Matches Vector nextGroupId_ across sections.
    bool qCached_ = false;
    uint32_t queryL0ReadyCount_ = 0;  // Initial QK issues populate the dimension-specific dedicated L0 slots.
    uint32_t pageShift_ = 0;
    // PV alternates two dedicated V slots. MX padding depends on the aligned K length in each slot.
    uint32_t previousPvLength_ = 0;
    uint32_t olderPvLength_ = 0;
    // V payload alternates every tile. Its two scale areas alternate only on KV head changes.
    static constexpr uint32_t INVALID_KV_HEAD = 0xffffffffU;
    uint32_t staticVScaleHead_ = INVALID_KV_HEAD;
    uint32_t staticVScaleSlot_ = 0;
    const ConstInfo_t& constInfo_;

    /*=================================function============================================= */
    __aicore__ inline QuantFlashAttnBlockCubeMxfp4(ConstInfo_t& constInfo) : constInfo_(constInfo){};

    __aicore__ inline void InitCubeBlock(TPipe* pipe, __gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                         __gm__ uint8_t* blockTable, __gm__ uint8_t* dequantScaleQuery,
                                         __gm__ uint8_t* dequantScaleKey, __gm__ uint8_t* dequantScaleValue,
                                         __gm__ uint8_t* workspace, QSeqParserType& qParser, KvSeqParserType& kvParser)
    {
        tPipe_ = pipe;
        this->qSeqParserPtr_ = &qParser;
        this->kvSeqParserPtr_ = &kvParser;
        if constexpr (PAGE_ATTENTION) {
            blockTableGm_.SetGlobalBuffer((__gm__ int32_t*)blockTable);
            // The MXFP4 host checker accepts only powers of two from 64 through 1024.
            pageShift_ = __builtin_ctz(static_cast<uint32_t>(constInfo_.blockSize));
        }

        queryGm_.SetGlobalBuffer((__gm__ uint8_t*)query);
        keyGm_.SetGlobalBuffer((__gm__ uint8_t*)key);
        valueGm_.SetGlobalBuffer((__gm__ uint8_t*)value);
        queryScaleGm_.SetGlobalBuffer((__gm__ uint16_t*)dequantScaleQuery);
        keyScaleGm_.SetGlobalBuffer((__gm__ uint16_t*)dequantScaleKey);
        valueScaleGm_.SetGlobalBuffer((__gm__ uint16_t*)dequantScaleValue);
        const uint64_t wsQScaleByteOffset =
            (static_cast<uint64_t>(constInfo_.accumOutSize) + 2ULL * constInfo_.logSumExpSize) * sizeof(float) +
            static_cast<uint64_t>(constInfo_.aicIdx) * 2048ULL;
        wsQScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(workspace + wsQScaleByteOffset));
    }

    // process循环之前，进行buffer初始化
    __aicore__ inline void InitBuffers()
    {
        if constexpr (STREAM_QK_SCORE) {
            // UnitFlag 配合 NZ2ND 要求 Mmad 按 N 方向优先遍历；在该特化分支发起任意 Mmad 前设置一次 Cube 方向。
            SetMMRowMajor();
        }
        // L1 上和 UB 上跨核同步的buffer
        l1BufferManager_.Init(tPipe_, 512 * 1024);  // L1 大小为 512KB;
        ubBufferManager_.Init(tPipe_, CrossBufferType::ubBmm1BufferBytes_ * CrossBufferType::SCORE_SLOT_COUNT +
                                          CrossBufferType::ubBmm2BufferBytes_);
        crossBuffers_.InitBuffers(l1BufferManager_, ubBufferManager_);

        // L1 上的其他buffer
        constexpr uint32_t mm1QSize = mBaseSize * dBaseSize / MXFP4_VALUES_PER_BYTE;
        constexpr uint32_t mm1QScaleSize = mBaseSize * dBaseSize / MXFP_GROUP_SIZE;
        constexpr uint32_t mmKVSize = dBaseSize * s2BaseSize / 2;
        constexpr uint32_t mmKVScaleSize = s2BaseSize * dBaseSize / MXFP_GROUP_SIZE;
        // 紧凑补列模板:仅保留 16 个补列通道,按 64 token 一块连续组织
        constexpr uint32_t mmVPaddngSize = s2BaseSize * PADDING_CHANNEL_COUNT / 2;
        constexpr uint32_t mmVPaddngScaleSize = s2BaseSize * PADDING_CHANNEL_COUNT / MXFP_GROUP_SIZE;
        static_assert(P_SLOT_COUNT * (CrossBufferType::l1PBufferBytes_ + CrossBufferType::l1PScaleBufferBytes_) +
                              mm1QSize + mm1QScaleSize + KV_SLOT_COUNT * (mmKVSize + mmKVScaleSize) + mmVPaddngSize +
                              mmVPaddngScaleSize <=
                          512 * 1024,
                      "MXFP4 L1 capacity exceeded");
        l1QBuffers_.Init(l1BufferManager_, mm1QSize + mm1QScaleSize);
        l1KVBuffers_.Init(l1BufferManager_, mmKVSize + mmKVScaleSize);
        l1VPaddingBuffers_.Init(l1BufferManager_, mmVPaddngSize + mmVPaddngScaleSize);

        // L0A B C 当前写死
        l0aBufferManager_.Init(tPipe_, L0_OPERAND_BUFFER_BYTES);
        l0bBufferManager_.Init(tPipe_, L0_OPERAND_BUFFER_BYTES);
        l0cBufferManager_.Init(tPipe_, L0_RESULT_BUFFER_BYTES);

        // L0上的buffer
        constexpr uint32_t mm1LeftSize =
            USE_DN ? s2SplitSize * dBaseSize / MXFP4_VALUES_PER_BYTE : mBaseSize * dBaseSize / MXFP4_VALUES_PER_BYTE;
        constexpr uint32_t mm1RightSize =
            USE_DN ? mBaseSize * dBaseSize / MXFP4_VALUES_PER_BYTE : s2SplitSize * dBaseSize / MXFP4_VALUES_PER_BYTE;
        constexpr uint32_t mm2LeftSize = mBaseSize * s2BaseSize / MXFP4_VALUES_PER_BYTE;
        constexpr uint32_t mm2RightSize = s2BaseSize * (dBaseSize + PADDING_CHANNEL_COUNT) / MXFP4_VALUES_PER_BYTE;
        constexpr uint32_t mm1ResSize = mBaseSize * s2SplitSize * sizeof(float);
        constexpr uint32_t mm2ResSize = mBaseSize * (dBaseSize + PADDING_CHANNEL_COUNT) * sizeof(float);
        static_assert(QK_LEFT_L0_SLOT_COUNT * mm1LeftSize + 2 * mm2LeftSize <= L0_OPERAND_BUFFER_BYTES,
                      "MXFP4 L0A capacity exceeded");
        static_assert(QK_L0_SLOT_COUNT * mm1RightSize + 2 * mm2RightSize <= L0_OPERAND_BUFFER_BYTES,
                      "MXFP4 L0B capacity exceeded");
        static_assert(QK_L0_SLOT_COUNT * (mm1ResSize + QK_WINDOW_OFFSET) + mm2ResSize <= L0_RESULT_BUFFER_BYTES,
                      "MXFP4 L0C capacity exceeded");
        mm1LeftBuffers_.Init(l0aBufferManager_, mm1LeftSize);
        mm1RightBuffers_.Init(l0bBufferManager_, mm1RightSize);
        mm2LeftBuffers_.Init(l0aBufferManager_, mm2LeftSize);
        mm2RightBuffers_.Init(l0bBufferManager_, mm2RightSize);
        mm1ResBuffers_.Init(l0cBufferManager_, mm1ResSize + QK_WINDOW_OFFSET);
        mm2ResBuffers_.Init(l0cBufferManager_, mm2ResSize);

        InitPaddingL1();
        l1VPaddingBuffers_.Get().template Wait<HardEvent::MTE2_MTE1>();
    }

    __aicore__ inline void InitPaddingL1()
    {
        constexpr uint32_t payloadBytes = s2BaseSize * PADDING_CHANNEL_COUNT / 2;
        constexpr uint32_t scaleBytes = s2BaseSize * PADDING_CHANNEL_COUNT / MXFP_GROUP_SIZE;

        Buffer<BufferType::L1>& valuePaddingL1Buffer = l1VPaddingBuffers_.Get();
        LocalTensor<uint8_t> valuePaddingL1Bytes = valuePaddingL1Buffer.GetTensor<uint8_t>();
        LocalTensor<uint16_t> valuePaddingPayload = valuePaddingL1Bytes.ReinterpretCast<uint16_t>();
        LocalTensor<uint16_t> valuePaddingScales = valuePaddingL1Bytes[payloadBytes].ReinterpretCast<uint16_t>();
        // HardEvent::A_B 表示A流水通知B流水
        // 这里是等待MTE1消费完，MET2进行填入
        valuePaddingL1Buffer.Wait<HardEvent::MTE1_MTE2>();
        // 0x6 的二进制编码在fp4下表示4，0x7D 在E8M0下表示 1/4 = 2^(125 - 127)
        InitConstValueParams<uint16_t> payloadFillParams(1, static_cast<uint16_t>(payloadBytes / 32), 0, 0x6666);
        Fill(valuePaddingPayload,
             payloadFillParams);  // 填充的api接口， payloadBytes / 32 表示datablock的数量，一个datablock是32B
        InitConstValueParams<uint16_t> scaleFillParams(1, static_cast<uint16_t>(scaleBytes / 32), 0, 0x7D7D);
        Fill(valuePaddingScales, scaleFillParams);
        // 表示 MTE2 生产完，等待 MTE1 消费
        valuePaddingL1Buffer.Set<HardEvent::MTE2_MTE1>();
    }

    // 只搬 D 之后的 16 个补列通道。V 的 FP4 payload 和 MX scale 分别写入 L0B
    // 中对应的补列分形，scale 地址按 FP4 payload 地址 / 16 映射。
    __aicore__ inline void InitPaddingL0(const LocalTensor<KV_T>& valueL0Tensor, uint32_t alignedKvTokenCount)
    {
        const uint32_t slotLength = olderPvLength_;
        olderPvLength_ = previousPvLength_;
        previousPvLength_ = alignedKvTokenCount;
        if (slotLength == alignedKvTokenCount) {
            return;  // LoadV2L0 only overwrites the data channels for this length.
        }
        constexpr uint32_t padFractalIndex = dVBaseSize / FRACTAL_SIZE;  // L0B 的 N 方向补列分形序号
        constexpr uint32_t l0RowFractals = (dVBaseSize + PADDING_CHANNEL_COUNT) / FRACTAL_SIZE;  // L0B 的 N 方向分形数
        constexpr uint32_t payloadBytes = s2BaseSize * PADDING_CHANNEL_COUNT / 2;
        const uint32_t kvBlocks = alignedKvTokenCount / 64;
        LocalTensor<uint8_t> valuePaddingL1Bytes = l1VPaddingBuffers_.Get().template GetTensor<uint8_t>();
        asc_copy_l12l0b((__cb__ KV_T*)(valueL0Tensor.GetPhyAddr() + padFractalIndex * PAD_FRACTAL_BYTES),
                        (__cbuf__ KV_T*)valuePaddingL1Bytes.GetPhyAddr(), 0, 0, 1, kvBlocks, 1, l0RowFractals);
        asc_copy_l12l0b_mx(
            valueL0Tensor.GetPhyAddr() / MX_SCALE_ADDRESS_DIVISOR + padFractalIndex * kvBlocks * PAD_SCALE_BYTES,
            (__cbuf__ fp8_e8m0_t*)valuePaddingL1Bytes[payloadBytes].GetPhyAddr(), 0, 0, 1, kvBlocks, 1, 1);
        PipeBarrier<PIPE_MTE1>();
    }

    __aicore__ inline void ComputeBmm1(Mxfp4CubeTask& runInfo, uint32_t slot)
    {
        if (runInfo.actMSize == mBaseSize && runInfo.actSingleLoopS2Size == s2BaseSize) {
            if (qCached_ && queryL0ReadyCount_ == QK_L0_SLOT_COUNT) {
                ComputeBmm1Tile<true, true>(runInfo, slot);
                return;
            }
            if constexpr (STREAM_QK_SCORE) {
                ComputeBmm1Tile<true, false>(runInfo, slot);
                return;
            }
        }
        ComputeBmm1Tile<false, false>(runInfo, slot);
    }

    template <bool ReuseQuery>
    __aicore__ inline Buffer<BufferType::L0A>& AcquireQkLeftSlot()
    {
        if constexpr (USE_DN && QK_L0_SLOT_COUNT == 1 && !ReuseQuery) {
            // 单 Q 槽模式下，最后一个 K 槽的 M_MTE1 事件会在 MTE1 覆写前护住旧 Q；双 Q 槽保持常规配对轮转。
            if (queryL0ReadyCount_ == 0 && scoreSequence_ != 0) {
                return mm1LeftBuffers_.GetPre();
            }
        }
        return mm1LeftBuffers_.Get();
    }

    template <bool FullTile, bool ReuseQuery>
    __aicore__ inline void ComputeBmm1Tile(Mxfp4CubeTask& runInfo, uint32_t slot)
    {
        if (!FullTile && (runInfo.actMSize == 0 || runInfo.actSingleLoopS2Size == 0)) {
            return;
        }
        Buffer<BufferType::L1>& queryL1Buffer = l1QBuffers_.Get();
        if (!ReuseQuery && !qCached_) {
            queryL0ReadyCount_ = 0;
            queryL1Buffer.template Wait<HardEvent::MTE1_MTE2>();
            if constexpr (USE_DN) {
                CopyQGm2L1Dn(queryL1Buffer.template GetTensor<Q_T>(), runInfo);
            } else {
                CopyQGm2L1Nd(queryL1Buffer.template GetTensor<Q_T>(), runInfo);
            }
            CopyQScaleGm2L1(queryL1Buffer.template GetTensor<uint8_t>(mBaseSize * dBaseSize / MXFP4_VALUES_PER_BYTE)
                                .template ReinterpretCast<SCALE_T>(),
                            runInfo);
            queryL1Buffer.template Set<HardEvent::MTE2_MTE1>();
            queryL1Buffer.template Wait<HardEvent::MTE2_MTE1>();
            qCached_ = true;
        }
        Buffer<BufferType::L1>& keyL1Buffer = l1KVBuffers_.Get(slot);
        LocalTensor<KV_T> keyL1Tensor = keyL1Buffer.template GetTensor<KV_T>();
        LocalTensor<SCALE_T> keyScaleL1Tensor =
            keyL1Buffer.template GetTensor<uint8_t>(s2BaseSize * dBaseSize / 2).template ReinterpretCast<SCALE_T>();
        keyL1Buffer.template Wait<HardEvent::MTE2_MTE1>();
        const uint32_t alignedRows = FullTile ? mBaseSize : runInfo.actMSizeAlign32;
        const uint32_t rows = (FullTile || !USE_DN) ? alignedRows : runInfo.actMSize;
        const uint32_t tokens = FullTile ? s2BaseSize : runInfo.actSingleLoopS2Size;
        for (uint32_t subBlockS2Offset = 0; subBlockS2Offset < tokens; subBlockS2Offset += s2SplitSize) {
            const uint32_t validKvTokenCount = AttentionCommon::Min(s2SplitSize, tokens - subBlockS2Offset);
            // D256 DN 围绕单个常驻 Q 槽轮转两个 K 槽；D128 成对轮转两侧操作数。
            Buffer<BufferType::L0A>& qkLeftL0ABuffer = AcquireQkLeftSlot<ReuseQuery>();
            Buffer<BufferType::L0B, SyncType::NO_SYNC>& qkRightL0BBuffer = mm1RightBuffers_.Get();
            Buffer<BufferType::L0C>& qkResultL0CBuffer = mm1ResBuffers_.Get();
            qkLeftL0ABuffer.template Wait<HardEvent::M_MTE1>();
            LocalTensor<Q_T> queryL1Tensor = queryL1Buffer.template GetTensor<Q_T>();
            LocalTensor<SCALE_T> queryScaleL1Tensor =
                queryL1Buffer.template GetTensor<uint8_t>(mBaseSize * dBaseSize / MXFP4_VALUES_PER_BYTE)
                    .template ReinterpretCast<SCALE_T>();
            if constexpr (USE_DN) {
                LoadK2L0(qkLeftL0ABuffer.template GetTensor<KV_T>(), keyL1Tensor, keyScaleL1Tensor, subBlockS2Offset,
                         validKvTokenCount);
                if (!ReuseQuery && queryL0ReadyCount_ < QK_L0_SLOT_COUNT) {
                    LoadQ2L0(qkRightL0BBuffer.template GetTensor<Q_T>(), queryL1Tensor, queryScaleL1Tensor, runInfo);
                }
            } else {
                if (!ReuseQuery && queryL0ReadyCount_ < QK_L0_SLOT_COUNT) {
                    LoadQ2L0(qkLeftL0ABuffer.template GetTensor<Q_T>(), queryL1Tensor, queryScaleL1Tensor, runInfo);
                }
                LoadK2L0(qkRightL0BBuffer.template GetTensor<KV_T>(), keyL1Tensor, keyScaleL1Tensor, subBlockS2Offset,
                         validKvTokenCount);
            }
            if (!ReuseQuery && queryL0ReadyCount_ < QK_L0_SLOT_COUNT) {
                ++queryL0ReadyCount_;
            }
            qkLeftL0ABuffer.template Set<HardEvent::MTE1_M>();
            qkLeftL0ABuffer.template Wait<HardEvent::MTE1_M>();
            constexpr bool streamScore = FullTile && STREAM_QK_SCORE;
            auto scoreL0 = qkResultL0CBuffer.template GetTensor<T>();
            uint32_t scoreSlot;
            if constexpr (STREAM_QK_SCORE) {
                scoreSlot = scoreSequence_++ % CrossBufferType::SCORE_SLOT_COUNT;
                if (scoreStreaming_ && !streamScore) {
                    // 部分 tile 写入前必须等待 Fixpipe 读取完成。
                    qkResultL0CBuffer.template Set<HardEvent::FIX_M>();
                }
                if (!streamScore || !scoreStreaming_) {
                    qkResultL0CBuffer.template Wait<HardEvent::FIX_M>();
                }
                scoreStreaming_ = streamScore;
                scoreL0 = scoreL0[scoreSlot * (QK_WINDOW_OFFSET / sizeof(T))];
            } else {
                qkResultL0CBuffer.template Wait<HardEvent::FIX_M>();
            }
            MatmulQK<streamScore>(scoreL0, qkLeftL0ABuffer.template GetTensor<INPUT_T>(),
                                  qkRightL0BBuffer.template GetTensor<INPUT_T>(), validKvTokenCount,
                                  USE_DN ? alignedRows : rows);
            qkLeftL0ABuffer.template Set<HardEvent::M_MTE1>();
            if constexpr (!streamScore) {
                qkResultL0CBuffer.template Set<HardEvent::M_FIX>();
                qkResultL0CBuffer.template Wait<HardEvent::M_FIX>();
            }
            if constexpr (!STREAM_QK_SCORE) {
                scoreSlot = scoreSequence_++ % CrossBufferType::SCORE_SLOT_COUNT;
            }
            crossBuffers_.waitBmm1Buffer(scoreSlot);
            const uint32_t scoreStride = USE_DN && CrossBufferType::UsesCompactDnScore(runInfo, subBlockS2Offset)
                                             ? DN_COMPACT_SCORE_STRIDE
                                             : (USE_DN ? mBaseSize / CV_RATIO : s2SplitSize);
            FixpipeMm1<streamScore>(crossBuffers_.GetBmm1Slot(scoreSlot), scoreL0, rows, alignedRows, validKvTokenCount,
                                    scoreStride);
            // Even an AIV with no valid query rows receives and acknowledges this event.
            crossBuffers_.setBmm1Buffer(scoreSlot);
            if constexpr (!streamScore) {
                qkResultL0CBuffer.template Set<HardEvent::FIX_M>();
            }
        }
        keyL1Buffer.template Set<HardEvent::MTE1_MTE2>();
        if (runInfo.isLastS2Loop) {
            queryL1Buffer.template Set<HardEvent::MTE1_MTE2>();
            qCached_ = false;
        }
    }

    __aicore__ inline void ComputeBmm2(Mxfp4CubeTask& runInfo, uint32_t slot)
    {
        if (runInfo.actMSize == mBaseSize && runInfo.actSingleLoopS2Size == s2BaseSize) {
            ComputeBmm2Tile<true>(runInfo, slot);
        } else {
            ComputeBmm2Tile<false>(runInfo, slot);
        }
    }

    template <bool FullTile>
    __aicore__ inline void ComputeBmm2Tile(Mxfp4CubeTask& runInfo, uint32_t slot)
    {
        if (!FullTile && (runInfo.actMSize == 0 || runInfo.actSingleLoopS2Size == 0)) {
            return;
        }
        ASSERT(pvGroupTasks_ < 16);
        const bool isGroupFirst = pvGroupTasks_ == 0;
        const bool isGroupLast = runInfo.isGroupLast || runInfo.isLastS2Loop;
        Buffer<BufferType::L0C>& pvResultL0CBuffer = mm2ResBuffers_.Get();
        if (isGroupFirst) {
            crossBuffers_.waitPscaleUpdate(pvGroupSequence_);
            pvResultL0CBuffer.template Wait<HardEvent::FIX_M>();
        }
        Buffer<BufferType::L1>& valueL1Buffer = l1KVBuffers_.Get(slot);
        LocalTensor<KV_T> valueL1Tensor = valueL1Buffer.template GetTensor<KV_T>();
        uint32_t scaleSlot = slot;
        if constexpr (vDescaleMode) {
            // V prefetch leads PV by one task. A different prefetched head leaves this PV in the other slot.
            scaleSlot = staticVScaleHead_ == runInfo.n2Idx ? staticVScaleSlot_ : (staticVScaleSlot_ ^ 2U);
        }
        LocalTensor<SCALE_T> valueScaleL1Tensor = GetKvScaleL1(scaleSlot);
        valueL1Buffer.template Wait<HardEvent::MTE2_MTE1>();
        const uint32_t alignedRows = FullTile ? mBaseSize : runInfo.actMSizeAlign32;
        const uint32_t alignedKvTokenCount = FullTile ? s2BaseSize : (runInfo.actSingleLoopS2Size + 63U) / 64U * 64U;
        Buffer<BufferType::L0A>& pvLeftL0ABuffer = mm2LeftBuffers_.Get();
        Buffer<BufferType::L0B, SyncType::NO_SYNC>& pvRightL0BBuffer = mm2RightBuffers_.Get();
        pvLeftL0ABuffer.template Wait<HardEvent::M_MTE1>();
        LoadP2L0(pvLeftL0ABuffer.template GetTensor<INPUT_T>(), runInfo.loop % P_SLOT_COUNT, alignedKvTokenCount,
                 alignedRows);
        InitPaddingL0(pvRightL0BBuffer.template GetTensor<KV_T>(), alignedKvTokenCount);
        LoadV2L0(pvRightL0BBuffer.template GetTensor<KV_T>(), valueL1Tensor, valueScaleL1Tensor, alignedKvTokenCount);
        valueL1Buffer.template Set<HardEvent::MTE1_MTE2>();
        pvLeftL0ABuffer.template Set<HardEvent::MTE1_M>();
        pvLeftL0ABuffer.template Wait<HardEvent::MTE1_M>();
        ASSERT(alignedRows >= ND_MIN_ALIGNED_M_ROWS);
        MatmulPV(pvResultL0CBuffer.template GetTensor<T>(), pvLeftL0ABuffer.template GetTensor<INPUT_T>(),
                 pvRightL0BBuffer.template GetTensor<INPUT_T>(), alignedKvTokenCount, isGroupFirst, alignedRows);
        pvLeftL0ABuffer.template Set<HardEvent::M_MTE1>();
        ++pvGroupTasks_;
        if (isGroupLast) {
            pvResultL0CBuffer.template Set<HardEvent::M_FIX>();
            pvResultL0CBuffer.template Wait<HardEvent::M_FIX>();
            crossBuffers_.watBmm2Buffer();
            FixpipeMm2(crossBuffers_.GetBmm2Slot(0), pvResultL0CBuffer.template GetTensor<T>(), alignedRows);
            crossBuffers_.setBmm2Buffer();
            pvResultL0CBuffer.template Set<HardEvent::FIX_M>();
            pvGroupTasks_ = 0;
            ++pvGroupSequence_;
        }
    }

    // 仅缓存本任务有效 token 覆盖的页号，供 K/V payload 与 scale 搬运按页序复用。
    __aicore__ inline void CacheKvPageIndices(Mxfp4CubeTask& runInfo)
    {
        if constexpr (PAGE_ATTENTION) {
            const uint64_t firstPage = static_cast<uint64_t>(runInfo.s2Idx) >> pageShift_;
            const uint64_t lastPage =
                (static_cast<uint64_t>(runInfo.s2Idx) + runInfo.actSingleLoopS2Size - 1U) >> pageShift_;
            uint32_t cached = 0;
            for (uint64_t page = firstPage; page <= lastPage; ++page) {
                runInfo.kvPageIdx[cached++] =
                    blockTableGm_.GetValue(static_cast<uint64_t>(runInfo.bIdx) * constInfo_.maxBlockNumPerBatch + page);
            }
        }
    }

    // 派发循环提前发射的 KV GM->L1 搬运：等待该槽上一任 MTE1 消费者释放后，向指定槽
    // 发射 payload+scale 搬运；消费侧（Bmm1/Bmm2）随后只等
    // MTE2_MTE1。调用方保证 slot 与消费侧公式一致（K 奇数槽 / V 偶数槽，按任务号奇偶），
    // 且该 task 通过与消费侧相同的 actMSize/actSingleLoopS2Size 非零守卫。
    template <bool IsKey>
    __aicore__ inline void PrefetchKvL1(Mxfp4CubeTask& runInfo, uint32_t slot)
    {
        Buffer<BufferType::L1>& kvL1Buffer = l1KVBuffers_.Get(slot);
        kvL1Buffer.template Wait<HardEvent::MTE1_MTE2>();
        LocalTensor<KV_T> kvL1Tensor = kvL1Buffer.template GetTensor<KV_T>();
        LocalTensor<SCALE_T> kvScaleL1Tensor = GetKvScaleL1(slot);
        if (CanCopyFullKvPage() && runInfo.actSingleLoopS2Size == s2BaseSize) {
            CopyFullKvPage<IsKey>(kvL1Tensor, kvScaleL1Tensor, runInfo);
        } else if constexpr (IsKey) {
            CopyKGm2L1(kvL1Tensor, runInfo);
            CopyKScaleGm2L1(kvScaleL1Tensor, runInfo);
        } else {
            CopyVGm2L1(kvL1Tensor, runInfo);
            if constexpr (!vDescaleMode) {
                CopyVScaleGm2L1(kvScaleL1Tensor, runInfo);
            }
        }
        if constexpr (!IsKey && vDescaleMode) {
            if (staticVScaleHead_ != runInfo.n2Idx) {
                PrefetchStaticVScale(runInfo.n2Idx);
            }
        }
        kvL1Buffer.template Set<HardEvent::MTE2_MTE1>();
    }

    __aicore__ inline bool CanCopyFullKvPage() const
    {
        if constexpr (!PAGE_ATTENTION) {
            return false;
        }
        // BBND interleaves heads. Its scale-copy source stride is a 16-bit field.
        return constInfo_.blockSize == s2BaseSize && (KvLayoutType != 1 || constInfo_.n2Size <= 65535U / dVBaseSize);
    }

    // A full page belongs to one task when blockSize == s2BaseSize. All NZ
    // fractals of the head are contiguous in GM and in the destination slot.
    template <typename Strides>
    __aicore__ inline uint64_t FullPageHeadOffset(const Strides& strides, uint32_t unitsPerHead,
                                                  uint32_t interleavedHeadStride, const Mxfp4CubeTask& runInfo)
    {
        const uint64_t pageStride =
            strides.bnStride == 0 ? static_cast<uint64_t>(constInfo_.n2Size) * unitsPerHead : strides.bnStride / 2;
        const uint64_t headStride =
            KvLayoutType == 1 ? interleavedHeadStride : (strides.n2Stride == 0 ? unitsPerHead : strides.n2Stride / 2);
        return static_cast<uint64_t>(runInfo.kvPageIdx[0]) * pageStride + runInfo.n2Idx * headStride;
    }

    __aicore__ inline void CopyFullKvPayload(LocalTensor<KV_T> payload, const GlobalTensor<uint8_t>& src,
                                             uint32_t headCount)
    {
        constexpr uint32_t rowBytes = dBaseSize / 2;
        auto dst = payload.template ReinterpretCast<uint8_t>();
        if constexpr (KvLayoutType == 3) {
            DataCopy(dst, src, s2BaseSize * rowBytes);
        } else {
            CopyFp4RowsGm2L1<KvLayoutType == 1>(dst, src, s2BaseSize, rowBytes, rowBytes * headCount, s2BaseSize);
        }
    }

    template <bool IsKey>
    __aicore__ inline void CopyFullKvPage(LocalTensor<KV_T> payload, LocalTensor<SCALE_T> scale, Mxfp4CubeTask& runInfo)
    {
        constexpr uint32_t rowBytes = dBaseSize / 2;
        constexpr uint32_t payloadBytes = s2BaseSize * rowBytes;
        const auto& payloadStrides = IsKey ? constInfo_.keyStrides : constInfo_.valueStrides;
        auto src = (IsKey ? keyGm_ : valueGm_)[FullPageHeadOffset(payloadStrides, payloadBytes, rowBytes, runInfo)];
        const uint32_t headCount = KvLayoutType == 1 ? constInfo_.n2Size : 1U;
        if constexpr (!IsKey && vDescaleMode) {
            CopyFullKvPayload(payload, src, headCount);
        } else {
            constexpr uint32_t scalePairs = s2BaseSize * dBaseSize / 64;
            const auto& scaleStrides = IsKey ? constInfo_.kDescaleStrides : constInfo_.vDescaleStrides;
            auto scaleSrc = (IsKey ? keyScaleGm_ : valueScaleGm_)[FullPageHeadOffset(
                scaleStrides, scalePairs, IsKey ? dBaseSize / 64 : dVBaseSize, runInfo)];
            auto scaleDst = scale.template ReinterpretCast<uint16_t>();
            CopyFullKvPayload(payload, src, headCount);
            if constexpr (KvLayoutType == 3) {
                DataCopy(scaleDst, scaleSrc, scalePairs);
            } else if constexpr (IsKey) {
                Dn2NzParams params{};
                params.dnNum = 1;
                params.dValue = s2BaseSize;
                params.nValue = params.dstNzC0Stride = dBaseSize / 64;
                params.srcDValue = (dBaseSize / 64) * headCount;
                params.dstNzNStride = 1;
                DataCopy(scaleDst, scaleSrc, params);
            } else {
                Nd2NzParams params{};
                params.ndNum = 1;
                params.nValue = params.dstNzC0Stride = s2BaseSize / 64;
                params.dValue = dBaseSize;
                params.srcDValue = dBaseSize * headCount;
                params.dstNzNStride = 1;
                DataCopy(scaleDst, scaleSrc, params);
            }
        }
    }

    __aicore__ inline void AllocEventID()
    {
        crossBuffers_.InitSync();
    }

    __aicore__ inline void FreeEventID()
    {
        ASSERT(pvGroupTasks_ == 0);
        crossBuffers_.waitBmm1Buffer(0);
        if constexpr (CrossBufferType::SCORE_SLOT_COUNT == 2) {
            crossBuffers_.waitBmm1Buffer(1);
        }
        crossBuffers_.watBmm2Buffer();
        if (qCached_) {
            l1QBuffers_.Get().template Set<HardEvent::MTE1_MTE2>();
            qCached_ = false;
        }
        l1VPaddingBuffers_.Get().template Set<HardEvent::MTE1_MTE2>();
        l1QBuffers_.Uninit(l1BufferManager_);
        l1KVBuffers_.Uninit(l1BufferManager_);
        l1VPaddingBuffers_.Uninit(l1BufferManager_);
        mm1LeftBuffers_.Uninit(l0aBufferManager_);
        mm2LeftBuffers_.Uninit(l0aBufferManager_);
        mm1RightBuffers_.Uninit(l0bBufferManager_);
        mm2RightBuffers_.Uninit(l0bBufferManager_);
        if constexpr (STREAM_QK_SCORE) {
            if (scoreStreaming_) {
                // 释放前恢复两个窗口共享的 FIX_M 同步信号。
                mm1ResBuffers_.Get().template Set<HardEvent::FIX_M>();
                scoreStreaming_ = false;
            }
        }
        mm1ResBuffers_.Uninit(l0cBufferManager_);
        mm2ResBuffers_.Uninit(l0cBufferManager_);
        if constexpr (STREAM_QK_SCORE) {
            // 两份 L0C 缓冲区排空后恢复默认 Mmad 遍历方向。
            SetMMColumnMajor();
        }
    }

    template <bool StreamScore>
    __aicore__ inline void MatmulQK(const LocalTensor<T>& scoreL0CTensor, const LocalTensor<INPUT_T>& qkLeftL0ATensor,
                                    const LocalTensor<INPUT_T>& qkRightL0BTensor, uint32_t validKvTokenCount,
                                    uint32_t validQueryRowCount)
    {
        MmadParams qkMmadParams{};
        // ND dual destination splits M equally into the two Q16-aligned AIV
        // shares. Mmad and Fixpipe must agree on the padded NZ row stride.
        const uint32_t queryRows =
            (!USE_DN && !ENABLE_QF322F32_PRE)
                ? (validQueryRowCount + ND_MIN_ALIGNED_M_ROWS - 1U) / ND_MIN_ALIGNED_M_ROWS * ND_MIN_ALIGNED_M_ROWS
                : validQueryRowCount;
        qkMmadParams.m = USE_DN ? validKvTokenCount : queryRows;
        qkMmadParams.n = USE_DN ? validQueryRowCount : validKvTokenCount;
        qkMmadParams.k = dBaseSize;
        qkMmadParams.unitFlag = StreamScore ? QK_STREAM_UNIT_FLAG : 0;
        qkMmadParams.cmatrixInitVal = true;
        qkMmadParams.cmatrixSource = false;
        qkMmadParams.disableGemv = true;
        Mmad(scoreL0CTensor, qkLeftL0ATensor, qkRightL0BTensor, qkMmadParams);
    }

    __aicore__ inline void MatmulPV(const LocalTensor<T>& pvResultL0CTensor,
                                    const LocalTensor<INPUT_T>& pvLeftL0ATensor,
                                    const LocalTensor<INPUT_T>& pvRightL0BTensor, uint32_t alignedKvTokenCount,
                                    bool isGroupFirst, uint32_t alignedQueryRows)
    {
        MmadParams pvMmadParams{};
        // DN 保留完整 Q tile，以在同一 group 内维持固定的累加器布局。
        pvMmadParams.m = USE_DN ? mBaseSize : alignedQueryRows;
        pvMmadParams.n = dVBaseSize + PADDING_CHANNEL_COUNT;
        pvMmadParams.k = alignedKvTokenCount;
        pvMmadParams.cmatrixInitVal = isGroupFirst;
        pvMmadParams.cmatrixSource = false;
        pvMmadParams.disableGemv = true;
        Mmad(pvResultL0CTensor, pvLeftL0ATensor, pvRightL0BTensor, pvMmadParams);
    }

    template <bool StreamScore>
    __aicore__ inline void FixpipeMm1(const LocalTensor<float>& scoreUbTensor, const LocalTensor<T>& scoreL0CTensor,
                                      uint32_t rows, uint32_t alignedRows, uint32_t validKvTokenCount,
                                      uint32_t scoreStride)
    {
        if constexpr (!ENABLE_QF322F32_PRE) {
            // 双目标写回要求 NoQuant，V1 对 FP32 score 仅乘一次 scale；DN 在对齐后的 Q 维度中点拆分。
            FixpipeParamsC310<CO2Layout::ROW_MAJOR> scoreFixpipeParams{};
            scoreFixpipeParams.mSize = USE_DN ? validKvTokenCount : alignedRows;
            scoreFixpipeParams.nSize = USE_DN ? alignedRows
                                              : (validKvTokenCount + MXFP4_FP32_PER_UB_BLOCK - 1U) /
                                                    MXFP4_FP32_PER_UB_BLOCK * MXFP4_FP32_PER_UB_BLOCK;
            scoreFixpipeParams.srcStride =
                USE_DN ? (validKvTokenCount + FRACTAL_SIZE - 1U) / FRACTAL_SIZE * FRACTAL_SIZE : alignedRows;
            scoreFixpipeParams.dstStride = scoreStride;
            scoreFixpipeParams.unitFlag = StreamScore ? QK_STREAM_UNIT_FLAG : 0;
            scoreFixpipeParams.dualDstCtl = USE_DN ? FIXPIPE_SPLIT_N : FIXPIPE_SPLIT_M;
            scoreFixpipeParams.quantPre = QuantMode_t::NoQuant;
            scoreFixpipeParams.params.ndNum = 1;
            Fixpipe<float, T, FIXPIPE_CONFIG>(scoreUbTensor, scoreL0CTensor, scoreFixpipeParams);
        } else {
            const uint32_t l0cRowStride =
                ((USE_DN ? validKvTokenCount : rows) + FRACTAL_SIZE - 1U) / FRACTAL_SIZE * FRACTAL_SIZE;
            for (uint32_t aivIndex = 0; aivIndex < CV_RATIO; ++aivIndex) {
                const uint32_t rowsPerAiv = alignedRows / CV_RATIO;
                const uint32_t firstQueryRow = aivIndex * rowsPerAiv;
                const uint32_t logicalFirst = USE_DN ? aivIndex * ((rows + CV_RATIO - 1U) / CV_RATIO) : firstQueryRow;
                if (logicalFirst >= rows) {
                    continue;
                }
                const uint32_t validQueryRowCount =
                    AttentionCommon::Min(USE_DN ? (rows + CV_RATIO - 1U) / CV_RATIO : rowsPerAiv, rows - logicalFirst);
                FixpipeParamsC310<CO2Layout::ROW_MAJOR> scoreFixpipeParams{};
                scoreFixpipeParams.mSize = USE_DN ? validKvTokenCount : validQueryRowCount;
                scoreFixpipeParams.nSize =
                    ((USE_DN ? validQueryRowCount : validKvTokenCount) + MXFP4_FP32_PER_UB_BLOCK - 1U) /
                    MXFP4_FP32_PER_UB_BLOCK * MXFP4_FP32_PER_UB_BLOCK;
                scoreFixpipeParams.srcStride = l0cRowStride;
                scoreFixpipeParams.dstStride = scoreStride;
                scoreFixpipeParams.dualDstCtl = FIXPIPE_SINGLE_DST;
                scoreFixpipeParams.subBlockId = aivIndex;
                scoreFixpipeParams.quantPre = QuantMode_t::NoQuant;
                if (CrossBufferType::CanScaleInFixpipe(constInfo_.scaleValue)) {
                    scoreFixpipeParams.quantPre = QuantMode_t::QF322F32_PRE;
                    float scale = constInfo_.scaleValue;
                    scoreFixpipeParams.deqScalar = static_cast<uint64_t>(*reinterpret_cast<uint32_t*>(&scale));
                }

                scoreFixpipeParams.params.ndNum = 1;
                const uint32_t l0cQueryOffset = USE_DN ? firstQueryRow * l0cRowStride : firstQueryRow * FRACTAL_SIZE;
                Fixpipe<float, T, FIXPIPE_CONFIG>(scoreUbTensor, scoreL0CTensor[l0cQueryOffset], scoreFixpipeParams);
            }
        }
    }

    __aicore__ inline void FixpipeMm2(const LocalTensor<float>& pvResultUbTensor,
                                      const LocalTensor<T>& pvResultL0CTensor, uint32_t alignedRows)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> pvFixpipeParams{};
        const uint32_t pvRows = USE_DN ? mBaseSize : alignedRows;
        pvFixpipeParams.mSize = pvRows;
        pvFixpipeParams.nSize = dVBaseSize + PV_OUTPUT_PAD_FLOATS;
        pvFixpipeParams.srcStride = pvRows;
        pvFixpipeParams.dstStride = dVBaseSize + PV_OUTPUT_PAD_FLOATS;
        pvFixpipeParams.dualDstCtl = FIXPIPE_SPLIT_M;
        pvFixpipeParams.quantPre = QuantMode_t::NoQuant;
        pvFixpipeParams.params.ndNum = 1;
        Fixpipe<float, T, FIXPIPE_CONFIG>(pvResultUbTensor, pvResultL0CTensor, pvFixpipeParams);
    }

    __aicore__ inline void LoadQ2L0(const LocalTensor<Q_T>& queryL0Tensor, const LocalTensor<Q_T>& queryL1Tensor,
                                    const LocalTensor<SCALE_T>& queryScaleL1Tensor, Mxfp4CubeTask& runInfo)
    {
        LoadData2DParamsV2 queryLoadParams{};
        queryLoadParams.mStep = runInfo.actMSizeAlign32 / FRACTAL_SIZE;
        queryLoadParams.kStep = dBaseSize / 64;
        queryLoadParams.srcStride = runInfo.actMSizeAlign32 / 16;
        queryLoadParams.dstStride = queryLoadParams.mStep;
        queryLoadParams.ifTranspose = false;
        LoadData2DMxParams queryScaleLoadParams{};
        queryScaleLoadParams.xStep = queryLoadParams.mStep;
        queryScaleLoadParams.yStep = dBaseSize / 64;
        queryScaleLoadParams.srcStride = queryScaleLoadParams.yStep;
        queryScaleLoadParams.dstStride = queryScaleLoadParams.yStep;
        LoadData(queryL0Tensor, queryL1Tensor, queryScaleL1Tensor, queryLoadParams, queryScaleLoadParams);
    }

    __aicore__ inline void LoadK2L0(const LocalTensor<KV_T>& keyL0Tensor, const LocalTensor<KV_T>& keyL1Tensor,
                                    const LocalTensor<SCALE_T>& keyScaleL1Tensor, uint32_t subBlockS2Offset,
                                    uint32_t validKvTokenCount)
    {
        LoadData2DParamsV2 keyLoadParams{};
        keyLoadParams.mStartPosition = subBlockS2Offset / 16;
        keyLoadParams.mStep = (validKvTokenCount + 15U) / 16U;
        keyLoadParams.kStep = dBaseSize / 64;
        keyLoadParams.srcStride = s2BaseSize / 16;
        keyLoadParams.dstStride = keyLoadParams.mStep;
        keyLoadParams.ifTranspose = false;
        LoadData2DMxParams keyScaleLoadParams{};
        keyScaleLoadParams.xStartPosition = subBlockS2Offset / 16;
        keyScaleLoadParams.xStep = keyLoadParams.mStep;
        keyScaleLoadParams.yStep = dBaseSize / 64;
        keyScaleLoadParams.srcStride = keyScaleLoadParams.yStep;
        keyScaleLoadParams.dstStride = keyScaleLoadParams.yStep;
        LoadData(keyL0Tensor, keyL1Tensor, keyScaleL1Tensor, keyLoadParams, keyScaleLoadParams);
    }

    __aicore__ inline void LoadP2L0(const LocalTensor<INPUT_T>& probabilityL0Tensor, uint32_t probabilitySlot,
                                    uint32_t alignedKvTokenCount, uint32_t alignedQueryRows)
    {
        LoadData2DParamsV2 probabilityLoadParams{};
        probabilityLoadParams.mStep = USE_DN ? alignedKvTokenCount / 16 : alignedQueryRows / 16;
        probabilityLoadParams.kStep = USE_DN ? mBaseSize / 64 : alignedKvTokenCount / 64;
        probabilityLoadParams.srcStride = USE_DN ? s2BaseSize / 16 : mBaseSize / 16;
        probabilityLoadParams.dstStride = USE_DN ? mBaseSize / 16 : alignedQueryRows / 16;
        probabilityLoadParams.ifTranspose = USE_DN;
        LoadData2DMxParams probabilityScaleLoadParams{};
        probabilityScaleLoadParams.xStep = USE_DN ? mBaseSize / 16 : alignedQueryRows / 16;
        probabilityScaleLoadParams.yStep = alignedKvTokenCount / 64;
        probabilityScaleLoadParams.srcStride = s2BaseSize / 64 + 1;
        probabilityScaleLoadParams.dstStride = alignedKvTokenCount / 64;
        LoadData(probabilityL0Tensor, crossBuffers_.GetPSlot(probabilitySlot).template ReinterpretCast<INPUT_T>(),
                 crossBuffers_.GetPScaleSlot(probabilitySlot).template ReinterpretCast<SCALE_T>(),
                 probabilityLoadParams, probabilityScaleLoadParams);
    }

    __aicore__ inline void LoadV2L0(const LocalTensor<KV_T>& valueL0Tensor, const LocalTensor<KV_T>& valueL1Tensor,
                                    const LocalTensor<SCALE_T>& valueScaleL1Tensor, uint32_t alignedKvTokenCount)
    {
        LoadData2DParamsV2 valueLoadParams{};
        valueLoadParams.mStep = alignedKvTokenCount / 16;
        valueLoadParams.kStep = dVBaseSize / 64;
        valueLoadParams.srcStride = s2BaseSize / 16;
        valueLoadParams.dstStride = (dVBaseSize + PADDING_CHANNEL_COUNT) / FRACTAL_SIZE;
        valueLoadParams.ifTranspose = true;
        LoadData2DMxParams valueScaleLoadParams{};
        valueScaleLoadParams.xStep = dVBaseSize / 16;
        valueScaleLoadParams.yStep = alignedKvTokenCount / 64;
        valueScaleLoadParams.srcStride = s2BaseSize / 64;
        valueScaleLoadParams.dstStride = alignedKvTokenCount / 64;
        LoadData(valueL0Tensor, valueL1Tensor, valueScaleL1Tensor, valueLoadParams, valueScaleLoadParams);
    }

    template <bool IsBbndKvPayload = false>
    __aicore__ inline void CopyFp4RowsGm2L1(const LocalTensor<uint8_t>& payloadL1Tensor,
                                            const GlobalTensor<uint8_t>& payloadGmTensor, uint32_t rowCount,
                                            uint32_t rowByteCount, uint64_t sourceRowByteStride,
                                            uint32_t destinationRowStride)
    {
        if (rowCount == 0) {
            return;
        }
        // BBND 交错头读放大修复：128B(D256)/64B(D128) 有效行配 256B 源步长时，ND2NZ 每行
        // 会带回两个 128B sector（相邻 KV head），约 2x HBM 读放大。把奇偶 token 拆开、各自
        // 用 512B 步长，只取本头有效行所需 sector；偶数行写 L1 偶数 NZ 行、奇数行写奇数 NZ 行
        // （dstNzNStride=2），还原原始 NZ 排布。仅 BBND KV payload 且步长 256B、行宽<256B 触发。
        if constexpr (IsBbndKvPayload) {
            if (sourceRowByteStride == 256U && rowByteCount < 256U) {
                const uint32_t evenCount = (rowCount + 1U) / 2U;
                const uint32_t oddCount = rowCount / 2U;
                if (oddCount == evenCount) {
                    // 行数为偶：一次 ndNum=2 双矩阵（偶/奇各一矩阵），省一次发指令、缩短 MTE2。
                    Nd2NzParams p{};
                    p.ndNum = 2;
                    p.nValue = evenCount;
                    p.dValue = rowByteCount;
                    p.srcDValue = 512U;
                    p.srcNdMatrixStride = 256U;
                    p.dstNzNStride = 2;
                    p.dstNzMatrixStride = 32U;
                    p.dstNzC0Stride = destinationRowStride;
                    DataCopy<uint8_t>(payloadL1Tensor, payloadGmTensor, p);
                } else {
                    // 行数为奇：两矩阵 nValue 不等，退化为两次单矩阵。
                    Nd2NzParams pe{};
                    pe.ndNum = 1;
                    pe.nValue = evenCount;
                    pe.dValue = rowByteCount;
                    pe.srcDValue = 512U;
                    pe.dstNzNStride = 2;
                    pe.dstNzC0Stride = destinationRowStride;
                    DataCopy<uint8_t>(payloadL1Tensor, payloadGmTensor, pe);
                    Nd2NzParams po{};
                    po.ndNum = 1;
                    po.nValue = oddCount;
                    po.dValue = rowByteCount;
                    po.srcDValue = 512U;
                    po.dstNzNStride = 2;
                    po.dstNzC0Stride = destinationRowStride;
                    DataCopy<uint8_t>(payloadL1Tensor[32U], payloadGmTensor[256U], po);
                }
                return;
            }
        }
        Nd2NzParams payloadCopyParams{};
        payloadCopyParams.ndNum = 1;
        payloadCopyParams.nValue = rowCount;
        payloadCopyParams.dValue = rowByteCount;
        payloadCopyParams.dstNzC0Stride = destinationRowStride;
        payloadCopyParams.dstNzNStride = 1;
        // ND2NZ 的 srcDValue 只有 16 bit，大 head stride 退化为逐行搬运。
        if (sourceRowByteStride <= 65535U) {
            payloadCopyParams.srcDValue = static_cast<uint16_t>(sourceRowByteStride);
            DataCopy<uint8_t>(payloadL1Tensor, payloadGmTensor, payloadCopyParams);
        } else {
            payloadCopyParams.nValue = 1;
            payloadCopyParams.srcDValue = rowByteCount;
            for (uint32_t rowIndex = 0; rowIndex < rowCount; ++rowIndex) {
                DataCopy<uint8_t>(payloadL1Tensor[rowIndex * 32U], payloadGmTensor[rowIndex * sourceRowByteStride],
                                  payloadCopyParams);
            }
        }
    }

    __aicore__ inline void CopyQGm2L1Dn(const LocalTensor<Q_T>& queryL1Tensor, Mxfp4CubeTask& runInfo)
    {
        if (runInfo.actMSize == 0) {
            return;
        }

        LocalTensor<uint8_t> queryL1Bytes = queryL1Tensor.template ReinterpretCast<uint8_t>();
        constexpr uint32_t queryRowBytes = dBaseSize / 2;
        const uint64_t queryHeadCount = static_cast<uint64_t>(constInfo_.realN2Size) * constInfo_.realGSize;
        uint64_t queryGmByteOffset = 0;
        uint64_t rowStride = queryRowBytes;
        if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_BNSD) {
            queryGmByteOffset =
                ((static_cast<uint64_t>(runInfo.bIdx) * queryHeadCount + runInfo.realN2Idx) * constInfo_.s1Size +
                 runInfo.gS1Idx) *
                queryRowBytes;
            rowStride = queryRowBytes;
        } else {
            uint64_t batchTokenBase = 0;
            if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_TND) {
                batchTokenBase = qSeqParserPtr_->GetTBase(runInfo.bIdx);
            } else {
                batchTokenBase = static_cast<uint64_t>(runInfo.bIdx) * constInfo_.s1Size;
            }
            // DN 已展开 head，realGSize == 1，realN2Idx 是 Q head（不是 KV head）。
            queryGmByteOffset =
                ((batchTokenBase + runInfo.gS1Idx) * queryHeadCount + runInfo.realN2Idx) * queryRowBytes;
            rowStride = queryHeadCount * queryRowBytes;
        }
        if (NeedsQueryRowGap(runInfo)) {
            const uint32_t firstRows = CrossBufferType::FirstAivRows(runInfo);
            CopyFp4RowsGm2L1(queryL1Bytes, queryGm_[queryGmByteOffset], firstRows, queryRowBytes, rowStride,
                             runInfo.actMSizeAlign32);
            CopyFp4RowsGm2L1(queryL1Bytes[CrossBufferType::AlignedHalfRows(runInfo) * FP4_L1_NZ_ROW_BYTES],
                             queryGm_[queryGmByteOffset + firstRows * rowStride], runInfo.actMSize - firstRows,
                             queryRowBytes, rowStride, runInfo.actMSizeAlign32);
            return;
        }
        CopyFp4RowsGm2L1(queryL1Bytes, queryGm_[queryGmByteOffset], runInfo.actMSize, queryRowBytes, rowStride,
                         runInfo.actMSizeAlign32);
    }

    __aicore__ inline bool NeedsQueryRowGap(const Mxfp4CubeTask& task) const
    {
        return task.actMSize > 1U && CrossBufferType::FirstAivRows(task) != CrossBufferType::AlignedHalfRows(task);
    }

    __aicore__ inline void CopyQGm2L1Nd(const LocalTensor<Q_T>& queryL1Tensor, Mxfp4CubeTask& runInfo)
    {
        LocalTensor<uint8_t> bytes = queryL1Tensor.template ReinterpretCast<uint8_t>();
        if (NeedsQueryRowGap(runInfo)) {
            const uint32_t firstRows = CrossBufferType::FirstAivRows(runInfo);
            CopyQRowsNd(bytes, runInfo, runInfo.gS1Idx, firstRows);
            CopyQRowsNd(bytes[CrossBufferType::AlignedHalfRows(runInfo) * FP4_L1_NZ_ROW_BYTES], runInfo,
                        runInfo.gS1Idx + firstRows, runInfo.actMSize - firstRows);
        } else {
            CopyQRowsNd(bytes, runInfo, runInfo.gS1Idx, runInfo.actMSize);
        }
    }

    __aicore__ inline void CopyQRowsNd(const LocalTensor<uint8_t>& queryL1Bytes, const Mxfp4CubeTask& runInfo,
                                       uint32_t firstMergedRow, uint32_t remainingQueryRows)
    {
        if constexpr (LAYOUT != LayOutTypeEnum::LAYOUT_BNSD) {
            constexpr uint32_t queryRowBytes = dBaseSize / 2;
            const uint32_t groupSize = constInfo_.realGSize;
            const uint64_t tokenByteStride = static_cast<uint64_t>(constInfo_.realN2Size) * groupSize * queryRowBytes;
            uint64_t batchTokenBase = 0;
            if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_TND) {
                batchTokenBase = qSeqParserPtr_->GetTBase(runInfo.bIdx);
            } else {
                batchTokenBase = static_cast<uint64_t>(runInfo.bIdx) * constInfo_.s1Size;
            }
            const uint32_t firstGroupHead = firstMergedRow % groupSize;
            uint64_t queryGmByteOffset =
                (batchTokenBase + firstMergedRow / groupSize) * tokenByteStride +
                (static_cast<uint64_t>(runInfo.realN2Idx) * groupSize + firstGroupHead) * queryRowBytes;
            uint32_t copiedRows = 0;
            // 只有一个 KV head 时，GM 中 T、G 本来就是连续的。
            if (constInfo_.realN2Size == 1) {
                CopyFp4RowsGm2L1(queryL1Bytes, queryGm_[queryGmByteOffset], remainingQueryRows, queryRowBytes,
                                 queryRowBytes, runInfo.actMSizeAlign32);
                return;
            }
            // 不完整首 tokenIndex 单独搬；完整的首、尾 tokenIndex 均参与批量搬运。
            if (firstGroupHead != 0) {
                const uint32_t firstTokenRowCount =
                    AttentionCommon::Min(remainingQueryRows, groupSize - firstGroupHead);
                CopyFp4RowsGm2L1(queryL1Bytes, queryGm_[queryGmByteOffset], firstTokenRowCount, queryRowBytes,
                                 queryRowBytes, runInfo.actMSizeAlign32);
                copiedRows += firstTokenRowCount;
                remainingQueryRows -= firstTokenRowCount;
                queryGmByteOffset += tokenByteStride - firstGroupHead * queryRowBytes;
            }
            const uint32_t fullTokenCount = remainingQueryRows / groupSize;
            if (fullTokenCount != 0) {
                Nd2NzParams queryCopyParams{};
                queryCopyParams.ndNum = fullTokenCount;
                queryCopyParams.nValue = groupSize;
                queryCopyParams.dValue = queryRowBytes;
                queryCopyParams.srcDValue = queryRowBytes;
                queryCopyParams.dstNzC0Stride = runInfo.actMSizeAlign32;
                queryCopyParams.dstNzNStride = 1;
                // 多个 tokenIndex 拼入同一个 NZ 矩阵，目标行偏移以 32B 为单位。
                queryCopyParams.dstNzMatrixStride = groupSize * 32U;
                if (tokenByteStride <= 65535U) {
                    queryCopyParams.srcNdMatrixStride = static_cast<uint16_t>(tokenByteStride);
                    DataCopy<uint8_t>(queryL1Bytes[copiedRows * 32U], queryGm_[queryGmByteOffset], queryCopyParams);
                } else {
                    queryCopyParams.ndNum = 1;
                    for (uint32_t tokenIndex = 0; tokenIndex < fullTokenCount; ++tokenIndex) {
                        DataCopy<uint8_t>(queryL1Bytes[(copiedRows + tokenIndex * groupSize) * 32U],
                                          queryGm_[queryGmByteOffset + tokenIndex * tokenByteStride], queryCopyParams);
                    }
                }
                const uint32_t fullTokenRowCount = fullTokenCount * groupSize;
                copiedRows += fullTokenRowCount;
                remainingQueryRows -= fullTokenRowCount;
                queryGmByteOffset += fullTokenCount * tokenByteStride;
            }
            if (remainingQueryRows != 0) {
                CopyFp4RowsGm2L1(queryL1Bytes[copiedRows * 32U], queryGm_[queryGmByteOffset], remainingQueryRows,
                                 queryRowBytes, queryRowBytes, runInfo.actMSizeAlign32);
            }
        }
    }

    __aicore__ inline void CopyQScaleRowsNdStandard(const LocalTensor<uint16_t>& queryScaleL1Pairs,
                                                    const Mxfp4CubeTask& runInfo, uint32_t firstMergedRow,
                                                    uint32_t rowCount, uint32_t wsPairOffset)
    {
        if constexpr (LAYOUT != LayOutTypeEnum::LAYOUT_BNSD) {
            if (rowCount == 0) {
                return;
            }
            constexpr uint32_t scalePairsPerQueryRow = dBaseSize / MXFP_DIVISOR_SIZE;
            const uint32_t groupSize = constInfo_.realGSize;
            const uint64_t queryHeadCount = static_cast<uint64_t>(constInfo_.realN2Size) * groupSize;
            const uint64_t tokenPairStride = queryHeadCount * scalePairsPerQueryRow;
            uint64_t batchTokenBase = 0;
            if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_TND) {
                batchTokenBase = qSeqParserPtr_->GetTBase(runInfo.bIdx);
            } else {
                batchTokenBase = static_cast<uint64_t>(runInfo.bIdx) * constInfo_.s1Size;
            }
            const uint32_t firstGroupHead = firstMergedRow % groupSize;
            const uint64_t firstGmOffset =
                (batchTokenBase + firstMergedRow / groupSize) * tokenPairStride +
                (static_cast<uint64_t>(runInfo.realN2Idx) * groupSize + firstGroupHead) * scalePairsPerQueryRow;

            Dn2NzParams copyParams{};
            copyParams.dnNum = 1;
            copyParams.nValue = scalePairsPerQueryRow;
            copyParams.srcDValue = scalePairsPerQueryRow;
            copyParams.dstNzC0Stride = scalePairsPerQueryRow;
            copyParams.dstNzNStride = 1;

            // Fast path 1: single KV head or all rows within one token (e.g. Sq=1 Decode) — contiguous in GM.
            if (constInfo_.realN2Size == 1 || firstGroupHead + rowCount <= groupSize) {
                copyParams.dValue = rowCount;
                DataCopy<uint16_t>(queryScaleL1Pairs, queryScaleGm_[firstGmOffset], copyParams);
                return;
            }
            // Fast path 2: G is a multiple of 16 and starts at head 0 — each token lands on a 16-row fractal boundary.
            if (firstGroupHead == 0 && (groupSize % FRACTAL_SIZE) == 0U) {
                uint32_t copied = 0;
                uint64_t gmOffset = firstGmOffset;
                while (copied < rowCount) {
                    const uint32_t rowsThisToken = AttentionCommon::Min(rowCount - copied, groupSize);
                    copyParams.dValue = rowsThisToken;
                    DataCopy<uint16_t>(queryScaleL1Pairs[copied * scalePairsPerQueryRow], queryScaleGm_[gmOffset],
                                       copyParams);
                    copied += rowsThisToken;
                    gmOffset += tokenPairStride;
                }
                return;
            }
            // General path (MTP Sq >= 2 with G % 16 != 0 and N_kv > 1):
            // Pack <= 128 rows (<= 1 KiB) contiguously in per-AIC workspace, flush cache, then single Dn2Nz DMA.
            const uint32_t totalPairs = rowCount * scalePairsPerQueryRow;
            for (uint32_t row = 0; row < rowCount; ++row) {
                const uint32_t merged = firstMergedRow + row;
                const uint64_t srcOffset =
                    (batchTokenBase + merged / groupSize) * tokenPairStride +
                    (static_cast<uint64_t>(runInfo.realN2Idx) * groupSize + merged % groupSize) * scalePairsPerQueryRow;
                for (uint32_t p = 0; p < scalePairsPerQueryRow; ++p) {
                    wsQScaleGm_.SetValue(wsPairOffset + row * scalePairsPerQueryRow + p,
                                         queryScaleGm_.GetValue(srcOffset + p));
                }
            }
            for (uint32_t off = 0; off < totalPairs; off += 32U) {
                DataCacheCleanAndInvalid<uint16_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(
                    wsQScaleGm_[wsPairOffset + off]);
            }
            copyParams.dValue = rowCount;
            DataCopy<uint16_t>(queryScaleL1Pairs, wsQScaleGm_[wsPairOffset], copyParams);
        }
    }

    __aicore__ inline void CopyQScaleGm2L1(const LocalTensor<SCALE_T>& queryScaleL1Tensor, Mxfp4CubeTask& runInfo)
    {
        if (runInfo.actMSize == 0) {
            return;
        }
        // uint16_t 原样搬运一对 E8M0，不做数值转换。
        // L1: [ceil(M/16),D/64,16,2]，scale 起点由完整 Q payload 预留决定。
        LocalTensor<uint16_t> queryScaleL1Pairs = queryScaleL1Tensor.template ReinterpretCast<uint16_t>();
        constexpr uint32_t scalePairsPerQueryRow = dBaseSize / MXFP_DIVISOR_SIZE;
        const uint32_t groupSize = constInfo_.realGSize;
        const uint64_t queryHeadCount = static_cast<uint64_t>(constInfo_.realN2Size) * groupSize;

        if constexpr (!USE_DN) {
            if (!constInfo_.isQDescalePacked) {
                if (NeedsQueryRowGap(runInfo)) {
                    const uint32_t firstRows = CrossBufferType::FirstAivRows(runInfo);
                    CopyQScaleRowsNdStandard(queryScaleL1Pairs, runInfo, runInfo.gS1Idx, firstRows, 0U);
                    CopyQScaleRowsNdStandard(
                        queryScaleL1Pairs[CrossBufferType::AlignedHalfRows(runInfo) * scalePairsPerQueryRow], runInfo,
                        runInfo.gS1Idx + firstRows, runInfo.actMSize - firstRows, 512U);
                } else {
                    CopyQScaleRowsNdStandard(queryScaleL1Pairs, runInfo, runInfo.gS1Idx, runInfo.actMSize, 0U);
                }
                return;
            }
        }

        uint64_t queryScaleGmPairOffset = 0;
        uint32_t srcDValue = scalePairsPerQueryRow;
        if constexpr (USE_DN) {
            if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_BNSD) {
                queryScaleGmPairOffset =
                    ((static_cast<uint64_t>(runInfo.bIdx) * queryHeadCount + runInfo.realN2Idx) * constInfo_.s1Size +
                     runInfo.gS1Idx) *
                    scalePairsPerQueryRow;
                srcDValue = scalePairsPerQueryRow;
            } else {
                uint64_t batchTokenBase = 0;
                if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_TND) {
                    batchTokenBase = qSeqParserPtr_->GetTBase(runInfo.bIdx);
                } else {
                    batchTokenBase = static_cast<uint64_t>(runInfo.bIdx) * constInfo_.s1Size;
                }
                queryScaleGmPairOffset =
                    ((batchTokenBase + runInfo.gS1Idx) * queryHeadCount + runInfo.realN2Idx) * scalePairsPerQueryRow;
                srcDValue = static_cast<uint32_t>(queryHeadCount * scalePairsPerQueryRow);
            }
        } else {
            // Packed ND decode q_descale: N2TGD [N2, T, G, D/64, 2] or BN2SGD [B, N2, S1, G, D/64, 2].
            if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_TND) {
                const uint64_t batchTokenBase = qSeqParserPtr_->GetTBase(runInfo.bIdx);
                queryScaleGmPairOffset =
                    (static_cast<uint64_t>(runInfo.realN2Idx) * qSeqParserPtr_->GetTSize() * groupSize +
                     batchTokenBase * groupSize + runInfo.gS1Idx) *
                    scalePairsPerQueryRow;
            } else {
                queryScaleGmPairOffset =
                    ((static_cast<uint64_t>(runInfo.bIdx) * constInfo_.realN2Size + runInfo.realN2Idx) *
                         constInfo_.s1Size * groupSize +
                     runInfo.gS1Idx) *
                    scalePairsPerQueryRow;
            }
            srcDValue = scalePairsPerQueryRow;
        }
        Dn2NzParams queryScaleCopyParams{};
        queryScaleCopyParams.dnNum = 1;
        queryScaleCopyParams.nValue = scalePairsPerQueryRow;
        queryScaleCopyParams.dValue = runInfo.actMSize;
        queryScaleCopyParams.srcDValue = static_cast<uint16_t>(srcDValue);
        queryScaleCopyParams.dstNzC0Stride = scalePairsPerQueryRow;
        queryScaleCopyParams.dstNzNStride = 1;
        if (NeedsQueryRowGap(runInfo)) {
            const uint32_t firstRows = CrossBufferType::FirstAivRows(runInfo);
            queryScaleCopyParams.dValue = firstRows;
            DataCopy<uint16_t>(queryScaleL1Pairs, queryScaleGm_[queryScaleGmPairOffset], queryScaleCopyParams);
            queryScaleCopyParams.dValue = runInfo.actMSize - firstRows;
            DataCopy<uint16_t>(queryScaleL1Pairs[CrossBufferType::AlignedHalfRows(runInfo) * scalePairsPerQueryRow],
                               queryScaleGm_[queryScaleGmPairOffset +
                                             static_cast<uint64_t>(firstRows) * queryScaleCopyParams.srcDValue],
                               queryScaleCopyParams);
            return;
        }
        DataCopy<uint16_t>(queryScaleL1Pairs, queryScaleGm_[queryScaleGmPairOffset], queryScaleCopyParams);
    }

    __aicore__ inline void CopyKvPayloadGm2L1(const LocalTensor<uint8_t>& kvPayloadL1Tensor,
                                              const GlobalTensor<uint8_t>& kvPayloadGmTensor,
                                              uint64_t pageLogicalStride, uint64_t headLogicalStride,
                                              uint32_t payloadRowBytes, Mxfp4CubeTask& runInfo)
    {
        if constexpr (!PAGE_ATTENTION) {
            if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_BNSD) {
                const uint64_t srcOffset =
                    ((static_cast<uint64_t>(runInfo.bIdx) * constInfo_.n2Size + runInfo.n2Idx) * constInfo_.s2Size +
                     runInfo.s2Idx) *
                    payloadRowBytes;
                CopyFp4RowsGm2L1<false>(kvPayloadL1Tensor, kvPayloadGmTensor[srcOffset], runInfo.actSingleLoopS2Size,
                                        payloadRowBytes, payloadRowBytes, s2BaseSize);
            } else {
                uint64_t batchTokenBase = 0;
                if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_TND) {
                    batchTokenBase = kvSeqParserPtr_->GetTBase(runInfo.bIdx);
                } else {
                    batchTokenBase = static_cast<uint64_t>(runInfo.bIdx) * constInfo_.s2Size;
                }
                const uint64_t tokenByteStride = static_cast<uint64_t>(constInfo_.n2Size) * payloadRowBytes;
                const uint64_t srcOffset = (batchTokenBase + runInfo.s2Idx) * tokenByteStride +
                                           static_cast<uint64_t>(runInfo.n2Idx) * payloadRowBytes;
                CopyFp4RowsGm2L1<true>(kvPayloadL1Tensor, kvPayloadGmTensor[srcOffset], runInfo.actSingleLoopS2Size,
                                       payloadRowBytes, tokenByteStride, s2BaseSize);
            }
            return;
        }

        const uint32_t blockSize = constInfo_.blockSize;
        const uint64_t tokenByteStride =
            KvLayoutType == 1 ? static_cast<uint64_t>(constInfo_.n2Size) * payloadRowBytes : payloadRowBytes;
        const uint64_t defaultHeadByteStride = static_cast<uint64_t>(blockSize) * payloadRowBytes;
        const uint64_t headByteStride = KvLayoutType == 1
                                            ? payloadRowBytes
                                            : (headLogicalStride == 0 ? defaultHeadByteStride : headLogicalStride / 2);
        const uint64_t pageByteStride = pageLogicalStride == 0
                                            ? static_cast<uint64_t>(constInfo_.n2Size) * defaultHeadByteStride
                                            : pageLogicalStride / 2;
        uint32_t copiedTokenCount = 0;
        uint32_t pageChunk = 0;  // 页序号：与 runInfo.kvPageIdx 的缓存序一致
        while (copiedTokenCount < runInfo.actSingleLoopS2Size) {
            const uint64_t logicalTokenIndex = static_cast<uint64_t>(runInfo.s2Idx) + copiedTokenCount;
            const uint32_t pageTokenOffset = logicalTokenIndex & (blockSize - 1U);
            const uint32_t pageTokenCount = AttentionCommon::Min(
                static_cast<uint32_t>(runInfo.actSingleLoopS2Size - copiedTokenCount), blockSize - pageTokenOffset);
            const uint64_t physicalPageIndex = runInfo.kvPageIdx[pageChunk++];
            const uint64_t payloadGmByteOffset =
                physicalPageIndex * pageByteStride + static_cast<uint64_t>(runInfo.n2Idx) * headByteStride;
            if constexpr (KvLayoutType == 3) {
                // FP4 NZ 的物理分形为 [D/64, Bs, 32B]，与 L1 的 32B 内径一致，直接跨页直拷。
                DataCopyParams payloadCopyParams{};
                payloadCopyParams.blockCount = payloadRowBytes / 32U;
                payloadCopyParams.blockLen = pageTokenCount;
                payloadCopyParams.srcStride = blockSize - pageTokenCount;
                payloadCopyParams.dstStride = s2BaseSize - pageTokenCount;
                DataCopy<uint8_t>(kvPayloadL1Tensor[copiedTokenCount * 32U],
                                  kvPayloadGmTensor[payloadGmByteOffset + pageTokenOffset * 32U], payloadCopyParams);
            } else {
                const uint64_t sourceOffset = payloadGmByteOffset + pageTokenOffset * tokenByteStride;
                CopyFp4RowsGm2L1<KvLayoutType == 1>(kvPayloadL1Tensor[copiedTokenCount * 32U],
                                                    kvPayloadGmTensor[sourceOffset], pageTokenCount, payloadRowBytes,
                                                    tokenByteStride, s2BaseSize);
            }
            copiedTokenCount += pageTokenCount;
        }
    }

    // 调用者负责目标槽、payload/scale 区域及同步；搬运函数不分配或轮转 buffer。
    __aicore__ inline void CopyKGm2L1(const LocalTensor<KV_T>& keyL1Tensor, Mxfp4CubeTask& runInfo)
    {
        LocalTensor<uint8_t> keyL1Bytes = keyL1Tensor.template ReinterpretCast<uint8_t>();
        CopyKvPayloadGm2L1(keyL1Bytes, keyGm_, constInfo_.keyStrides.bnStride, constInfo_.keyStrides.n2Stride,
                           dBaseSize / 2, runInfo);
    }

    __aicore__ inline void CopyKScaleGm2L1(const LocalTensor<SCALE_T>& keyScaleL1Tensor, Mxfp4CubeTask& runInfo)
    {
        // 统一转换为 L1 [ceil(S/16),D/64,16,2]；PA_NZ 与该分形天然一致。
        constexpr uint32_t scalePairsPerKeyRow = dBaseSize / MXFP_DIVISOR_SIZE;
        LocalTensor<uint16_t> keyScaleL1Pairs = keyScaleL1Tensor.template ReinterpretCast<uint16_t>();
        if constexpr (!PAGE_ATTENTION) {
            Dn2NzParams keyScaleCopyParams{};
            keyScaleCopyParams.dnNum = 1;
            keyScaleCopyParams.nValue = scalePairsPerKeyRow;
            keyScaleCopyParams.dValue = runInfo.actSingleLoopS2Size;
            keyScaleCopyParams.dstNzC0Stride = scalePairsPerKeyRow;
            keyScaleCopyParams.dstNzNStride = 1;
            if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_BNSD) {
                const uint64_t srcOffset =
                    ((static_cast<uint64_t>(runInfo.bIdx) * constInfo_.n2Size + runInfo.n2Idx) * constInfo_.s2Size +
                     runInfo.s2Idx) *
                    scalePairsPerKeyRow;
                keyScaleCopyParams.srcDValue = scalePairsPerKeyRow;
                DataCopy<uint16_t>(keyScaleL1Pairs, keyScaleGm_[srcOffset], keyScaleCopyParams);
            } else {
                uint64_t batchTokenBase = 0;
                if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_TND) {
                    batchTokenBase = kvSeqParserPtr_->GetTBase(runInfo.bIdx);
                } else {
                    batchTokenBase = static_cast<uint64_t>(runInfo.bIdx) * constInfo_.s2Size;
                }
                const uint64_t tokenPairStride = static_cast<uint64_t>(constInfo_.n2Size) * scalePairsPerKeyRow;
                const uint64_t srcOffset = (batchTokenBase + runInfo.s2Idx) * tokenPairStride +
                                           static_cast<uint64_t>(runInfo.n2Idx) * scalePairsPerKeyRow;
                keyScaleCopyParams.srcDValue = static_cast<uint16_t>(tokenPairStride);
                DataCopy<uint16_t>(keyScaleL1Pairs, keyScaleGm_[srcOffset], keyScaleCopyParams);
            }
            return;
        }

        const uint32_t blockSize = constInfo_.blockSize;
        const uint64_t defaultHeadPairStride = static_cast<uint64_t>(blockSize) * scalePairsPerKeyRow;
        const uint64_t headPairStride =
            KvLayoutType == 1 ? scalePairsPerKeyRow
                              : (constInfo_.kDescaleStrides.n2Stride == 0 ? defaultHeadPairStride
                                                                          : constInfo_.kDescaleStrides.n2Stride / 2);
        const uint64_t tokenPairStride =
            KvLayoutType == 1 ? static_cast<uint64_t>(constInfo_.n2Size) * scalePairsPerKeyRow : scalePairsPerKeyRow;
        const uint64_t pagePairStride = constInfo_.kDescaleStrides.bnStride == 0
                                            ? static_cast<uint64_t>(constInfo_.n2Size) * defaultHeadPairStride
                                            : constInfo_.kDescaleStrides.bnStride / 2;
        Dn2NzParams keyScaleCopyParams{};
        keyScaleCopyParams.dnNum = 1;
        keyScaleCopyParams.nValue = scalePairsPerKeyRow;
        keyScaleCopyParams.srcDValue = tokenPairStride;
        keyScaleCopyParams.dstNzC0Stride = scalePairsPerKeyRow;
        keyScaleCopyParams.dstNzNStride = 1;
        uint32_t copiedTokenCount = 0;
        uint32_t pageChunk = 0;  // 页序号：与 runInfo.kvPageIdx 的缓存序一致
        while (copiedTokenCount < runInfo.actSingleLoopS2Size) {
            const uint64_t logicalTokenIndex = static_cast<uint64_t>(runInfo.s2Idx) + copiedTokenCount;
            const uint32_t pageTokenOffset = logicalTokenIndex & (blockSize - 1U);
            const uint32_t pageTokenCount = AttentionCommon::Min(
                static_cast<uint32_t>(runInfo.actSingleLoopS2Size - copiedTokenCount), blockSize - pageTokenOffset);
            const uint64_t physicalPageIndex = runInfo.kvPageIdx[pageChunk++];
            const uint64_t keyScaleGmPairOffset =
                physicalPageIndex * pagePairStride + static_cast<uint64_t>(runInfo.n2Idx) * headPairStride;
            if constexpr (KvLayoutType == 3) {
                DataCopyParams keyScaleDirectCopyParams{};
                keyScaleDirectCopyParams.blockCount = 1;
                keyScaleDirectCopyParams.blockLen = ((pageTokenCount + 15U) / 16U) * scalePairsPerKeyRow;
                DataCopy<uint16_t>(
                    keyScaleL1Pairs[copiedTokenCount * scalePairsPerKeyRow],
                    keyScaleGm_[keyScaleGmPairOffset + (pageTokenOffset / 16U) * scalePairsPerKeyRow * 16U],
                    keyScaleDirectCopyParams);
            } else {
                keyScaleCopyParams.dValue = pageTokenCount;
                DataCopy<uint16_t>(keyScaleL1Pairs[copiedTokenCount * scalePairsPerKeyRow],
                                   keyScaleGm_[keyScaleGmPairOffset + pageTokenOffset * tokenPairStride],
                                   keyScaleCopyParams);
            }
            copiedTokenCount += pageTokenCount;
        }
    }

    __aicore__ inline void CopyVGm2L1(const LocalTensor<KV_T>& valueL1Tensor, Mxfp4CubeTask& runInfo)
    {
        LocalTensor<uint8_t> valueL1Bytes = valueL1Tensor.template ReinterpretCast<uint8_t>();
        CopyKvPayloadGm2L1(valueL1Bytes, valueGm_, constInfo_.valueStrides.bnStride, constInfo_.valueStrides.n2Stride,
                           dVBaseSize / 2, runInfo);
        // PV 归约轴按 64 token 对齐；槽复用时清零无效 V 行。
        // 额外的 rowsum 常数列由 l1VPaddingBuffers_ 提供，不在这里修改。
        const uint32_t validKvTokenCount = runInfo.actSingleLoopS2Size;
        const uint32_t paddingTokenCount = (validKvTokenCount + 63U) / 64U * 64U - validKvTokenCount;
        if (paddingTokenCount != 0) {
            InitConstValueParams<uint16_t> paddingFillParams(1, static_cast<uint16_t>(paddingTokenCount), 0, 0);
            for (uint32_t valueChannelBlock = 0; valueChannelBlock < dVBaseSize / 64U; ++valueChannelBlock) {
                LocalTensor<uint16_t> valuePaddingL1Tensor =
                    valueL1Bytes[(valueChannelBlock * s2BaseSize + validKvTokenCount) * 32U]
                        .template ReinterpretCast<uint16_t>();
                Fill(valuePaddingL1Tensor, paddingFillParams);
            }
        }
    }

    __aicore__ inline LocalTensor<SCALE_T> GetKvScaleL1(uint32_t slot)
    {
        return l1KVBuffers_.Get(slot)
            .template GetTensor<uint8_t>(s2BaseSize * dBaseSize / 2)
            .template ReinterpretCast<SCALE_T>();
    }

    __aicore__ inline void PrefetchStaticVScale(uint32_t kvHead)
    {
        if (staticVScaleHead_ != INVALID_KV_HEAD) {
            staticVScaleSlot_ ^= 2U;
        }
        CopyStaticVScaleGm2L1(GetKvScaleL1(staticVScaleSlot_), kvHead);
        staticVScaleHead_ = kvHead;
    }

    // GM [Hkv,Dv,2] contains one E8M0 pair per channel. Repeat the same head for each S64 group.
    // Pair (d,g) lands at ((d / 16) * groups + g) * 16 + d % 16 in the existing V scale slot.
    __aicore__ inline void CopyStaticVScaleGm2L1(const LocalTensor<SCALE_T>& scale, uint32_t kvHead)
    {
        constexpr uint32_t groups = s2BaseSize / MXFP_DIVISOR_SIZE;
        Nd2NzParams params{};
        params.ndNum = groups;
        params.nValue = 1;
        params.dValue = dVBaseSize;
        params.srcDValue = dVBaseSize;
        params.srcNdMatrixStride = 0;
        params.dstNzC0Stride = groups;  // 32-byte blocks
        params.dstNzNStride = 1;
        params.dstNzMatrixStride = FRACTAL_SIZE;  // 16 uint16_t pairs per block
        auto dst = scale.template ReinterpretCast<uint16_t>();
        DataCopy<uint16_t>(dst, valueScaleGm_[kvHead * dVBaseSize], params);
    }

    __aicore__ inline void CopyVScaleGm2L1(const LocalTensor<SCALE_T>& valueScaleL1Tensor, Mxfp4CubeTask& runInfo)
    {
        // L1 固定为 [Dv/16,S2/64,16,2]；PA_NZ 直拷 32B 分形，其余布局做 ND2NZ。
        LocalTensor<uint16_t> valueScaleL1Pairs = valueScaleL1Tensor.template ReinterpretCast<uint16_t>();
        const uint32_t scaleGroupCount = (runInfo.actSingleLoopS2Size + 63U) / MXFP_DIVISOR_SIZE;
        Nd2NzParams valueScaleCopyParams{};
        valueScaleCopyParams.ndNum = 1;
        valueScaleCopyParams.dValue = dVBaseSize;
        valueScaleCopyParams.dstNzC0Stride = s2BaseSize / MXFP_DIVISOR_SIZE;
        valueScaleCopyParams.dstNzNStride = 1;

        if constexpr (!PAGE_ATTENTION) {
            const uint64_t s2ScaleGroupIdx = static_cast<uint64_t>(runInfo.s2Idx) / MXFP_DIVISOR_SIZE;
            if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_BNSD) {
                const uint64_t s2ScaleBlocksPerBatch = (constInfo_.s2Size + 63ULL) / MXFP_DIVISOR_SIZE;
                const uint64_t sourceOffset =
                    ((static_cast<uint64_t>(runInfo.bIdx) * constInfo_.n2Size + runInfo.n2Idx) * s2ScaleBlocksPerBatch +
                     s2ScaleGroupIdx) *
                    dVBaseSize;
                valueScaleCopyParams.nValue = scaleGroupCount;
                valueScaleCopyParams.srcDValue = dVBaseSize;
                DataCopy<uint16_t>(valueScaleL1Pairs, valueScaleGm_[sourceOffset], valueScaleCopyParams);
            } else {
                uint64_t batchScaleBase = 0;
                if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_TND) {
                    // 非分页 TND 下 v_descale 按每条请求的物理分配段长向上 64 对齐后拼接（与 cu_seqlens_kv 一致），
                    // 即使传入 seqused_kv < physicalLen 也不改变后续 batch 的物理基址。
                    for (uint32_t idx = 0; idx < runInfo.bIdx; ++idx) {
                        const uint64_t physicalLen =
                            kvSeqParserPtr_->GetTBase(idx + 1U) - kvSeqParserPtr_->GetTBase(idx);
                        batchScaleBase += (physicalLen + 63ULL) >> 6;
                    }
                } else {
                    batchScaleBase =
                        static_cast<uint64_t>(runInfo.bIdx) * ((constInfo_.s2Size + 63ULL) / MXFP_DIVISOR_SIZE);
                }
                const uint64_t scaleGroupPairStride = static_cast<uint64_t>(constInfo_.n2Size) * dVBaseSize;
                const uint64_t sourceOffset = (batchScaleBase + s2ScaleGroupIdx) * scaleGroupPairStride +
                                              static_cast<uint64_t>(runInfo.n2Idx) * dVBaseSize;
                if (scaleGroupPairStride <= 65535U) {
                    valueScaleCopyParams.nValue = scaleGroupCount;
                    valueScaleCopyParams.srcDValue = static_cast<uint16_t>(scaleGroupPairStride);
                    DataCopy<uint16_t>(valueScaleL1Pairs, valueScaleGm_[sourceOffset], valueScaleCopyParams);
                } else {
                    valueScaleCopyParams.nValue = 1;
                    valueScaleCopyParams.srcDValue = dVBaseSize;
                    for (uint32_t scaleGroupIndex = 0; scaleGroupIndex < scaleGroupCount; ++scaleGroupIndex) {
                        DataCopy<uint16_t>(valueScaleL1Pairs[scaleGroupIndex * 16U],
                                           valueScaleGm_[sourceOffset + scaleGroupIndex * scaleGroupPairStride],
                                           valueScaleCopyParams);
                    }
                }
            }
            return;
        }

        const uint32_t scaleGroupsPerPage = constInfo_.blockSize / MXFP_DIVISOR_SIZE;
        const uint64_t defaultHeadPairStride = static_cast<uint64_t>(scaleGroupsPerPage) * dVBaseSize;
        const uint64_t headPairStride =
            KvLayoutType == 1 ? dVBaseSize
                              : (constInfo_.vDescaleStrides.n2Stride == 0 ? defaultHeadPairStride
                                                                          : constInfo_.vDescaleStrides.n2Stride / 2);
        const uint64_t scaleGroupPairStride =
            KvLayoutType == 1 ? static_cast<uint64_t>(constInfo_.n2Size) * dVBaseSize : dVBaseSize;
        const uint64_t pagePairStride = constInfo_.vDescaleStrides.bnStride == 0
                                            ? static_cast<uint64_t>(constInfo_.n2Size) * defaultHeadPairStride
                                            : constInfo_.vDescaleStrides.bnStride / 2;
        uint32_t copiedScaleGroupCount = 0;
        uint32_t pageChunk = 0;  // 页序号：与 runInfo.kvPageIdx 的缓存序一致
        while (copiedScaleGroupCount < scaleGroupCount) {
            const uint64_t logicalScaleGroupIndex =
                static_cast<uint64_t>(runInfo.s2Idx) / MXFP_DIVISOR_SIZE + copiedScaleGroupCount;
            const uint32_t pageScaleGroupOffset = logicalScaleGroupIndex & (scaleGroupsPerPage - 1U);
            const uint32_t pageScaleGroupCount = AttentionCommon::Min(scaleGroupCount - copiedScaleGroupCount,
                                                                      scaleGroupsPerPage - pageScaleGroupOffset);
            const uint64_t physicalPageIndex = runInfo.kvPageIdx[pageChunk++];
            const uint64_t valueScaleGmPairOffset =
                physicalPageIndex * pagePairStride + static_cast<uint64_t>(runInfo.n2Idx) * headPairStride;
            if constexpr (KvLayoutType == 3) {
                DataCopyParams valueScaleDirectCopyParams{};
                valueScaleDirectCopyParams.blockCount = dVBaseSize / 16U;
                valueScaleDirectCopyParams.blockLen = pageScaleGroupCount;
                valueScaleDirectCopyParams.srcStride = scaleGroupsPerPage - pageScaleGroupCount;
                valueScaleDirectCopyParams.dstStride = s2BaseSize / MXFP_DIVISOR_SIZE - pageScaleGroupCount;
                DataCopy<uint16_t>(valueScaleL1Pairs[copiedScaleGroupCount * 16U],
                                   valueScaleGm_[valueScaleGmPairOffset + pageScaleGroupOffset * 16U],
                                   valueScaleDirectCopyParams);
            } else {
                const uint64_t sourceOffset = valueScaleGmPairOffset + pageScaleGroupOffset * scaleGroupPairStride;
                if (scaleGroupPairStride <= 65535U) {
                    valueScaleCopyParams.nValue = pageScaleGroupCount;
                    valueScaleCopyParams.srcDValue = static_cast<uint16_t>(scaleGroupPairStride);
                    DataCopy<uint16_t>(valueScaleL1Pairs[copiedScaleGroupCount * 16U], valueScaleGm_[sourceOffset],
                                       valueScaleCopyParams);
                } else {
                    valueScaleCopyParams.nValue = 1;
                    valueScaleCopyParams.srcDValue = dVBaseSize;
                    for (uint32_t scaleGroupIndex = 0; scaleGroupIndex < pageScaleGroupCount; ++scaleGroupIndex) {
                        DataCopy<uint16_t>(valueScaleL1Pairs[(copiedScaleGroupCount + scaleGroupIndex) * 16U],
                                           valueScaleGm_[sourceOffset + scaleGroupIndex * scaleGroupPairStride],
                                           valueScaleCopyParams);
                    }
                }
            }
            copiedScaleGroupCount += pageScaleGroupCount;
        }
    }
};

template <typename INPUT_T, typename T, LayOutTypeEnum layout = LayOutTypeEnum::None,
          S1TemplateType s1TemplateType = S1TemplateType::Aligned128,
          S2TemplateType s2TemplateType = S2TemplateType::Aligned128,
          DTemplateType dTemplateType = DTemplateType::Aligned128,
          DTemplateType dVTemplateType = DTemplateType::Aligned128, uint8_t KvLayoutType = 0, bool useDn = false,
          bool enableQf322F32Pre = false>
class QuantFlashAttnBlockCubeMxfp4Dummy {
public:
    static constexpr bool ENABLE_QF322F32_PRE = enableQf322F32Pre;
    static constexpr uint32_t mBaseSize = static_cast<uint32_t>(s1TemplateType);
    static constexpr uint32_t s2BaseSize = static_cast<uint32_t>(s2TemplateType);
    static constexpr uint32_t dBaseSize = static_cast<uint32_t>(dTemplateType);
    static constexpr uint32_t dVBaseSize = static_cast<uint32_t>(dVTemplateType);
    static constexpr LayOutTypeEnum LAYOUT = layout;
    static constexpr bool PAGE_ATTENTION = KvLayoutType > 0;
    static constexpr bool USE_DN = useDn;
    using Q_T = INPUT_T;
    using KV_T = INPUT_T;
    using MM_T = T;
    using ConstInfoX = ConstInfo_t;
    using RunInfoX = Mxfp4CubeTask;
    __aicore__ inline QuantFlashAttnBlockCubeMxfp4Dummy(ConstInfoX&) {}
};

}  // namespace BaseApi
#endif  // QUANT_FLASH_ATTN_BLOCK_CUBE_MXFP4_H_
