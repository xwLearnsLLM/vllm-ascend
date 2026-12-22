/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef QFA_VF_SOFTMAX_FP32_MXFP4_H_
#define QFA_VF_SOFTMAX_FP32_MXFP4_H_
#include "kernel_operator.h"
#include "../quant_flash_attn_common_def.h"

namespace Mxfp4Api {
using BaseApi::QuantSchema;
using namespace AscendC;
using namespace AscendC::Reg;

// 单个 FP32 向量寄存器包含 64 个通道，DN 将其作为固定 Q 步长。
constexpr uint32_t VEC1_ROWS = 64U;
constexpr uint32_t QUANT_GROUP_SIZE = 32U;           // 共用一个 MXFP4 scale 的 KV 元素数。
constexpr int16_t QUANT_GROUP_LANE_SHIFT = 5;        // 将通道下标除以 S32 对应的右移位数。
constexpr uint32_t DN_FULL_CHUNK_N = 128U;           // KV 维度上一个完整的 QK/Fixpipe score 子块长度。
constexpr uint32_t DN_HALF_CHUNK_N = 64U;            // 因果 S128 对角块的一半长度。
constexpr uint32_t WIDE_TASK_N = 256U;               // D128 每个任务包含两个 S128 子块。
constexpr uint32_t DN_REDUCE_COLUMNS_PER_STEP = 4U;  // MaxDnFour 每次归约 4 个相邻 KV 列。
constexpr uint32_t DN_COLUMNS_PER_PAIR = 2U;         // 解交织加载一次读取 1 个偶数列与 1 个奇数列。
constexpr uint32_t DN_SMALL_ROW_PAIR_ROWS = 2U;      // 紧凑 VF 寄存器容纳 2 个 S32 查询行。
// 一对紧凑 Q 行占用低/高半字节，第二对行占用独立字节。
constexpr int16_t FP4_NIBBLE_BITS = 4;
constexpr int16_t PACKED_BYTE_BITS = 8;
constexpr uint32_t DN_PACKED_WORD_STRIDE = VEC1_ROWS / (BaseApi::MXFP4_VALUES_PER_BYTE * sizeof(uint32_t));

// 两个 S64 score 寄存器覆盖每行 4 个 S32 分组，一个 Q16 批次填满一个指数寄存器。
constexpr uint32_t ND_SCORE_REGISTER_KEYS = VEC1_ROWS;
constexpr uint32_t ND_BATCH_ROWS = BaseApi::ND_P_TILE_ROWS;
constexpr uint32_t ND_GROUPS_PER_ROW = BaseApi::ND_P_TILE_TOKENS / QUANT_GROUP_SIZE;
constexpr uint32_t ND_GROUPS_PER_SCORE_REGISTER = ND_SCORE_REGISTER_KEYS / QUANT_GROUP_SIZE;
constexpr int16_t ND_GROUPS_PER_ROW_SHIFT = 2;  // 将连续的 4*r+g 指数通道映射回行 r。
constexpr uint32_t ND_PACKED_HALF_ROW_BYTES = ND_SCORE_REGISTER_KEYS / BaseApi::MXFP4_VALUES_PER_BYTE;

// 不可见分组没有概率，也不参与运行时最大值归约。
constexpr float INVALID_GROUP_EXPONENT = -3.402823466e+38F;
// 在自然对数与以 2 为底对数之间转换 score 和二进制指数参考值。
constexpr float MXFP4_LN2 = 0.6931471805599453F;
constexpr float MXFP4_INV_LN2 = 1.4426950408889634F;
constexpr float MXFP4_NEG_LOG2_CX_DELTA = -2.273018494406416F;         // -log2(7.25/1.5)
constexpr float MXFP4_NEG_LOG2_CX = -2.8579809951275723F;              // -log2(7.25)
constexpr float MXFP4_CX_SCALE_SHIFT = 3.0F;                           // ceil(log2(7.25))，ceil(log2(7.25/1.5))
constexpr float MXFP4_CX_PSCALE_BIAS = 127.0F - MXFP4_CX_SCALE_SHIFT;  // E8M0 偏置减去 CX 缩放位移。
constexpr float MXFP4_NEG_LN_DELTA = -0.4054651081081644F;             // -ln(1.5)
constexpr float MXFP4_OCP_REFERENCE_EXPONENT_OFFSET = -2.0F;           // OCP FP4 参考值的二进制指数偏移。
// 输出归一化使用默认硬件除法，精度按既有门限验收。
constexpr DivSpecificMode MXFP4_OUTPUT_DIV = {MaskMergeMode::ZEROING, false};

// 饱和就近舍入类型转换的通道放置配置，非激活通道清零。
constexpr CastTrait MXFP4_CAST_ZERO = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
constexpr CastTrait MXFP4_CAST_ONE = {RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};

constexpr CastTrait MXFP4_CAST_TWO = {RegLayout::TWO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
constexpr CastTrait MXFP4_CAST_THREE = {RegLayout::THREE, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};

// 写入偶数 BF16 通道，同时保留首次转换已写入的奇数通道。
constexpr CastTrait DN_MERGE_EVEN = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::MERGING, RoundMode::CAST_ROUND};

struct SoftmaxFp32Mxfp4Params {
    uint32_t validRows;    // 本 AIV 的有效 Q 行数；DN 完整可见的 1–4 行块可按 KV 向量化。
    uint32_t validN;       // 当前 score 子块的有效 KV 数。
    uint32_t s2Offset;     // 当前子块在整个 task 中的 KV 偏移。
    uint64_t qGs1Start;    // 当前 AIV 第一行在当前 batch 的合轴位置。
    uint32_t qGroupSize;   // DN 为 1，ND 为实际 G。
    uint64_t kvStart;      // 当前子块在当前 batch 中的 KV 起点。
    int64_t causalOffset;  // 右下 causal 偏移：KV 长度减 Q 长度，允许负值。
    bool compactDnScore;
    float scoreScale;  // attention scale，只应用一次。
};

// 功能：在 DN 布局（Q64 步长）下，对全部 64 个查询行连续加载 4 个相邻 KV 列并归约最大值。
// 输入：src 为当前 KV 列起始 UB 地址（按值步进更新）；all 为全激活掩码。
// 输出：src 前进 4 * VEC1_ROWS 个 float；maximum 原地更新为逐行最大值。
__simd_callee__ inline void MaxDnFour(__ubuf__ float*& src, RegTensor<float>& maximum, MaskReg& all)
{
    RegTensor<float> x0, x1, x2, x3;
    LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(x0, src, VEC1_ROWS);
    LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(x1, src, VEC1_ROWS);
    LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(x2, src, VEC1_ROWS);
    LoadAlign<float, PostLiteral::POST_MODE_UPDATE>(x3, src, VEC1_ROWS);
    Max(x0, x0, x1, all);
    Max(x2, x2, x3, all);
    Max(x0, x0, x2, all);
    Max(maximum, maximum, x0, all);
}

// 功能：在 DN 全可见路径下，一次解交织读取相邻 2 列 score，完成缩放、exp(x - ref) 与 MXFP4 打包写回。
// 输入：src 为当前偶/奇 KV 列起始 UB 地址；evenRef/oddRef 为偶/奇通道对数参考值；
//       scale 为 attention 缩放系数（ScorePreScaled 为 true 时跳过乘法）；all/halves 为全激活与半宽掩码。
// 输出：src 与 dst 按步进更新；dst 写出 2 列打包后的 FP4 概率字节。
template <bool ScorePreScaled>
__simd_callee__ inline void QuantizeDnPair(__ubuf__ float*& src, __ubuf__ int8_t*& dst, RegTensor<float>& evenRef,
                                           RegTensor<float>& oddRef, float scale, MaskReg& all, MaskReg& halves)
{
    RegTensor<float> even, odd;
    RegTensor<bfloat16_t> lo;
    RegTensor<float4_e2m1x2_t> prob;
    LoadAlign<float, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B32>(even, odd, src,
                                                                               DN_COLUMNS_PER_PAIR * VEC1_ROWS);
    if constexpr (!ScorePreScaled) {
        Muls(even, even, scale, all);
        Muls(odd, odd, scale, all);
    }
    AscendC::Reg::ExpSub(even, even, evenRef, all);
    AscendC::Reg::ExpSub(odd, odd, oddRef, all);
    // 将解交织读取的数据重新配对打包为连续 FP4 输出。
    Cast<bfloat16_t, float, MXFP4_CAST_ONE>(lo, odd, all);
    Cast<bfloat16_t, float, DN_MERGE_EVEN>(lo, even, all);
    Cast<float4_e2m1x2_t, bfloat16_t, MXFP4_CAST_ZERO>(prob, lo, halves);
    StoreAlign<int8_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK4_B32>(
        dst, reinterpret_cast<RegTensor<int8_t>&>(prob), VEC1_ROWS, all);
}

// 功能：根据量化模式（OCP / CX / CX_DELTA）将分组最大 score 换算为以 2 为底的整数分组指数。
// 输入：exponent 为分组最大原始 score（或已缩放 score）；scale 为缩放系数；all 为全激活掩码。
// 输出：exponent 原地更新为分组二进制指数。
template <QuantSchema QUANT_SCHEMA, bool ScorePreScaled>
__simd_callee__ inline void GetDnGroupExponent(RegTensor<float>& exponent, float scale, MaskReg& all)
{
    if constexpr (!ScorePreScaled) {
        Muls(exponent, exponent, scale, all);
    }
    Muls(exponent, exponent, MXFP4_INV_LN2, all);
    if constexpr (QUANT_SCHEMA == QuantSchema::OCP_QUANT) {
        Truncate<float, RoundMode::CAST_FLOOR>(exponent, exponent, all);
    } else {
        constexpr float offset =
            QUANT_SCHEMA == QuantSchema::CX_DELTA_QUANT ? MXFP4_NEG_LOG2_CX_DELTA : MXFP4_NEG_LOG2_CX;
        Adds(exponent, exponent, offset, all);
        Truncate<float, RoundMode::CAST_CEIL>(exponent, exponent, all);
    }
}

// 功能：将分组二进制指数转换为自然对数域的 ExpSub 参考值，并解交织为偶/奇通道寄存器。
// 输入：exponent 为分组二进制指数；all 为全激活掩码。
// 输出：exponent 原地转为自然对数参考值；even/odd 输出供相邻两列解交织计算使用的参考值。
template <QuantSchema QUANT_SCHEMA>
__simd_callee__ inline void GetDnReferences(RegTensor<float>& exponent, RegTensor<float>& even, RegTensor<float>& odd,
                                            MaskReg& all)
{
    if constexpr (QUANT_SCHEMA == QuantSchema::OCP_QUANT) {
        Adds(exponent, exponent, MXFP4_OCP_REFERENCE_EXPONENT_OFFSET, all);
    }
    Muls(exponent, exponent, MXFP4_LN2, all);
    if constexpr (QUANT_SCHEMA == QuantSchema::CX_DELTA_QUANT) {
        Adds(exponent, exponent, MXFP4_NEG_LN_DELTA, all);
    }
    DeInterleave(even, odd, exponent, exponent);
}

// 功能：计算单个 S32 分组的二进制指数、更新历史运行时最大值、落盘分组指数并准备偶/奇 ExpSub 参考值。
// 输入：exponent 为该组最大 score；history 为历史运行时最大指数；scale 为缩放系数；all 为全激活掩码。
// 输出：history 原地更新；groupExp 写入该组 64 行二进制指数；even/odd 输出偶/奇通道参考值。
template <QuantSchema QUANT_SCHEMA, bool ScorePreScaled>
__simd_callee__ inline void PrepareDnReferences(RegTensor<float>& exponent, RegTensor<float>& history,
                                                RegTensor<float>& even, RegTensor<float>& odd, __ubuf__ float* groupExp,
                                                float scale, MaskReg& all)
{
    GetDnGroupExponent<QUANT_SCHEMA, ScorePreScaled>(exponent, scale, all);
    Max(history, history, exponent, all);
    StoreAlign(groupExp, exponent, all);
    GetDnReferences<QUANT_SCHEMA>(exponent, even, odd, all);
}

// 功能：在分组参考值就绪后，按 KV 顺序将一个 S32 分组（32 列）的 score 量化为 FP4 概率流。
// 输入：scores 为该组 32 列 FP32 score 起始 UB 地址；evenRef/oddRef 为偶/奇参考值；
//       scale 为缩放系数；all/halves 为全激活与半宽掩码。
// 输出：probability 写出该组打包后的 FP4 概率数据。
template <bool ScorePreScaled>
__simd_callee__ inline void QuantizeDnS32(__ubuf__ float* scores, __ubuf__ int8_t* probability,
                                          RegTensor<float>& evenRef, RegTensor<float>& oddRef, float scale,
                                          MaskReg& all, MaskReg& halves)
{
    for (uint16_t step = 0; step < QUANT_GROUP_SIZE / DN_REDUCE_COLUMNS_PER_STEP; ++step) {
        QuantizeDnPair<ScorePreScaled>(scores, probability, evenRef, oddRef, scale, all, halves);
        QuantizeDnPair<ScorePreScaled>(scores, probability, evenRef, oddRef, scale, all, halves);
    }
}

// 功能：DN 全可见整块（S64 或 S128，按固定 Q64 步长存储）的流水化 Softmax 与 MXFP4 量化 VF 核函数。
// 输入：scores 为当前子块 FP32 score（Q64 步长）；running 为历史运行时最大指数；scale 为缩放系数。
// 输出：p 写入量化打包后的 FP4 概率；exponents 写入各 S32 分组二进制指数；running 更新为最新运行时最大值。
template <uint32_t ChunkN, QuantSchema QUANT_SCHEMA, bool ScorePreScaled>
__simd_vf__ inline void SoftmaxDnPipelineVf(__ubuf__ uint8_t* p, __ubuf__ float* exponents, __ubuf__ float* running,
                                            __ubuf__ float* scores, float scale)
{
    static_assert((ChunkN == DN_HALF_CHUNK_N || ChunkN == DN_FULL_CHUNK_N) && QUANT_GROUP_SIZE == 32 && VEC1_ROWS == 64,
                  "DN pipeline expects two or four S32 groups at Q64 stride");
    static_assert(QUANT_SCHEMA == QuantSchema::OCP_QUANT || QUANT_SCHEMA == QuantSchema::CX_QUANT ||
                      QUANT_SCHEMA == QuantSchema::CX_DELTA_QUANT,
                  "Unsupported DN quantization schema");
    constexpr uint32_t scoreGroupElements = QUANT_GROUP_SIZE * VEC1_ROWS;
    constexpr uint32_t probabilityGroupBytes = scoreGroupElements / BaseApi::MXFP4_VALUES_PER_BYTE;
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    MaskReg halves = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<float> history, max0, max1, max2, max3;
    RegTensor<float> even0, odd0, even1, odd1, even2, odd2, even3, odd3;
    LoadAlign(history, running);
    auto* src0 = scores;
    auto* src1 = scores + scoreGroupElements;
    auto* src2 = scores + 2 * scoreGroupElements;
    auto* src3 = scores + 3 * scoreGroupElements;
    Duplicate(max0, INVALID_GROUP_EXPONENT);
    Duplicate(max1, INVALID_GROUP_EXPONENT);
    if constexpr (ChunkN == DN_FULL_CHUNK_N) {
        Duplicate(max2, INVALID_GROUP_EXPONENT);
        Duplicate(max3, INVALID_GROUP_EXPONENT);
    }
    // 每个累加器在同一组 64 个 Q 行上归约一个分组。
    for (uint16_t step = 0; step < QUANT_GROUP_SIZE / DN_REDUCE_COLUMNS_PER_STEP; ++step) {
        MaxDnFour(src0, max0, all);
        MaxDnFour(src1, max1, all);
        if constexpr (ChunkN == DN_FULL_CHUNK_N) {
            MaxDnFour(src2, max2, all);
            MaxDnFour(src3, max3, all);
        }
    }
    PrepareDnReferences<QUANT_SCHEMA, ScorePreScaled>(max0, history, even0, odd0, exponents, scale, all);
    PrepareDnReferences<QUANT_SCHEMA, ScorePreScaled>(max1, history, even1, odd1, exponents + VEC1_ROWS, scale, all);
    if constexpr (ChunkN == DN_FULL_CHUNK_N) {
        PrepareDnReferences<QUANT_SCHEMA, ScorePreScaled>(max2, history, even2, odd2, exponents + 2 * VEC1_ROWS, scale,
                                                          all);
        PrepareDnReferences<QUANT_SCHEMA, ScorePreScaled>(max3, history, even3, odd3, exponents + 3 * VEC1_ROWS, scale,
                                                          all);
    }
    auto* probability = reinterpret_cast<__ubuf__ int8_t*>(p);
    QuantizeDnS32<ScorePreScaled>(scores, probability, even0, odd0, scale, all, halves);
    QuantizeDnS32<ScorePreScaled>(scores + scoreGroupElements, probability + probabilityGroupBytes, even1, odd1, scale,
                                  all, halves);
    if constexpr (ChunkN == DN_FULL_CHUNK_N) {
        QuantizeDnS32<ScorePreScaled>(scores + 2 * scoreGroupElements, probability + 2 * probabilityGroupBytes, even2,
                                      odd2, scale, all, halves);
        QuantizeDnS32<ScorePreScaled>(scores + 3 * scoreGroupElements, probability + 3 * probabilityGroupBytes, even3,
                                      odd3, scale, all, halves);
    }
    StoreAlign(running, history, all);
}

// 功能：将带掩码/尾块场景下的分组指数写回 UB；未预填充的全块路径会显式为无效行写入哨兵值。
// 输入：exponent 为有效行计算得到的分组指数；invalid 为无效哨兵寄存器；valid/allRows 为有效行与全行掩码。
// 输出：destination 写入 64 行分组指数。
template <uint32_t TaskN, bool HasMask>
__simd_callee__ inline void StoreDnGroupExponent(__ubuf__ float* destination, RegTensor<float>& exponent,
                                                 RegTensor<float>& invalid, MaskReg& valid, MaskReg& allRows)
{
    if constexpr (TaskN == DN_FULL_CHUNK_N && !HasMask) {
        // Full tasks skip the buffer fill, so explicitly write the invalid sentinel as well.
        RegTensor<float> storedExponent;
        Select(storedExponent, exponent, invalid, valid);
        StoreAlign(destination, storedExponent, allRows);
    } else {
        StoreAlign(destination, exponent, valid);
    }
}

// 功能：针对 DN 紧凑小 Q 布局，在单个 FP32 寄存器内对同一组 32 个 key 的两行 Q 做最大值归约、指数计算与 FP4 打包。
// 输入：scores 低/高半区分别存放两行 Q 的 32 个 score（单行时高半区屏蔽）；scoreScale 为缩放系数；
//       upperLanes/exponentLanes 为高半区与指数收集索引；active/lower/upper 为有效、低半区、高半区掩码。
// 输出：rowExponents 输出两行的分组二进制指数；pairBytes 低半区每个 key 输出 1 字节双行打包 FP4 概率。
template <QuantSchema QUANT_SCHEMA, bool ScorePreScaled>
__simd_callee__ inline void QuantizeDnRowPair(RegTensor<float>& scores, float scoreScale,
                                              RegTensor<uint32_t>& upperLanes, RegTensor<uint32_t>& exponentLanes,
                                              MaskReg& active, MaskReg& lower, MaskReg& upper,
                                              RegTensor<float>& rowExponents, RegTensor<uint32_t>& pairBytes)
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    MaskReg allHalf = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<float> loMax, hiMax, exponent;
    Reduce<ReduceType::MAX, float, float>(loMax, scores, lower);
    Reduce<ReduceType::MAX, float, float>(hiMax, scores, upper);
    Duplicate(loMax, loMax, all);
    Duplicate(hiMax, hiMax, all);
    Select(exponent, loMax, hiMax, lower);
    if constexpr (!ScorePreScaled) {
        Muls(exponent, exponent, scoreScale, active);
    }
    Muls(exponent, exponent, MXFP4_INV_LN2, active);
    if constexpr (QUANT_SCHEMA != QuantSchema::OCP_QUANT) {
        Adds(exponent, exponent,
             QUANT_SCHEMA == QuantSchema::CX_DELTA_QUANT ? MXFP4_NEG_LOG2_CX_DELTA : MXFP4_NEG_LOG2_CX, active);
        Truncate<float, RoundMode::CAST_CEIL>(exponent, exponent, active);
    } else {
        Truncate<float, RoundMode::CAST_FLOOR>(exponent, exponent, active);
    }
    Gather(rowExponents, exponent, exponentLanes);
    if constexpr (QUANT_SCHEMA != QuantSchema::OCP_QUANT) {
        Muls(exponent, exponent, MXFP4_LN2, active);
        if constexpr (QUANT_SCHEMA == QuantSchema::CX_DELTA_QUANT) {
            Adds(exponent, exponent, MXFP4_NEG_LN_DELTA, active);
        }
    } else {
        Adds(exponent, exponent, MXFP4_OCP_REFERENCE_EXPONENT_OFFSET, active);
        Muls(exponent, exponent, MXFP4_LN2, active);
    }
    if constexpr (!ScorePreScaled) {
        Muls(scores, scores, scoreScale, active);
    }
    AscendC::Reg::ExpSub(scores, scores, exponent, active);
    RegTensor<bfloat16_t> bf;
    RegTensor<float4_e2m1x2_t> fp4;
    Cast<bfloat16_t, float, MXFP4_CAST_ZERO>(bf, scores, active);
    Cast<float4_e2m1x2_t, bfloat16_t, MXFP4_CAST_ZERO>(fp4, bf, allHalf);
    auto& nibbles = reinterpret_cast<RegTensor<uint32_t>&>(fp4);
    RegTensor<uint32_t> highNibble;
    Gather(highNibble, nibbles, upperLanes);
    ShiftLefts(highNibble, highNibble, FP4_NIBBLE_BITS, lower);
    Or(pairBytes, nibbles, highNibble, lower);
}

// 功能：DN 紧凑小 Q（每 AIV 1–4 个有效行、Q16 步长、全可见）的沿 KV 向量化 Softmax 与 MXFP4 量化 VF 核函数。
// 输入：scoreUb 为 Q16 步长紧凑 score；globalMaxUb 为历史运行时最大指数；scoreScale 为缩放系数；
//       validRows 为当前 AIV 有效 Q 行数（1–4）；模板参数 SecondPair 指示是否存在第 3–4 行。
// 输出：packedPUb 写入打包 FP4 概率；groupMaxUb 写入各 S32 分组指数；globalMaxUb 更新为最新运行时最大值。
template <uint32_t ChunkN, QuantSchema QUANT_SCHEMA, bool ScorePreScaled, bool SecondPair>
__simd_vf__ inline void SoftmaxDnSmallRowsVf(__ubuf__ uint8_t* packedPUb, __ubuf__ float* groupMaxUb,
                                             __ubuf__ float* globalMaxUb, __ubuf__ float* scoreUb, float scoreScale,
                                             uint32_t validRows)
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    uint32_t half = QUANT_GROUP_SIZE, pairRows = DN_SMALL_ROW_PAIR_ROWS, rowCount = validRows;
    MaskReg lower = UpdateMask<float>(half), upper;
    MaskNot(upper, lower, all);
    MaskReg firstTwo = UpdateMask<float>(pairRows);
    MaskReg liveRows = UpdateMask<float>(rowCount);
    uint32_t firstCount = validRows == 1 ? QUANT_GROUP_SIZE : DN_SMALL_ROW_PAIR_ROWS * QUANT_GROUP_SIZE;
    uint32_t secondCount =
        validRows == BaseApi::DN_COMPACT_ROWS_PER_AIV ? DN_SMALL_ROW_PAIR_ROWS * QUANT_GROUP_SIZE : QUANT_GROUP_SIZE;
    MaskReg active01 = UpdateMask<float>(firstCount);
    MaskReg active23 = UpdateMask<float>(secondCount);

    RegTensor<uint32_t> lanes, keys, row, scoreOffsets, upperLanes, exponentLanes, packedOffsets, bits;
    Arange(reinterpret_cast<RegTensor<int32_t>&>(lanes), 0);
    Duplicate(bits, static_cast<uint32_t>(QUANT_GROUP_SIZE - 1));
    And(keys, lanes, bits, all);
    ShiftRights(row, lanes, QUANT_GROUP_LANE_SHIFT, all);
    // 将 32 个 key 上的两行直接收集到寄存器的低半区与高半区。
    Muls(scoreOffsets, keys, BaseApi::DN_COMPACT_SCORE_STRIDE, all);
    Add(scoreOffsets, scoreOffsets, row, all);
    Adds(upperLanes, keys, static_cast<uint32_t>(QUANT_GROUP_SIZE), all);
    Duplicate(bits, static_cast<uint32_t>(1));
    And(exponentLanes, lanes, bits, all);
    ShiftLefts(exponentLanes, exponentLanes, QUANT_GROUP_LANE_SHIFT, all);  // 通道偏移 0,32,0,32
    Muls(packedOffsets, keys, DN_PACKED_WORD_STRIDE, all);

    RegTensor<float> runningMax;
    LoadAlign(runningMax, globalMaxUb);
    for (uint16_t group = 0; group < ChunkN / QUANT_GROUP_SIZE; ++group) {
        const uint32_t firstKey = group * QUANT_GROUP_SIZE;
        __ubuf__ float* groupScores = scoreUb + firstKey * BaseApi::DN_COMPACT_SCORE_STRIDE;
        RegTensor<float> scores01;
        Gather(scores01, groupScores, scoreOffsets, active01);
        RegTensor<uint32_t> packed;
        RegTensor<float> exponents;
        QuantizeDnRowPair<QUANT_SCHEMA, ScorePreScaled>(scores01, scoreScale, upperLanes, exponentLanes, active01,
                                                        lower, upper, exponents, packed);
        if constexpr (SecondPair) {
            RegTensor<float> scores23;
            Gather(scores23, groupScores + DN_SMALL_ROW_PAIR_ROWS, scoreOffsets, active23);
            RegTensor<uint32_t> secondByte;
            RegTensor<float> secondExponents;
            QuantizeDnRowPair<QUANT_SCHEMA, ScorePreScaled>(scores23, scoreScale, upperLanes, exponentLanes, active23,
                                                            lower, upper, secondExponents, secondByte);
            Select(exponents, exponents, secondExponents, firstTwo);
            ShiftLefts(secondByte, secondByte, PACKED_BYTE_BITS, lower);
            Or(packed, packed, secondByte, lower);
        }
        StoreAlign(groupMaxUb + group * VEC1_ROWS, exponents, liveRows);
        Max(runningMax, runningMax, exponents, liveRows);
        Scatter(reinterpret_cast<__ubuf__ uint32_t*>(packedPUb) + firstKey * DN_PACKED_WORD_STRIDE, packed,
                packedOffsets, lower);
    }
    StoreAlign(globalMaxUb, runningMax, liveRows);
}

// 功能：带掩码/尾块的 DN 路径下，筛选有效分组、计算分组指数、更新历史最大值并生成偶/奇通道参考值与有效掩码。
// 输入：exponent 为分组最大 score；history 为历史最大指数；scale 为缩放系数；invalid 为无效哨兵值；all 为全激活掩码。
// 输出：history 与 groupExp 更新；even/odd 输出偶/奇参考值；evenValid/oddValid 输出偶/奇有效通道掩码。
template <uint32_t TaskN, bool HasMask, QuantSchema QUANT_SCHEMA, bool ScorePreScaled>
__simd_callee__ inline void PrepareDnMaskedReferences(RegTensor<float>& exponent, RegTensor<float>& history,
                                                      RegTensor<float>& even, RegTensor<float>& odd, MaskReg& evenValid,
                                                      MaskReg& oddValid, __ubuf__ float* groupExp, float scale,
                                                      RegTensor<float>& invalid, MaskReg& all)
{
    MaskReg groupHasValid;
    Compares<float, CMPMODE::GT>(groupHasValid, exponent, INVALID_GROUP_EXPONENT, all);
    GetDnGroupExponent<QUANT_SCHEMA, ScorePreScaled>(exponent, scale, all);
    Max<float, MaskMergeMode::MERGING>(history, history, exponent, groupHasValid);
    StoreDnGroupExponent<TaskN, HasMask>(groupExp, exponent, invalid, groupHasValid, all);
    GetDnReferences<QUANT_SCHEMA>(exponent, even, odd, all);
    MaskDeInterleave<float>(evenValid, oddValid, groupHasValid, groupHasValid);
}

// 功能：带掩码/尾块的 DN 路径下，按有效通道掩码对相邻 2 列 score 执行缩放、ExpSub 与 FP4 打包写回（无效通道清零）。
// 输入：scores 为偶/奇列起始地址；evenRef/oddRef 为参考值；scale 为缩放系数；
//       evenValid/oddValid 为偶/奇有效掩码；all/halves 为全激活与半宽掩码。
// 输出：scores 与 probability 按步进更新；probability 写出 2 列打包 FP4 概率字节。
template <bool ScorePreScaled>
__simd_callee__ inline void QuantizeDnMaskedPair(__ubuf__ float*& scores, __ubuf__ int8_t*& probability,
                                                 RegTensor<float>& evenRef, RegTensor<float>& oddRef, float scale,
                                                 MaskReg& evenValid, MaskReg& oddValid, MaskReg& all, MaskReg& halves)
{
    RegTensor<float> even, odd;
    RegTensor<bfloat16_t> pair;
    RegTensor<float4_e2m1x2_t> quantized;
    LoadAlign<float, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B32>(even, odd, scores,
                                                                               DN_COLUMNS_PER_PAIR * VEC1_ROWS);
    if constexpr (!ScorePreScaled) {
        Muls(even, even, scale, evenValid);
        Muls(odd, odd, scale, oddValid);
    }
    AscendC::Reg::ExpSub(even, even, evenRef, evenValid);
    AscendC::Reg::ExpSub(odd, odd, oddRef, oddValid);
    // 首次转换会同时清零非激活奇数通道与预留给合并的偶数通道。
    Cast<bfloat16_t, float, MXFP4_CAST_ONE>(pair, odd, oddValid);
    Cast<bfloat16_t, float, DN_MERGE_EVEN>(pair, even, evenValid);
    Cast<float4_e2m1x2_t, bfloat16_t, MXFP4_CAST_ZERO>(quantized, pair, halves);
    StoreAlign<int8_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK4_B32>(
        probability, reinterpret_cast<RegTensor<int8_t>&>(quantized), VEC1_ROWS, all);
}

// 功能：带掩码/尾块的 DN 路径下，完成单个 S32 分组的参考值准备、历史最大值更新及 32 列概率量化。
// 输入：scores 为该组 score 起始地址；exponent 为该组最大 score；history 为历史最大指数；
//       scale 为缩放系数；invalid 为无效哨兵值；all/halves 为全激活与半宽掩码。
// 输出：probability 写出该组 FP4 概率；groupExp 写入分组指数；history 原地更新。
template <uint32_t TaskN, bool HasMask, QuantSchema QUANT_SCHEMA, bool ScorePreScaled>
__simd_callee__ inline void QuantizeDnMaskedS32(__ubuf__ float* scores, __ubuf__ int8_t* probability,
                                                __ubuf__ float* groupExp, RegTensor<float>& exponent,
                                                RegTensor<float>& history, float scale, RegTensor<float>& invalid,
                                                MaskReg& all, MaskReg& halves)
{
    RegTensor<float> evenRef, oddRef;
    MaskReg evenValid, oddValid;
    PrepareDnMaskedReferences<TaskN, HasMask, QUANT_SCHEMA, ScorePreScaled>(
        exponent, history, evenRef, oddRef, evenValid, oddValid, groupExp, scale, invalid, all);
    for (uint16_t step = 0; step < QUANT_GROUP_SIZE / DN_REDUCE_COLUMNS_PER_STEP; ++step) {
        QuantizeDnMaskedPair<ScorePreScaled>(scores, probability, evenRef, oddRef, scale, evenValid, oddValid, all,
                                             halves);
        QuantizeDnMaskedPair<ScorePreScaled>(scores, probability, evenRef, oddRef, scale, evenValid, oddValid, all,
                                             halves);
    }
}

// 功能：对 DN 布局中的单列 KV（64 行）施加因果掩码，将不可见位置的 score 原地替换为无效哨兵值，并递增列索引。
// 输入：scores 为当前 KV 列 UB 地址；lastVisible 为各行最大可见相对列号；key 为当前相对列号；
//       invalid 为无效哨兵值；all 为全激活掩码。
// 输出：scores 原地写回掩码后的列数据；key 原地加 1。
__simd_callee__ inline void MaskDnScoreColumn(__ubuf__ float* scores, RegTensor<float>& lastVisible,
                                              RegTensor<float>& key, RegTensor<float>& invalid, MaskReg& all)
{
    MaskReg visible;
    RegTensor<float> column;
    LoadAlign(column, scores);
    Compare<float, CMPMODE::GE>(visible, lastVisible, key, all);
    Adds(key, key, 1.0F, all);
    Select(column, column, invalid, visible);
    StoreAlign(scores, column, all);
}

// 功能：DN 带因果掩码或非整块尾部场景（Q64 步长）的 Softmax 与 MXFP4 量化 VF 核函数。
// 输入：scoreUb 为当前子块 score（会在原地上加因果掩码与尾列填充）；globalMaxUb 为历史最大指数；
//       scoreScale 为缩放系数；causalMaskLine 为第 0 行最大可见相对列号；validKvTokens 为当前子块有效 KV 数。
// 输出：packedPUb 写入子块相对位置的打包 FP4 概率；groupMaxUb 写入分组指数；globalMaxUb 更新为最新运行时最大值。
template <uint32_t ChunkN, uint32_t TaskN, bool HasMask, QuantSchema QUANT_SCHEMA, bool ResetGroupMax,
          bool ScorePreScaled>
__simd_vf__ inline void SoftmaxQuantizeDnChunkFp32Vf(__ubuf__ uint8_t* packedPUb, __ubuf__ float* groupMaxUb,
                                                     __ubuf__ float* globalMaxUb, __ubuf__ float* scoreUb,
                                                     float scoreScale, int32_t causalMaskLine, uint32_t validKvTokens)
{
    static_assert(
        (ChunkN == DN_HALF_CHUNK_N || ChunkN == DN_FULL_CHUNK_N) && (TaskN == DN_FULL_CHUNK_N || TaskN == WIDE_TASK_N),
        "DN VF requires S64 or S128 chunks in S128 or S256 tasks");
    constexpr uint32_t scoreGroupElements = QUANT_GROUP_SIZE * VEC1_ROWS;
    constexpr uint32_t probabilityGroupBytes = scoreGroupElements / BaseApi::MXFP4_VALUES_PER_BYTE;
    const uint32_t groupCount = (validKvTokens + QUANT_GROUP_SIZE - 1) / QUANT_GROUP_SIZE;
    const uint32_t paddedKeys = groupCount * QUANT_GROUP_SIZE;
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    MaskReg halves = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<float> invalid, history, max0, max1, max2, max3;
    Duplicate(invalid, INVALID_GROUP_EXPONENT);
    if constexpr (HasMask) {
        // 对第 0 行可见的前缀列已经具有正确 score。
        uint32_t keyIndex = static_cast<uint32_t>(causalMaskLine < 0 ? 0 : causalMaskLine + 1);
        RegTensor<float> lastVisible, key;
        Arange(lastVisible, static_cast<float>(causalMaskLine));
        Duplicate(key, static_cast<float>(keyIndex));
        for (; keyIndex + DN_REDUCE_COLUMNS_PER_STEP <= validKvTokens; keyIndex += DN_REDUCE_COLUMNS_PER_STEP) {
            auto* column = scoreUb + keyIndex * VEC1_ROWS;
            MaskDnScoreColumn(column, lastVisible, key, invalid, all);
            MaskDnScoreColumn(column + VEC1_ROWS, lastVisible, key, invalid, all);
            MaskDnScoreColumn(column + 2 * VEC1_ROWS, lastVisible, key, invalid, all);
            MaskDnScoreColumn(column + 3 * VEC1_ROWS, lastVisible, key, invalid, all);
        }
        for (; keyIndex < validKvTokens; ++keyIndex) {
            MaskDnScoreColumn(scoreUb + keyIndex * VEC1_ROWS, lastVisible, key, invalid, all);
        }
    }
    for (uint32_t key = validKvTokens; key < paddedKeys; ++key) {
        StoreAlign(scoreUb + key * VEC1_ROWS, invalid, all);
    }
    LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();

    if constexpr (ResetGroupMax) {
        Duplicate(history, INVALID_GROUP_EXPONENT);
    } else {
        LoadAlign(history, globalMaxUb);
    }
    auto* src0 = scoreUb;
    auto* src1 = scoreUb + scoreGroupElements;
    auto* src2 = scoreUb + 2 * scoreGroupElements;
    auto* src3 = scoreUb + 3 * scoreGroupElements;
    Duplicate(max0, INVALID_GROUP_EXPONENT);
    Duplicate(max1, INVALID_GROUP_EXPONENT);
    if constexpr (ChunkN == DN_FULL_CHUNK_N) {
        Duplicate(max2, INVALID_GROUP_EXPONENT);
        Duplicate(max3, INVALID_GROUP_EXPONENT);
    }
    for (uint16_t step = 0; step < QUANT_GROUP_SIZE / DN_REDUCE_COLUMNS_PER_STEP; ++step) {
        MaxDnFour(src0, max0, all);
        if (groupCount > 1) {
            MaxDnFour(src1, max1, all);
        }
        if constexpr (ChunkN == DN_FULL_CHUNK_N) {
            if (groupCount > 2) {
                MaxDnFour(src2, max2, all);
            }
            if (groupCount > 3) {
                MaxDnFour(src3, max3, all);
            }
        }
    }
    auto* probability = reinterpret_cast<__ubuf__ int8_t*>(packedPUb);
    QuantizeDnMaskedS32<TaskN, HasMask, QUANT_SCHEMA, ScorePreScaled>(scoreUb, probability, groupMaxUb, max0, history,
                                                                      scoreScale, invalid, all, halves);
    if (groupCount > 1) {
        QuantizeDnMaskedS32<TaskN, HasMask, QUANT_SCHEMA, ScorePreScaled>(
            scoreUb + scoreGroupElements, probability + probabilityGroupBytes, groupMaxUb + VEC1_ROWS, max1, history,
            scoreScale, invalid, all, halves);
    }
    if constexpr (ChunkN == DN_FULL_CHUNK_N) {
        if (groupCount > 2) {
            QuantizeDnMaskedS32<TaskN, HasMask, QUANT_SCHEMA, ScorePreScaled>(
                scoreUb + 2 * scoreGroupElements, probability + 2 * probabilityGroupBytes, groupMaxUb + 2 * VEC1_ROWS,
                max2, history, scoreScale, invalid, all, halves);
        }
        if (groupCount > 3) {
            QuantizeDnMaskedS32<TaskN, HasMask, QUANT_SCHEMA, ScorePreScaled>(
                scoreUb + 3 * scoreGroupElements, probability + 3 * probabilityGroupBytes, groupMaxUb + 3 * VEC1_ROWS,
                max3, history, scoreScale, invalid, all, halves);
        }
    }
    // 即使尾块仅使用一个分组，S64 搬运仍会读取两个 scale 分组。
    if (groupCount % (DN_HALF_CHUNK_N / QUANT_GROUP_SIZE) != 0) {
        StoreAlign(groupMaxUb + groupCount * VEC1_ROWS, invalid, all);
    }
    StoreAlign(globalMaxUb, history, all);
}

// 功能：计算 ND 因果掩码下子块第 0 个 KV 在当前 AIV 中首次可见的相对查询行号（截断在相对计算后，避免长序列转 float
// 失真）。 输入：params 包含当前子块 kvStart、causalOffset、qGroupSize 与 qGs1Start。
// 输出：返回截断后的相对首可见行号（float）。
template <uint32_t ChunkN>
__aicore__ inline float GetCausalFirstVisibleRow(const SoftmaxFp32Mxfp4Params& params)
{
    int64_t firstRow = (static_cast<int64_t>(params.kvStart) - params.causalOffset) * params.qGroupSize -
                       static_cast<int64_t>(params.qGs1Start);
    const int64_t minimumRow = -static_cast<int64_t>(ChunkN) * params.qGroupSize;
    firstRow = firstRow < minimumRow ? minimumRow : firstRow;
    firstRow = firstRow > VEC1_ROWS ? VEC1_ROWS + 1 : firstRow;
    return static_cast<float>(firstRow);
}

// 功能：在 DN 布局（Q64 步长）下，将 UB 中 [validRows, 128] 的显式 uint8 掩码（非零为屏蔽）原地施加到
//       [validN, 64] FP32 score 上（被屏蔽位置写为 INVALID_GROUP_EXPONENT）。
__simd_vf__ inline void ApplyExplicitMaskDnVf(__ubuf__ float* scoreUb, __ubuf__ uint8_t* maskUb, uint32_t validRows,
                                              uint32_t validN)
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    uint32_t remainingN = validN;
    MaskReg kvLo = UpdateMask<float>(remainingN);
    MaskReg kvHi = UpdateMask<float>(remainingN);
    RegTensor<float> invalid;
    Duplicate(invalid, INVALID_GROUP_EXPONENT);
    RegTensor<uint32_t> keyOffsets;
    Arange(reinterpret_cast<RegTensor<int32_t>&>(keyOffsets), static_cast<int32_t>(0));
    ShiftLefts(keyOffsets, keyOffsets, static_cast<int16_t>(6), all);  // k * 64
    for (uint32_t row = 0; row < validRows; ++row) {
        RegTensor<uint32_t> maskBytes, rowOffsets;
        MaskReg maskedLo, maskedHi;
        Adds(rowOffsets, keyOffsets, row, all);
        LoadAlign<uint8_t, LoadDist::DIST_UNPACK4_B8>(reinterpret_cast<RegTensor<uint8_t>&>(maskBytes),
                                                      maskUb + row * BaseApi::ND_P_TILE_TOKENS);
        ShiftLefts(maskBytes, maskBytes, static_cast<int16_t>(24), all);
        Compares<uint32_t, CMPMODE::NE>(maskedLo, maskBytes, 0U, kvLo);
        Scatter(scoreUb, invalid, rowOffsets, maskedLo);
        if (validN > ND_SCORE_REGISTER_KEYS) {
            LoadAlign<uint8_t, LoadDist::DIST_UNPACK4_B8>(
                reinterpret_cast<RegTensor<uint8_t>&>(maskBytes),
                maskUb + row * BaseApi::ND_P_TILE_TOKENS + ND_SCORE_REGISTER_KEYS);
            ShiftLefts(maskBytes, maskBytes, static_cast<int16_t>(24), all);
            Compares<uint32_t, CMPMODE::NE>(maskedHi, maskBytes, 0U, kvHi);
            Scatter(scoreUb + ND_SCORE_REGISTER_KEYS * VEC1_ROWS, invalid, rowOffsets, maskedHi);
        }
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

// 功能：在 ND 布局（每行 S128）下，将 UB 中 [qCount, 128] 的显式 uint8 掩码（非零为屏蔽）原地施加到
//       [validRows, 128] FP32 score 上（并在未预缩放时同步乘 scoreScale，被屏蔽及 >=validN 位置写为
//       INVALID_GROUP_EXPONENT），随后复用既有 Full/Tail Softmax VF。
template <bool ScorePreScaled>
__simd_vf__ inline void ApplyExplicitMaskNdVf(__ubuf__ float* scores, __ubuf__ uint8_t* maskUb, uint32_t validRows,
                                              uint32_t validN, float scoreScale, uint32_t qGroupOffset,
                                              uint32_t qGroupSize)
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    uint32_t remainingN = validN;
    MaskReg kvLo = UpdateMask<float>(remainingN);
    MaskReg kvHi = UpdateMask<float>(remainingN);
    RegTensor<float> invalid, x, y;
    Duplicate(invalid, INVALID_GROUP_EXPONENT);
    for (uint32_t row = 0; row < validRows; ++row) {
        const uint32_t dq = (qGroupOffset + row) / qGroupSize;
        LoadAlign(x, scores + row * BaseApi::ND_P_TILE_TOKENS);
        LoadAlign(y, scores + row * BaseApi::ND_P_TILE_TOKENS + ND_SCORE_REGISTER_KEYS);
        if constexpr (!ScorePreScaled) {
            Muls(x, x, scoreScale, all);
            Muls(y, y, scoreScale, all);
        }
        RegTensor<uint32_t> maskBytesLo, maskBytesHi;
        MaskReg visibleLo, visibleHi;
        LoadAlign<uint8_t, LoadDist::DIST_UNPACK4_B8>(reinterpret_cast<RegTensor<uint8_t>&>(maskBytesLo),
                                                      maskUb + dq * BaseApi::ND_P_TILE_TOKENS);
        LoadAlign<uint8_t, LoadDist::DIST_UNPACK4_B8>(reinterpret_cast<RegTensor<uint8_t>&>(maskBytesHi),
                                                      maskUb + dq * BaseApi::ND_P_TILE_TOKENS + ND_SCORE_REGISTER_KEYS);
        ShiftLefts(maskBytesLo, maskBytesLo, static_cast<int16_t>(24), all);
        ShiftLefts(maskBytesHi, maskBytesHi, static_cast<int16_t>(24), all);
        Compares<uint32_t, CMPMODE::EQ>(visibleLo, maskBytesLo, 0U, kvLo);
        Compares<uint32_t, CMPMODE::EQ>(visibleHi, maskBytesHi, 0U, kvHi);
        Select(x, x, invalid, visibleLo);
        Select(y, y, invalid, visibleHi);
        StoreAlign(scores + row * BaseApi::ND_P_TILE_TOKENS, x, all);
        StoreAlign(scores + row * BaseApi::ND_P_TILE_TOKENS + ND_SCORE_REGISTER_KEYS, y, all);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

enum class NdVisibility { Full, Tail, Causal };

// 功能：生成 ND 布局下单个查询行在 64 个 KV 通道上的可见性掩码（Causal 模式结合因果条件与有效 KV 掩码，其余直接复用
// validKv）。 输入：validKv 为有效 KV 长度掩码；firstVisibleRow 为各 KV 通道首次可见的相对行号；row 为相对当前 AIV
// 的行号；all 为全激活掩码。 输出：visible 输出该行的最终可见通道掩码。
template <NdVisibility Visibility>
__simd_callee__ inline void NdRowMask(MaskReg& visible, MaskReg& validKv, RegTensor<float>& firstVisibleRow,
                                      uint32_t row, MaskReg& all)
{
    if constexpr (Visibility == NdVisibility::Causal) {
        RegTensor<int32_t> index;
        RegTensor<float> queryRow;
        Duplicate(index, static_cast<int32_t>(row));
        Cast<float, int32_t, MXFP4_CAST_ZERO>(queryRow, index, all);
        Compare<float, CMPMODE::GE>(visible, queryRow, firstVisibleRow, all);
        MaskAnd(visible, visible, validKv, all);
    } else {
        visible = validKv;
    }
}

// 功能：ND 布局下按最多 16 行一批（每行 S128 / 4 个 MX 分组）执行两遍 Softmax 与 MXFP4 量化打包的 VF 核函数。
// 输入：scores 为本批次行起始 score（每行 S128）；runningMax 为本批次行历史最大指数；scale 为缩放系数；
//       validRows 为本批次有效行数（<=16）；validN 为有效 KV 数；rowBase 为本批次首行相对 AIV 偏移；
//       firstRow/rowStep 为因果可见性线性阈值参数。
// 输出：packedP 写入打包 FP4 概率；exponents 写入各行 4 个分组指数；runningMax 更新为最新运行时最大值。
template <uint32_t TaskN, QuantSchema Schema, bool ScorePreScaled, NdVisibility Visibility>
__simd_vf__ inline void SoftmaxNdBatchedRowsVf(__ubuf__ uint8_t* packedP, __ubuf__ float* exponents,
                                               __ubuf__ float* runningMax, __ubuf__ float* scores, float scale,
                                               uint16_t validRows, uint32_t validN, uint32_t rowBase, float firstRow,
                                               float rowStep)
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    MaskReg allHalf = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg low = CreateMask<float, MaskPattern::VL32>(), high;
    MaskNot(high, low, all);
    MaskReg kvLo, kvHi, visibleLo, visibleHi;
    RegTensor<float> firstLo, firstHi, invalid;
    if constexpr (Visibility != NdVisibility::Full) {
        // UpdateMask 最多消耗 64 个 token，剩余部分留给高半区。
        kvLo = UpdateMask<float>(validN);
        kvHi = UpdateMask<float>(validN);
        Duplicate(invalid, INVALID_GROUP_EXPONENT);
    }
    if constexpr (Visibility == NdVisibility::Causal) {
        RegTensor<int32_t> keys;
        Arange(keys, static_cast<int32_t>(0));
        Cast<float, int32_t, MXFP4_CAST_ZERO>(firstLo, keys, all);
        Adds(firstHi, firstLo, static_cast<float>(ND_SCORE_REGISTER_KEYS), all);
        Muls(firstHi, firstHi, rowStep, all);
        Adds(firstHi, firstHi, firstRow, all);
        Muls(firstLo, firstLo, rowStep, all);
        Adds(firstLo, firstLo, firstRow, all);
    }
    RegTensor<float> x, y, m0, m1, m2, m3;
    // S256 的指数表存在步长间隔；将本批次每行 4 个最大值暂存于 P tile（每行 32 字节），待第二遍打包 P 时消费。
    __ubuf__ float* staging =
        TaskN == BaseApi::ND_P_TILE_TOKENS ? exponents : reinterpret_cast<__ubuf__ float*>(packedP);
    __ubuf__ float* dst = staging;
    UnalignReg store;
    for (uint16_t row = 0; row < validRows; ++row) {
        LoadAlign(x, scores + row * BaseApi::ND_P_TILE_TOKENS);
        LoadAlign(y, scores + row * BaseApi::ND_P_TILE_TOKENS + ND_SCORE_REGISTER_KEYS);
        if constexpr (!ScorePreScaled) {
            Muls(x, x, scale, all);
            Muls(y, y, scale, all);
        }
        if constexpr (Visibility != NdVisibility::Full) {
            NdRowMask<Visibility>(visibleLo, kvLo, firstLo, rowBase + row, all);
            NdRowMask<Visibility>(visibleHi, kvHi, firstHi, rowBase + row, all);
            Select(x, x, invalid, visibleLo);
            Select(y, y, invalid, visibleHi);
        }
        Reduce<ReduceType::MAX, float, float>(m0, x, low);
        Reduce<ReduceType::MAX, float, float>(m1, x, high);
        Reduce<ReduceType::MAX, float, float>(m2, y, low);
        Reduce<ReduceType::MAX, float, float>(m3, y, high);
        StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(dst, m0, store, 1);
        StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(dst, m1, store, 1);
        StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(dst, m2, store, 1);
        StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(dst, m3, store, 1);
    }
    StoreUnAlignPost<float, PostLiteral::POST_MODE_UPDATE>(dst, store, 0);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    RegTensor<float> maximum, exponent, reference;
    MaskReg valid;
    uint32_t groupCount = validRows * ND_GROUPS_PER_ROW;
    MaskReg groups = UpdateMask<float>(groupCount);
    LoadAlign(maximum, staging);
    Compares<float, CMPMODE::GT>(valid, maximum, INVALID_GROUP_EXPONENT, groups);
    Muls(exponent, maximum, MXFP4_INV_LN2, valid);
    if constexpr (Schema == QuantSchema::OCP_QUANT) {
        Truncate<float, RoundMode::CAST_FLOOR>(exponent, exponent, valid);
    } else {
        Adds(exponent, exponent, Schema == QuantSchema::CX_DELTA_QUANT ? MXFP4_NEG_LOG2_CX_DELTA : MXFP4_NEG_LOG2_CX,
             valid);
        Truncate<float, RoundMode::CAST_CEIL>(exponent, exponent, valid);
    }
    if constexpr (Visibility == NdVisibility::Full) {
        Duplicate(invalid, INVALID_GROUP_EXPONENT);
    }
    Select(exponent, exponent, invalid, valid);
    if constexpr (TaskN == BaseApi::ND_P_TILE_TOKENS) {
        StoreAlign(exponents, exponent, groups);
    } else {
        // 通道 4*r+g 按每行 8 分组的步长写出第 r 行的第 g 个分组。
        RegTensor<uint32_t> lane, offsets;
        Arange(reinterpret_cast<RegTensor<int32_t>&>(lane), static_cast<int32_t>(0));
        ShiftRights(offsets, lane, ND_GROUPS_PER_ROW_SHIFT, all);
        ShiftLefts(offsets, offsets, ND_GROUPS_PER_ROW_SHIFT, all);
        Add(offsets, offsets, lane, all);
        Scatter(exponents, exponent, offsets, groups);
    }
    if constexpr (Schema == QuantSchema::OCP_QUANT) {
        Adds(reference, exponent, MXFP4_OCP_REFERENCE_EXPONENT_OFFSET, valid);
        Muls(reference, reference, MXFP4_LN2, valid);
    } else {
        Muls(reference, exponent, MXFP4_LN2, valid);
        if constexpr (Schema == QuantSchema::CX_DELTA_QUANT) {
            Adds(reference, reference, MXFP4_NEG_LN_DELTA, valid);
        }
    }
    RegTensor<float> even, odd, pairs, byRow, history;
    DeInterleave(even, odd, exponent, exponent);
    Max(pairs, even, odd, all);
    DeInterleave(even, odd, pairs, pairs);
    Max(byRow, even, odd, all);
    uint32_t rowCount = validRows;
    MaskReg rows = UpdateMask<float>(rowCount);
    RegTensor<uint32_t> rowOffsets;
    Arange(reinterpret_cast<RegTensor<int32_t>&>(rowOffsets), static_cast<int32_t>(0));
    Gather(history, runningMax, rowOffsets, rows);
    Max<float, MaskMergeMode::MERGING>(history, history, byRow, rows);
    StoreAlign(runningMax, history, rows);

    RegTensor<uint32_t> indexLo, indexHi;
    Arange(reinterpret_cast<RegTensor<int32_t>&>(indexLo), static_cast<int32_t>(0));
    ShiftRights(indexLo, indexLo, QUANT_GROUP_LANE_SHIFT, all);
    Adds(indexHi, indexLo, ND_GROUPS_PER_SCORE_REGISTER, all);
    RegTensor<float> refs0, refs1, maxima0, maxima1;
    RegTensor<bfloat16_t> bf0, bf1, dense0, dense1;
    RegTensor<float4_e2m1x2_t> fp0, fp1;
    MaskReg active0, active1;
    for (uint16_t row = 0; row < validRows; ++row) {
        LoadAlign(x, scores + row * BaseApi::ND_P_TILE_TOKENS);
        LoadAlign(y, scores + row * BaseApi::ND_P_TILE_TOKENS + ND_SCORE_REGISTER_KEYS);
        if constexpr (!ScorePreScaled) {
            Muls(x, x, scale, all);
            Muls(y, y, scale, all);
        }
        Gather(refs0, reference, indexLo);
        Gather(refs1, reference, indexHi);
        Gather(maxima0, maximum, indexLo);
        Gather(maxima1, maximum, indexHi);
        Compares<float, CMPMODE::GT>(active0, maxima0, INVALID_GROUP_EXPONENT, all);
        Compares<float, CMPMODE::GT>(active1, maxima1, INVALID_GROUP_EXPONENT, all);
        if constexpr (Visibility != NdVisibility::Full) {
            NdRowMask<Visibility>(visibleLo, kvLo, firstLo, rowBase + row, all);
            NdRowMask<Visibility>(visibleHi, kvHi, firstHi, rowBase + row, all);
            MaskAnd(active0, active0, visibleLo, all);
            MaskAnd(active1, active1, visibleHi, all);
        }
        AscendC::Reg::ExpSub(x, x, refs0, active0);
        AscendC::Reg::ExpSub(y, y, refs1, active1);
        Cast<bfloat16_t, float, MXFP4_CAST_ZERO>(bf0, x, all);
        Cast<bfloat16_t, float, MXFP4_CAST_ZERO>(bf1, y, all);
        DeInterleave(dense0, bf0, bf0, bf0);
        DeInterleave(dense1, bf1, bf1, bf1);
        Cast<float4_e2m1x2_t, bfloat16_t, MXFP4_CAST_ZERO>(fp0, dense0, allHalf);
        Cast<float4_e2m1x2_t, bfloat16_t, MXFP4_CAST_ZERO>(fp1, dense1, allHalf);
        StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(
            reinterpret_cast<__ubuf__ int8_t*>(packedP + row * ND_PACKED_HALF_ROW_BYTES),
            reinterpret_cast<RegTensor<int8_t>&>(fp0), low);
        StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(
            reinterpret_cast<__ubuf__ int8_t*>(packedP + (VEC1_ROWS + row) * ND_PACKED_HALF_ROW_BYTES),
            reinterpret_cast<RegTensor<int8_t>&>(fp1), low);
        Adds(indexLo, indexLo, ND_GROUPS_PER_ROW, all);
        Adds(indexHi, indexHi, ND_GROUPS_PER_ROW, all);
    }
}

// 功能：DN 布局单子块 Softmax 与 MXFP4 量化调度入口，根据紧凑小 Q、因果掩码（含 S128 对角拆分为两个 S64）、
//       整块与尾块条件分发至对应 VF 核函数。
// 输入：score 为当前子块 score 缓冲；params 为子块维度、偏移、缩放及紧凑标志；aivFirstRowVisibleEnd 为当前 AIV 首行可见
// KV 结束位置。 输出：packedProbability、taskGroupExponent 与 runningGroupMaximum 按子块偏移原地更新。
template <uint32_t ChunkN, uint32_t TaskN, bool HasMask, QuantSchema QUANT_SCHEMA = QuantSchema::CX_DELTA_QUANT,
          bool ScorePreScaled = false>
__aicore__ inline void SoftmaxDnChunkFp32(const LocalTensor<uint8_t>& packedProbability,
                                          const LocalTensor<float>& taskGroupExponent,
                                          const LocalTensor<float>& runningGroupMaximum,
                                          const LocalTensor<float>& score, const SoftmaxFp32Mxfp4Params& params,
                                          int64_t aivFirstRowVisibleEnd)
{
    // 空子块无需处理 score 或概率。
    if (params.validN == 0) {
        return;
    }
    auto* chunkProbability = (__ubuf__ uint8_t*)packedProbability.GetPhyAddr() +
                             params.s2Offset * (VEC1_ROWS / BaseApi::MXFP4_VALUES_PER_BYTE);
    auto* chunkExponent =
        (__ubuf__ float*)taskGroupExponent.GetPhyAddr() + params.s2Offset / QUANT_GROUP_SIZE * VEC1_ROWS;
    auto* maximum = (__ubuf__ float*)runningGroupMaximum.GetPhyAddr();
    auto* scores = (__ubuf__ float*)score.GetPhyAddr();
    if (params.compactDnScore) {
        // Fixpipe 按 Q16 步长写出这些完全可见的小 Q 子块；该布局无 Q64 填充，可直接沿 KV 维度向量化。
        if (params.validRows <= DN_SMALL_ROW_PAIR_ROWS) {
            SoftmaxDnSmallRowsVf<ChunkN, QUANT_SCHEMA, ScorePreScaled, false>(
                chunkProbability, chunkExponent, maximum, scores, params.scoreScale, params.validRows);
        } else {
            SoftmaxDnSmallRowsVf<ChunkN, QUANT_SCHEMA, ScorePreScaled, true>(
                chunkProbability, chunkExponent, maximum, scores, params.scoreScale, params.validRows);
        }
        return;
    }

    if constexpr (HasMask) {
        const int64_t visible = aivFirstRowVisibleEnd - static_cast<int64_t>(params.kvStart);
        if (visible < params.validN) {
            // 带掩码任务已预先清零 P 并以无效哨兵值填充指数；第 r 行恰好可见相对位置 k < visible + r 的 key。
            if (visible + VEC1_ROWS - 1 <= 0) {
                return;
            }
            if (params.validN == DN_FULL_CHUNK_N) {
                if (visible >= DN_HALF_CHUNK_N) {
                    SoftmaxDnPipelineVf<DN_HALF_CHUNK_N, QUANT_SCHEMA, ScorePreScaled>(
                        chunkProbability, chunkExponent, maximum, scores, params.scoreScale);
                } else {
                    SoftmaxQuantizeDnChunkFp32Vf<DN_HALF_CHUNK_N, TaskN, true, QUANT_SCHEMA, false, ScorePreScaled>(
                        chunkProbability, chunkExponent, maximum, scores, params.scoreScale,
                        static_cast<int32_t>(visible - 1), DN_HALF_CHUNK_N);
                }
                if (visible + VEC1_ROWS - 1 > DN_HALF_CHUNK_N) {
                    // 第二次 VF 需读取第一次 VF 写回的运行时最大值。
                    PipeBarrier<PIPE_V>();
                    SoftmaxQuantizeDnChunkFp32Vf<DN_HALF_CHUNK_N, TaskN, true, QUANT_SCHEMA, false, ScorePreScaled>(
                        chunkProbability + DN_HALF_CHUNK_N * VEC1_ROWS / BaseApi::MXFP4_VALUES_PER_BYTE,
                        chunkExponent + DN_HALF_CHUNK_N / QUANT_GROUP_SIZE * VEC1_ROWS, maximum,
                        scores + DN_HALF_CHUNK_N * VEC1_ROWS, params.scoreScale,
                        static_cast<int32_t>(visible - DN_HALF_CHUNK_N - 1), DN_HALF_CHUNK_N);
                }
                return;
            }
            SoftmaxQuantizeDnChunkFp32Vf<ChunkN, TaskN, true, QUANT_SCHEMA, false, ScorePreScaled>(
                chunkProbability, chunkExponent, maximum, scores, params.scoreScale, static_cast<int32_t>(visible - 1),
                params.validN);
            return;
        }
    }
    if (params.validN == ChunkN) {
        SoftmaxDnPipelineVf<ChunkN, QUANT_SCHEMA, ScorePreScaled>(chunkProbability, chunkExponent, maximum, scores,
                                                                  params.scoreScale);
        return;
    }
    SoftmaxQuantizeDnChunkFp32Vf<ChunkN, TaskN, false, QUANT_SCHEMA, false, ScorePreScaled>(
        chunkProbability, chunkExponent, maximum, scores, params.scoreScale, 0, params.validN);
}

// 功能：DN 布局下对已由外部搬入 UB 的显式掩码（[validRows, 128]，非零屏蔽）执行 Softmax 与 MXFP4 量化。
template <uint32_t ChunkN, uint32_t TaskN, QuantSchema QUANT_SCHEMA = QuantSchema::CX_DELTA_QUANT,
          bool ScorePreScaled = false>
__aicore__ inline void SoftmaxDnChunkExplicitMaskFp32(const LocalTensor<uint8_t>& packedProbability,
                                                      const LocalTensor<float>& taskGroupExponent,
                                                      const LocalTensor<float>& runningGroupMaximum,
                                                      const LocalTensor<float>& score,
                                                      const LocalTensor<uint8_t>& maskUb,
                                                      const SoftmaxFp32Mxfp4Params& params)
{
    if (params.validN == 0) {
        return;
    }
    auto* chunkProbability = (__ubuf__ uint8_t*)packedProbability.GetPhyAddr() +
                             params.s2Offset * (VEC1_ROWS / BaseApi::MXFP4_VALUES_PER_BYTE);
    auto* chunkExponent =
        (__ubuf__ float*)taskGroupExponent.GetPhyAddr() + params.s2Offset / QUANT_GROUP_SIZE * VEC1_ROWS;
    auto* maximum = (__ubuf__ float*)runningGroupMaximum.GetPhyAddr();
    auto* scores = (__ubuf__ float*)score.GetPhyAddr();
    auto* maskPtr = (__ubuf__ uint8_t*)maskUb.GetPhyAddr();
    ApplyExplicitMaskDnVf(scores, maskPtr, params.validRows, params.validN);
    PipeBarrier<PIPE_V>();
    SoftmaxQuantizeDnChunkFp32Vf<ChunkN, TaskN, false, QUANT_SCHEMA, false, ScorePreScaled>(
        chunkProbability, chunkExponent, maximum, scores, params.scoreScale, 0, params.validN);
}

// 功能：ND 布局按 Q16 批次切分并循环调用 SoftmaxNdBatchedRowsVf，处理整个 S128 子块的所有有效查询行。
// 输入：score 为当前子块 score 缓冲；params 为子块维度、偏移与掩码参数；模板参数 Visibility 指定
// Full/Tail/Causal 模式。 输出：packedProbability、taskGroupExponent 与 runningGroupMaximum 原地更新。
template <uint32_t ChunkN, uint32_t TaskN, QuantSchema Schema, bool ScorePreScaled, NdVisibility Visibility>
__aicore__ inline void RunNdBatches(const LocalTensor<uint8_t>& packedProbability,
                                    const LocalTensor<float>& taskGroupExponent,
                                    const LocalTensor<float>& runningGroupMaximum, const LocalTensor<float>& score,
                                    const SoftmaxFp32Mxfp4Params& params)
{
    static_assert(ChunkN == BaseApi::ND_P_TILE_TOKENS && (TaskN == BaseApi::ND_P_TILE_TOKENS || TaskN == WIDE_TASK_N),
                  "ND batched VF expects S128 chunks");
    auto* packed = (__ubuf__ uint8_t*)packedProbability.GetPhyAddr() +
                   params.s2Offset * (VEC1_ROWS / BaseApi::MXFP4_VALUES_PER_BYTE);
    auto* exponents = (__ubuf__ float*)taskGroupExponent.GetPhyAddr() + params.s2Offset / QUANT_GROUP_SIZE;
    auto* maximum = (__ubuf__ float*)runningGroupMaximum.GetPhyAddr();
    auto* scores = (__ubuf__ float*)score.GetPhyAddr();
    float firstRow = 0;
    if constexpr (Visibility == NdVisibility::Causal) {
        firstRow = GetCausalFirstVisibleRow<ChunkN>(params);
    }
    for (uint32_t row = 0; row < params.validRows; row += ND_BATCH_ROWS) {
        const uint32_t remaining = params.validRows - row;
        const uint16_t count = static_cast<uint16_t>(remaining < ND_BATCH_ROWS ? remaining : ND_BATCH_ROWS);
        SoftmaxNdBatchedRowsVf<TaskN, Schema, ScorePreScaled, Visibility>(
            packed + row * ND_PACKED_HALF_ROW_BYTES, exponents + row * (TaskN / QUANT_GROUP_SIZE), maximum + row,
            scores + row * ChunkN, params.scoreScale, count, params.validN, row, firstRow,
            static_cast<float>(params.qGroupSize));
    }
}

// 功能：ND 布局下对已搬入 UB 的显式掩码执行 Softmax 与 MXFP4 量化。
template <uint32_t ChunkN, uint32_t TaskN, QuantSchema Schema = QuantSchema::CX_DELTA_QUANT,
          bool ScorePreScaled = false>
__aicore__ inline void SoftmaxNdChunkExplicitMaskFp32(const LocalTensor<uint8_t>& packedProbability,
                                                      const LocalTensor<float>& taskGroupExponent,
                                                      const LocalTensor<float>& runningGroupMaximum,
                                                      const LocalTensor<float>& score,
                                                      const LocalTensor<uint8_t>& maskUb,
                                                      const SoftmaxFp32Mxfp4Params& params)
{
    if (params.validN == 0) {
        return;
    }
    const uint32_t qGroupOffset = static_cast<uint32_t>(params.qGs1Start % params.qGroupSize);
    ApplyExplicitMaskNdVf<ScorePreScaled>((__ubuf__ float*)score.GetPhyAddr(), (__ubuf__ uint8_t*)maskUb.GetPhyAddr(),
                                          params.validRows, params.validN, params.scoreScale, qGroupOffset,
                                          params.qGroupSize);
    PipeBarrier<PIPE_V>();
    if (params.validN == ChunkN) {
        RunNdBatches<ChunkN, TaskN, Schema, true, NdVisibility::Full>(packedProbability, taskGroupExponent,
                                                                      runningGroupMaximum, score, params);
    } else {
        RunNdBatches<ChunkN, TaskN, Schema, true, NdVisibility::Tail>(packedProbability, taskGroupExponent,
                                                                      runningGroupMaximum, score, params);
    }
}

// 功能：ND 布局单子块 Softmax 与 MXFP4 量化调度入口，按因果掩码与尾块状态选择 Causal / Full / Tail 批次路径。
// 输入：score 为当前子块 score 缓冲；params 为子块有效行列数、KV 起点、偏移与缩放系数。
// 输出：packedProbability、taskGroupExponent 与 runningGroupMaximum 原地更新。
template <uint32_t ChunkN, uint32_t TaskN, bool HasMask, QuantSchema Schema = QuantSchema::CX_DELTA_QUANT,
          bool ScorePreScaled = false>
__aicore__ inline void SoftmaxNdChunkFp32(const LocalTensor<uint8_t>& packedProbability,
                                          const LocalTensor<float>& taskGroupExponent,
                                          const LocalTensor<float>& runningGroupMaximum,
                                          const LocalTensor<float>& score, const SoftmaxFp32Mxfp4Params& params)
{
    if constexpr (HasMask) {
        const int64_t lastKey = static_cast<int64_t>(params.kvStart) + params.validN - 1;
        const int64_t firstQuery = static_cast<int64_t>(params.qGs1Start / params.qGroupSize) + params.causalOffset;
        if (firstQuery < lastKey) {
            RunNdBatches<ChunkN, TaskN, Schema, ScorePreScaled, NdVisibility::Causal>(
                packedProbability, taskGroupExponent, runningGroupMaximum, score, params);
            return;
        }
    }
    if (params.validN == ChunkN) {
        RunNdBatches<ChunkN, TaskN, Schema, ScorePreScaled, NdVisibility::Full>(packedProbability, taskGroupExponent,
                                                                                runningGroupMaximum, score, params);
    } else {
        RunNdBatches<ChunkN, TaskN, Schema, ScorePreScaled, NdVisibility::Tail>(packedProbability, taskGroupExponent,
                                                                                runningGroupMaximum, score, params);
    }
}
}  // namespace Mxfp4Api
#endif
