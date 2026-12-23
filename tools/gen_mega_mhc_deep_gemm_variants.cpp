// Generates op_host/arch35/mega_mhc_deep_gemm_variants.h for the operator
// csrc/kernels/models/deepseek_v4_1/mega_mhc: the kernel variants that the host plan of the DeepGEMM
// kernel produces for the Cube core counts and hidden sizes it is built for, and the token
// counts that use each of them.
//
// The plan is evaluated with its own header, so that the table cannot diverge from it. The host
// code of a CANN operator package is compiled for an old C++ standard and cannot include that
// header; it reads the generated table instead.
//
// The output is laid out by clang-format with the .clang-format of the repository, so that the
// file passes the formatting check of a commit.
//
// Build and run from the root of the repository, with O the operator directory under
// csrc/kernels/models/deepseek_v4_1:
//   g++ -std=c++17 -I O/op_kernel tools/gen_mega_mhc_deep_gemm_variants.cpp -o /tmp/gen_variants
//   /tmp/gen_variants | clang-format --style=file > O/op_host/arch35/mega_mhc_deep_gemm_variants.h
#include <deep_gemm/mega_mhc_plan.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace Geo = deep_gemm::layout::mega_mhc;

namespace {

// The Cube core counts the kernel variants are built for: 28 (Ascend950PR), 32 (the eight K
// splits of the original design) and 36 (four K splits of nine Cube cores)
constexpr uint32_t kAicCoresList[] = {28, 32, 36};
constexpr uint32_t kNumAicCoresList = sizeof(kAicCoresList) / sizeof(kAicCoresList[0]);
// The hidden sizes the kernel variants are built for: the multiples of 512 from 2048 to 7168
constexpr uint32_t kHiddenSizes[] = {2048, 2560, 3072, 3584, 4096, 4608, 5120, 5632, 6144, 6656, 7168};
constexpr uint32_t kNumHiddenSizes = sizeof(kHiddenSizes) / sizeof(kHiddenSizes[0]);
constexpr uint32_t kMaxTokens = 8192;

// Cube cores, hidden size, lanes per split, Norm/Quant block, epilogue block, Mix on the tail
// AIVs, M block, coefficient stages, token count is a multiple of the M block, final chunks kept
// in L2, L2 cache mode of the residual loads, L2 cache mode of the x loads
using Tuple = std::array<uint32_t, 12>;

std::string VariantFields(const Tuple& value)
{
    char text[256];
    std::snprintf(text, sizeof(text), "{%uu, %uu, %uu, %uu, %uu, %s, %uu, %uu, %s, %uu, %uu, %uu},", value[0], value[1],
                  value[2], value[3], value[4], value[5] != 0U ? "true" : "false", value[6], value[7],
                  value[8] != 0U ? "true" : "false", value[9], value[10], value[11]);
    return text;
}

// Prints lines of code that end with a comment
void PrintWithComments(const std::vector<std::pair<std::string, std::string>>& lines)
{
    for (const auto& line : lines) {
        std::printf("%s // %s\n", line.first.c_str(), line.second.c_str());
    }
}

// Prints a braced list of short items
void PrintList(const std::string& declaration, const std::vector<std::string>& items)
{
    std::printf("%s = {\n", declaration.c_str());
    for (size_t i = 0U; i < items.size(); ++i) {
        std::printf("    %s%s\n", items[i].c_str(), i + 1U < items.size() ? "," : "");
    }
    std::printf("};\n\n");
}

}  // namespace

int main()
{
    std::vector<Tuple> variants;
    std::vector<uint32_t> capacities;
    // Defer specialized keys so existing tiling keys keep their order.
    std::vector<std::pair<uint32_t, Tuple>> deferred;
    std::vector<uint32_t> variant_of_token(kNumAicCoresList * kNumHiddenSizes * (kMaxTokens + 1U), 0U);
    for (uint32_t cores_idx = 0U; cores_idx < kNumAicCoresList; ++cores_idx) {
        for (uint32_t hidden_idx = 0U; hidden_idx < kNumHiddenSizes; ++hidden_idx) {
            const uint32_t aic_cores = kAicCoresList[cores_idx];
            const uint32_t hidden = kHiddenSizes[hidden_idx];
            const uint32_t base = (cores_idx * kNumHiddenSizes + hidden_idx) * (kMaxTokens + 1U);
            for (uint32_t tokens = 1U; tokens <= kMaxTokens; ++tokens) {
                const Geo::CoreGeometry geometry = Geo::get_geometry(aic_cores, tokens, hidden);
                const uint32_t epilogue_block_m = Geo::get_epilogue_block_m(tokens, geometry);
                const uint32_t norm_block_h = Geo::get_norm_block_h(tokens, hidden, epilogue_block_m, geometry);
                const bool mix_on_tail =
                    Geo::get_mix_on_tail_aivs(tokens, hidden, epilogue_block_m, norm_block_h, geometry);
                const uint32_t block_m =
                    Geo::get_main_block_m(tokens, hidden, epilogue_block_m, norm_block_h, geometry);
                Tuple tuple{aic_cores,
                            hidden,
                            geometry.cores_per_split(),
                            norm_block_h,
                            epilogue_block_m,
                            mix_on_tail ? 1U : 0U,
                            block_m,
                            Geo::get_num_l1_coeff_stages(tokens, block_m, geometry),
                            tokens % block_m == 0U ? 1U : 0U,
                            Geo::get_keep_last_chunks(tokens, hidden),
                            Geo::get_residual_l2_mode(tokens, hidden),
                            Geo::get_x_l2_mode(tokens)};
                // Keep the short 28-core full-block paths static. The seven-lane plan
                // fits in one wave, so these keys need no runtime tail or stage checks.
                const uint32_t lanes = geometry.cores_per_split();
                const bool short_full_28 =
                    aic_cores == 28U and tokens % block_m == 0U and
                    ((lanes == 2U and hidden == 3072U) or
                     (lanes == 4U and hidden == 2048U and block_m == 32U and mix_on_tail and tokens <= 384U) or
                     (lanes == 7U and (hidden == 2048U or hidden == 7168U)));
                // Full M16 and M32 blocks in these short 32-core plans use the
                // single-chunk epilogue. Sharing a key with tails disables it.
                const uint32_t stages = tuple[7];
                const bool short_full_32 = aic_cores == 32U and lanes == 4U and tokens % block_m == 0U and
                                           ((hidden == 2560U and block_m == 16U and stages == 3U and not mix_on_tail) or
                                            ((hidden == 3072U or hidden == 4096U) and block_m == 32U and stages == 2U));
                // Only partial M32 blocks with three to seven waves use the wide block drain.
                // Their exact stage count must not be merged with a shared key's upper bound.
                const bool wide_tail =
                    aic_cores == 32U and lanes == 4U and block_m == 32U and tokens % block_m != 0U and
                    (hidden == 4096U or hidden == 6144U or hidden == 7168U) and stages >= 3U and stages <= 7U;
                // Keep short complete waves separate from tails. Their coefficient
                // stages and the full-block path are both known at compile time.
                const bool full_m32 = block_m == 32U and stages == 2U and (hidden == 6144U or hidden == 7168U);
                const bool full_m16 = block_m == 16U and stages == 3U and mix_on_tail and
                                      (hidden == 2048U or hidden == 6144U or hidden == 7168U);
                const bool exact_full =
                    aic_cores == 32U and lanes == 4U and tokens % block_m == 0U and (full_m32 or full_m16);
                // H2048 M16 tails would otherwise share five coefficient stages with
                // the next window. The first three waves need only three stages.
                const bool short_tail = aic_cores == 32U and lanes == 4U and hidden == 2048U and block_m == 16U and
                                        stages == 3U and mix_on_tail and tokens % block_m != 0U;
                // Restore the one-wave M32 paths without renumbering existing keys.
                const bool full_wave_28 =
                    aic_cores == 28U and block_m == 32U and stages == 1U and
                    ((hidden == 3072U and tokens == 128U) or (hidden == 6144U and (tokens == 192U or tokens == 224U)));
                if (wide_tail or exact_full or short_tail or full_wave_28) {
                    deferred.emplace_back(base + tokens, tuple);
                    continue;
                }
                // On 36 cores, keep complete blocks in the short X-cache window
                // separate from tails. Nine lanes cover 144 M16 or 288 M32 rows.
                const bool short_full_36 = aic_cores == 36U and tokens <= 384U and tokens % block_m == 0U;
                // All other groups reserve the largest coefficient ring used by that key.
                if (hidden != 5120U and not short_full_28 and not short_full_32 and not short_full_36) {
                    tuple[7] = 0U;
                    tuple[8] = 0U;
                }
                size_t index = 0U;
                while (index < variants.size() && variants[index] != tuple) {
                    ++index;
                }
                if (index == variants.size()) {
                    variants.push_back(tuple);
                    capacities.push_back(stages);
                }
                capacities[index] = std::max(capacities[index], stages);
                variant_of_token[base + tokens] = static_cast<uint32_t>(index);
            }
        }
    }

    for (size_t i = 0; i < variants.size(); ++i) {
        variants[i][7] = capacities[i];
    }

    const uint32_t first_wide_tail = static_cast<uint32_t>(variants.size());
    // Search only the appended range. A shared key can have the same capacity
    // as a static tail but must still compute its actual stage count at runtime.
    // Keep the existing 32-core suffix in place before adding 28-core full blocks.
    struct VariantGroup {
        uint32_t cores;
        uint32_t block_m;
        bool full;
    };
    constexpr VariantGroup order[] = {
        {32U, 32U, false}, {32U, 32U, true}, {32U, 16U, true}, {32U, 16U, false}, {28U, 32U, true}};
    for (const auto& [cores, block_m, full] : order) {
        for (const auto& [position, tuple] : deferred) {
            if (tuple[0] != cores or tuple[6] != block_m or (tuple[8] != 0U) != full) {
                continue;
            }
            auto it = std::find(variants.begin() + first_wide_tail, variants.end(), tuple);
            variant_of_token[position] = static_cast<uint32_t>(it - variants.begin());
            if (it == variants.end()) {
                variants.push_back(tuple);
            }
        }
    }

    // The token counts of every Cube core count and hidden size as runs of one variant: the first
    // token count and the variant of each run
    std::vector<std::string> run_first;
    std::vector<std::string> run_variant;
    std::vector<std::string> run_offsets{"0u"};
    for (uint32_t cores_idx = 0U; cores_idx < kNumAicCoresList; ++cores_idx) {
        for (uint32_t hidden_idx = 0U; hidden_idx < kNumHiddenSizes; ++hidden_idx) {
            const uint32_t base = (cores_idx * kNumHiddenSizes + hidden_idx) * (kMaxTokens + 1U);
            uint32_t run_start = 1U;
            for (uint32_t tokens = 2U; tokens <= kMaxTokens + 1U; ++tokens) {
                if (tokens > kMaxTokens || variant_of_token[base + tokens] != variant_of_token[base + run_start]) {
                    run_first.push_back(std::to_string(run_start) + "u");
                    run_variant.push_back(std::to_string(variant_of_token[base + run_start]) + "u");
                    run_start = tokens;
                }
            }
            run_offsets.push_back(std::to_string(run_first.size()) + "u");
        }
    }

    std::printf("/**\n");
    std::printf(" * Copyright (c) 2026 Huawei Technologies Co., Ltd.\n");
    std::printf(
        " * This program is free software, you can redistribute it and/or modify it under the terms and conditions "
        "of\n");
    std::printf(" * CANN Open Software License Agreement Version 2.0 (the \"License\").\n");
    std::printf(
        " * Please refer to the License for details. You may not use this file except in compliance with the "
        "License.\n");
    std::printf(
        " * THIS SOFTWARE IS PROVIDED ON AN \"AS IS\" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR "
        "IMPLIED,\n");
    std::printf(
        " * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.\n");
    std::printf(" * See LICENSE in the root of the software repository for the full text of the License.\n");
    std::printf(" */\n\n");
    std::printf("/*!\n");
    std::printf(" * \\file mega_mhc_deep_gemm_variants.h\n");
    std::printf(" * \\brief Kernel variants of mHC (DeepGEMM) for Ascend950 with 28, 32 or 36 Cube cores, and\n");
    std::printf(" *        the token counts that use each of them.\n");
    std::printf(" *\n");
    std::printf(" * Generated by tools/gen_mega_mhc_deep_gemm_variants.cpp from the host plan of the kernel\n");
    std::printf(" * (op_kernel/deep_gemm/mega_mhc_plan.hpp) for the Cube core counts kAicCoresList, the hidden\n");
    std::printf(" * sizes kHiddenSizes and the token counts 1..%u. Do not edit; run the generator again after a\n",
                kMaxTokens);
    std::printf(" * change of the plan, of the core counts, of the hidden sizes or of the largest token count.\n");
    std::printf(" *\n");
    std::printf(" * A compiled operator has to fix the block sizes at build time, while the plan of the\n");
    std::printf(" * DeepGEMM kernel chooses them from the token count. Each entry of kKernelVariants is\n");
    std::printf(" * one choice of the plan for one Cube core count and hidden size, and the host tiling takes\n");
    std::printf(" * the index of the entry for a call as the tiling key.\n");
    std::printf(" */\n\n");
    std::printf("#ifndef __MEGA_MHC_DEEP_GEMM_VARIANTS_H__\n");
    std::printf("#define __MEGA_MHC_DEEP_GEMM_VARIANTS_H__\n\n");
    std::printf("#include <cstdint>\n\n");
    std::printf("namespace mega_mhc_deep_gemm {\n\n");
    std::vector<std::string> cores;
    for (uint32_t cores_value : kAicCoresList) {
        cores.push_back(std::to_string(cores_value) + "u");
    }
    PrintList("// The Cube core counts the kernel variants are built for\nconstexpr uint32_t kAicCoresList[]", cores);
    std::printf("constexpr uint32_t kNumAicCoresList = sizeof(kAicCoresList) / sizeof(kAicCoresList[0]);\n\n");
    std::vector<std::string> hidden_sizes;
    for (uint32_t hidden : kHiddenSizes) {
        hidden_sizes.push_back(std::to_string(hidden) + "u");
    }
    PrintList("// The hidden sizes the kernel variants are built for, ascending\nconstexpr uint32_t kHiddenSizes[]",
              hidden_sizes);
    std::printf("constexpr uint32_t kNumHiddenSizes = sizeof(kHiddenSizes) / sizeof(kHiddenSizes[0]);\n\n");
    std::printf("// Largest token count the kernel variants cover\n");
    std::printf("constexpr uint32_t kMaxTokens = %uu;\n\n", kMaxTokens);
    std::printf("// The template arguments of the kernel that depend on the Cube core count, the hidden size and\n");
    std::printf("// the token count\n");
    std::printf("struct KernelVariant {\n");
    PrintWithComments({
        {"uint32_t aic_cores;", "kCores: Cube cores of the device"},
        {"uint32_t hidden;", "SHAPE_H: the hidden size"},
        {"uint32_t lanes_per_split;", "kCoresPerSplit: Cube cores of one K split"},
        {"uint32_t norm_block_h;", "NORM_BLOCK_H: hidden elements of one Norm/Quant task"},
        {"uint32_t epilogue_block_m;", "kEpilogueBlockM: rows of one epilogue task"},
        {"bool mix_on_tail_aivs;", "kMixOnTailAIVs: Mix runs on the AIVs after the Norm/Quant tasks"},
        {"uint32_t block_m;", "BLOCK_M: rows of one M block"},
        {"uint32_t l1_coeff_stages;", "kNumL1CoeffStages: maximum resident coefficient blocks for this key"},
        {"bool full_m_blocks;", "kFullMBlocks: static full-block specialization"},
        {"uint32_t keep_last_chunks;", "kKeepLastChunks: final chunks whose new residual stays in L2"},
        {"uint32_t residual_l2_mode;", "kResidualL2Mode: L2 cache mode of the residual loads"},
        {"uint32_t x_l2_mode;", "kXL2Mode: L2 cache mode of the x loads"},
    });
    std::printf("};\n\n");
    std::printf("// All appended variants use static stage counts, including the M32 and M16 tails.\n");
    std::printf("constexpr uint32_t kFirstWideTailVariant = %uu;\n\n", first_wide_tail);
    std::printf("constexpr KernelVariant kKernelVariants[] = {\n");
    std::vector<std::pair<std::string, std::string>> variant_lines;
    for (size_t i = 0U; i < variants.size(); ++i) {
        variant_lines.emplace_back(VariantFields(variants[i]), std::to_string(i));
    }
    PrintWithComments(variant_lines);
    std::printf("};\n\n");
    std::printf("constexpr uint32_t kNumKernelVariants = sizeof(kKernelVariants) / sizeof(kKernelVariants[0]);\n\n");
    std::printf("// The token counts 1..kMaxTokens of every Cube core count and hidden size are grouped into runs\n");
    std::printf("// that use one variant. kTokenRunFirst is the first token count of every run and\n");
    std::printf("// kTokenRunVariant the variant of the run. A run ends one token count before the next run of\n");
    std::printf("// the same Cube core count and hidden size begins, the last run at kMaxTokens. The runs are in\n");
    std::printf("// the order of kAicCoresList and kHiddenSizes, ascending by token count; kTokenRunOffsets says\n");
    std::printf("// where the runs of each Cube core count and hidden size begin, and one past the last run.\n");
    PrintList("constexpr uint32_t kTokenRunFirst[]", run_first);
    PrintList("constexpr uint32_t kTokenRunVariant[]", run_variant);
    PrintList("constexpr uint32_t kTokenRunOffsets[]", run_offsets);
    std::printf("// Whether the kernel variants are built for a Cube core count\n");
    std::printf("inline bool IsCompiledCores(uint32_t aic_cores) {\n");
    std::printf("    for (uint32_t i = 0U; i < kNumAicCoresList; ++i) {\n");
    std::printf("        if (kAicCoresList[i] == aic_cores) {\n");
    std::printf("            return true;\n");
    std::printf("        }\n");
    std::printf("    }\n");
    std::printf("    return false;\n");
    std::printf("}\n\n");
    std::printf("// Whether the kernel variants are built for a hidden size\n");
    std::printf("inline bool IsCompiledHidden(uint32_t hidden) {\n");
    std::printf("    for (uint32_t i = 0U; i < kNumHiddenSizes; ++i) {\n");
    std::printf("        if (kHiddenSizes[i] == hidden) {\n");
    std::printf("            return true;\n");
    std::printf("        }\n");
    std::printf("    }\n");
    std::printf("    return false;\n");
    std::printf("}\n\n");
    std::printf("// Index of the compiled variant for a token count at a Cube core count and a hidden size;\n");
    std::printf("// kNumKernelVariants when none covers them\n");
    std::printf("inline uint32_t VariantForTokens(uint32_t tokens, uint32_t hidden, uint32_t aic_cores) {\n");
    std::printf("    if (tokens < 1U || tokens > kMaxTokens) {\n");
    std::printf("        return kNumKernelVariants;\n");
    std::printf("    }\n");
    std::printf("    for (uint32_t c = 0U; c < kNumAicCoresList; ++c) {\n");
    std::printf("        if (kAicCoresList[c] != aic_cores) {\n");
    std::printf("            continue;\n");
    std::printf("        }\n");
    std::printf("        for (uint32_t h = 0U; h < kNumHiddenSizes; ++h) {\n");
    std::printf("            if (kHiddenSizes[h] != hidden) {\n");
    std::printf("                continue;\n");
    std::printf("            }\n");
    std::printf("            const uint32_t group = c * kNumHiddenSizes + h;\n");
    std::printf("            const uint32_t end = kTokenRunOffsets[group + 1];\n");
    std::printf("            for (uint32_t i = kTokenRunOffsets[group]; i < end; ++i) {\n");
    std::printf(
        "                if (tokens >= kTokenRunFirst[i] && (i + 1U == end || tokens < kTokenRunFirst[i + 1U])) {\n");
    std::printf("                    return kTokenRunVariant[i];\n");
    std::printf("                }\n");
    std::printf("            }\n");
    std::printf("        }\n");
    std::printf("    }\n");
    std::printf("    return kNumKernelVariants;\n");
    std::printf("}\n\n");
    std::printf("} // namespace mega_mhc_deep_gemm\n\n");
    std::printf("#endif // __MEGA_MHC_DEEP_GEMM_VARIANTS_H__\n");
    return 0;
}
