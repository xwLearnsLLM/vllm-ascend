#pragma once

#include <cstdint>

namespace fi_deepseek {

inline constexpr uint32_t kTilingVersion = 1;
inline constexpr uint32_t kAiCoreCount = 32;
inline constexpr uint32_t kBlockM = 64;
inline constexpr uint32_t kBlockN = 64;
inline constexpr uint32_t kBlockK = 128;

enum class Major : uint32_t { K, MN };

enum class Epilogue : uint32_t { Identity, Alpha, Bias, StochasticRounding };

struct Bf16GemmTiling {
    uint32_t version;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t aStride;
    uint32_t bStride;
    uint32_t outStride;
    Major aMajor;
    Major bMajor;
    Epilogue epilogue;
    uint32_t accumulate;
    uint32_t fp32Output;
    float alpha;
};

}  // namespace fi_deepseek
