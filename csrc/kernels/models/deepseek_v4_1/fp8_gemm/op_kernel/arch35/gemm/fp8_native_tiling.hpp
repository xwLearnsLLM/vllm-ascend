#pragma once

#include "fp8_tiling.hpp"

namespace flashinfer::deepseek {

enum class DType : uint32_t { BF16, FP32, FP8, PackedFP4 };
enum class Epilogue : uint32_t { Identity, Alpha, Bias, Stochastic, Quantize, StochasticFP8 };

struct Fp8NativeTilingData {
    Fp8TilingData kernel;
    uint32_t mode;
};

}  // namespace flashinfer::deepseek
