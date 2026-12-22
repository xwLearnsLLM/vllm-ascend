#pragma once

#include <cstddef>

namespace flashinfer::deepseek {

enum class ScalarType { BF16, FP32, E4M3FN, PackedFP4 };

constexpr std::size_t element_size(ScalarType dtype)
{
    switch (dtype) {
        case ScalarType::BF16:
            return 2;
        case ScalarType::FP32:
            return 4;
        case ScalarType::E4M3FN:
        case ScalarType::PackedFP4:
            return 1;
    }
    return 0;
}

}  // namespace flashinfer::deepseek
