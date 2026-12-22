// Copyright (c) 2026 DeepSeek
// SPDX-License-Identifier: MIT
// Portions adapted from DeepGEMM-Ascend csrc/jit_kernels/epilogue_class.hpp.

#pragma once

#include <memory>
#include <string>
#include <stdexcept>

#include <gemm/common.hpp>

namespace flashinfer::deepseek {

// Select the device operator, carry its runtime state, and validate the output.
class EpilogueClass {
public:
    virtual ~EpilogueClass() = default;

    virtual std::string get_epilogue_operator_type() const = 0;

    virtual epilogue::Args make_epilogue_operator_args(const uint32_t& n) const
    {
        return {};
    }
};

class IdentityEpilogue final : public EpilogueClass {
public:
    std::string get_epilogue_operator_type() const override
    {
        return "epilogue::operators::Identity";
    }
};

class AlphaEpilogue final : public EpilogueClass {
    float alpha;

public:
    explicit AlphaEpilogue(const float& alpha) : alpha(alpha) {}

    std::string get_epilogue_operator_type() const override
    {
        return "epilogue::operators::ScaleByAlpha";
    }

    epilogue::Args make_epilogue_operator_args(const uint32_t& n) const override
    {
        return {.alpha = alpha};
    }
};

class BiasEpilogue final : public EpilogueClass {
    epilogue::Args args;

public:
    explicit BiasEpilogue(uintptr_t bias) : args{.bias = bias} {}

    std::string get_epilogue_operator_type() const override
    {
        return "epilogue::operators::AddBias";
    }

    epilogue::Args make_epilogue_operator_args(const uint32_t& n) const override
    {
        return args;
    }
};

class BF16StochasticRoundingEpilogue final : public EpilogueClass {
public:
    std::string get_epilogue_operator_type() const override
    {
        return "epilogue::operators::StochasticRoundToBF16";
    }
};

// Kept as distinct types for the shared selector's FP8 branches.
class FP8QuantizationEpilogue : public EpilogueClass {};
class FP8StochasticRoundingEpilogue : public EpilogueClass {};

inline std::shared_ptr<EpilogueClass> make_bf16_epilogue(unsigned mode, uintptr_t bias, float alpha)
{
    switch (mode) {
        case 0:
            return std::make_shared<IdentityEpilogue>();
        case 1:
            return std::make_shared<AlphaEpilogue>(alpha);
        case 2:
            return std::make_shared<BiasEpilogue>(bias);
        case 3:
            return std::make_shared<BF16StochasticRoundingEpilogue>();
        default:
            throw std::invalid_argument("Invalid BF16 GEMM epilogue mode");
    }
}

}  // namespace flashinfer::deepseek
