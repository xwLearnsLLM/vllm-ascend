#pragma once

#include <format>
#include <string_view>

#include <c10/util/Exception.h>
#include <gemm/common.hpp>

namespace flashinfer::deepseek {

// Match the enum tokens in the generated device source.
inline std::string_view enum_token(Major value)
{
    switch (value) {
        case Major::K:
            return "Major::K";
        case Major::MN:
            return "Major::MN";
    }
    TORCH_CHECK(false, "Unknown BF16 GEMM major axis");
}

inline std::string_view enum_token(GemmType value)
{
    switch (value) {
        case GemmType::Normal:
            return "GemmType::Normal";
        case GemmType::MGroupedContiguousWithPsumLayout:
            return "GemmType::MGroupedContiguousWithPsumLayout";
        case GemmType::KGroupedContiguousWithPsumLayout:
            return "GemmType::KGroupedContiguousWithPsumLayout";
        case GemmType::Batched:
            return "GemmType::Batched";
    }
    TORCH_CHECK(false, "Unknown BF16 GEMM type");
}

inline std::string_view enum_token(asc_load_l2_cache_mode value)
{
    using Mode = asc_load_l2_cache_mode;
    switch (value) {
        case Mode::NORMAL_FIRST_VICTIM:
            return "asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM";
        case Mode::NORMAL_LAST_VICTIM:
            return "asc_load_l2_cache_mode::NORMAL_LAST_VICTIM";
        case Mode::NORMAL_PERSISTENT:
            return "asc_load_l2_cache_mode::NORMAL_PERSISTENT";
        case Mode::NOTALLOC_KEEP:
            return "asc_load_l2_cache_mode::NOTALLOC_KEEP";
        case Mode::NOTALLOC_CLEAN:
            return "asc_load_l2_cache_mode::NOTALLOC_CLEAN";
        case Mode::NOTALLOC_DROP:
            return "asc_load_l2_cache_mode::NOTALLOC_DROP";
    }
    TORCH_CHECK(false, "Unknown BF16 GEMM L2 load mode");
}

inline std::string_view enum_token(asc_store_l2_cache_mode value)
{
    using Mode = asc_store_l2_cache_mode;
    switch (value) {
        case Mode::NORMAL_FIRST_VICTIM:
            return "asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM";
        case Mode::NORMAL_LAST_VICTIM:
            return "asc_store_l2_cache_mode::NORMAL_LAST_VICTIM";
        case Mode::NORMAL_PERSISTENT:
            return "asc_store_l2_cache_mode::NORMAL_PERSISTENT";
        case Mode::NOTALLOC_CLEAN:
            return "asc_store_l2_cache_mode::NOTALLOC_CLEAN";
    }
    TORCH_CHECK(false, "Unknown BF16 GEMM L2 store mode");
}

template <typename E>
struct EnumTokenFormatter : std::formatter<std::string_view> {
    auto format(E value, std::format_context& context) const
    {
        return std::formatter<std::string_view>::format(enum_token(value), context);
    }
};

}  // namespace flashinfer::deepseek

template <>
struct std::formatter<flashinfer::deepseek::Major>
    : flashinfer::deepseek::EnumTokenFormatter<flashinfer::deepseek::Major> {};
template <>
struct std::formatter<flashinfer::deepseek::GemmType>
    : flashinfer::deepseek::EnumTokenFormatter<flashinfer::deepseek::GemmType> {};
template <>
struct std::formatter<flashinfer::deepseek::asc_load_l2_cache_mode>
    : flashinfer::deepseek::EnumTokenFormatter<flashinfer::deepseek::asc_load_l2_cache_mode> {};
template <>
struct std::formatter<flashinfer::deepseek::asc_store_l2_cache_mode>
    : flashinfer::deepseek::EnumTokenFormatter<flashinfer::deepseek::asc_store_l2_cache_mode> {};
