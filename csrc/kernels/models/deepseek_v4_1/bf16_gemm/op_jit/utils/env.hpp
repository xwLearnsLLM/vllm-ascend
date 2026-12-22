#pragma once

#include <charconv>
#include <cstdlib>
#include <string_view>

#include <stdexcept>
#include <string>

namespace flashinfer::deepseek {

inline int env_integer(const char* name, int default_value = 0)
{
    const auto* raw = std::getenv(name);
    if (!raw) return default_value;
    const std::string_view value(raw);
    int parsed = 0;
    const auto end = value.data() + value.size();
    const auto [position, error] = std::from_chars(value.data(), end, parsed);
    if (error != std::errc{} || position != end)
        throw std::invalid_argument(std::string("Invalid integer for ") + name + ": " + raw);
    return parsed;
}

}  // namespace flashinfer::deepseek
