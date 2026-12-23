#pragma once

#include <memory>
#include <unordered_map>
#include <utility>

namespace deep_jit {

// In-memory cache keyed by value type.
template <typename Key, typename Value>
class MemCache {
public:
    std::unordered_map<Key, std::shared_ptr<Value>> cache;

    template <typename Factory>
    std::shared_ptr<Value> get_or_create(const Key& key, Factory&& factory)
    {
        if (const auto iterator = cache.find(key); iterator != cache.end()) return iterator->second;
        auto value = factory();
        // The factory can release the GIL while loading a kernel. If another
        // Python caller wins the insertion, use its cached handle.
        return cache.emplace(key, std::move(value)).first->second;
    }
};

}  // namespace deep_jit
