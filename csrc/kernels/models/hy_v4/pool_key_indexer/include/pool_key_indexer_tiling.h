#pragma once
#include <stdint.h>
struct PkiTiling {
    uint32_t batches, rows, pages, width, capacity, heads, block, mode, topk, general, emptyKey;
};
