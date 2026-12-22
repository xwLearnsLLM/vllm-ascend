#pragma once
#include <stdint.h>
struct PkiMetaData {
    uint32_t batches, cores, rows, capacity, mask, wide;
};
