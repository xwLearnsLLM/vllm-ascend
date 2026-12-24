// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

// The host submits only pointers and strides. All counts stay on the device
// so the same graph can replay different miss sets and padded query lengths.
struct HisparseCopySfaArgs {
    void *query, *rope, *hbm, *host, *indices, *plan, *sources, *destinations, *counts, *output;
    int64_t queryStride, ropeStride, pageStride, indexStride;
    int32_t queryHeadStride, ropeHeadStride, queries;
    uint32_t hostRows, deviceRows, span;
    float scale;
};

extern "C" void HisparseCopySfaLaunch(void* stream, const HisparseCopySfaArgs* args, int heads);
