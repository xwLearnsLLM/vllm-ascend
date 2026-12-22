// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
//
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Local diagnostics for the imported host tiler; no vLLM runtime dependency.
#pragma once
#include <cstdio>
#define OP_LOGD(node, ...) ((void)0)
#define OP_LOGI(node, ...) ((void)0)
#define OP_LOGW(node, ...) std::fprintf(stderr, __VA_ARGS__)
#define OP_LOGE(node, ...) std::fprintf(stderr, __VA_ARGS__)
#define OPS_REPORT_VECTOR_INNER_ERR(node, ...) std::fprintf(stderr, __VA_ARGS__)
#define OP_CHECK_NULL_WITH_CONTEXT(context, pointer)                   \
    do {                                                               \
        if (!(pointer)) {                                              \
            std::fprintf(stderr, "null tiling input: %s\n", #pointer); \
            return ge::GRAPH_FAILED;                                   \
        }                                                              \
    } while (0)
#define OP_CHECK_IF(condition, diagnostic, action) \
    do {                                           \
        if (condition) {                           \
            diagnostic;                            \
            action;                                \
        }                                          \
    } while (0)
