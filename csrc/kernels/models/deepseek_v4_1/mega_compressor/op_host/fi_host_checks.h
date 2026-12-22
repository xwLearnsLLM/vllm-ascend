// Local diagnostics for the imported host tiler; no vLLM runtime dependency.
#pragma once
#include <cstdio>
#define OP_LOGE(node, ...) std::fprintf(stderr, __VA_ARGS__)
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

// Expand FI_PACKAGE_OP_TYPE before OP_ADD stringizes the operator name.
#define FI_REGISTER_OP(op) OP_ADD(op)
