#pragma once

#include <cstdio>

#define OP_LOGE(context, ...) std::fprintf(stderr, __VA_ARGS__)
#define OP_LOGI(context, ...) ((void)0)
#define OP_CHECK_IF(condition, diagnostic, action) \
    do {                                           \
        if (condition) {                           \
            diagnostic;                            \
            action;                                \
        }                                          \
    } while (0)
