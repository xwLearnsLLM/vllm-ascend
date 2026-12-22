#pragma once
#define OP_LOGD(...) ((void)0)
#define OP_LOGI(...) ((void)0)
#define OP_LOGE_WITHOUT_REPORT(...) ((void)0)
#define OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(...) ((void)0)
#define OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(...) ((void)0)
#define OP_LOGE_FOR_INVALID_SHAPEDIM(...) ((void)0)
#define OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(...) ((void)0)
#define OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(...) ((void)0)
#define OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(...) ((void)0)
#define OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(...) ((void)0)
#define OP_LOGE_FOR_INVALID_DTYPE(...) ((void)0)
#define OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(...) ((void)0)
#define OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(...) ((void)0)
#define OP_CHECK_IF(condition, diagnostic, action) \
    do {                                           \
        if (condition) {                           \
            diagnostic;                            \
            action;                                \
        }                                          \
    } while (0)
