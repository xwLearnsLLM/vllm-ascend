// SPDX-License-Identifier: Apache-2.0
#include <torch/library.h>
#include <torch/torch.h>
#include "aclnn_torch_adapter/op_api_common.h"

thread_local char g_hashBuf[kHashBufSize];
thread_local int g_hashOffset = 0;
