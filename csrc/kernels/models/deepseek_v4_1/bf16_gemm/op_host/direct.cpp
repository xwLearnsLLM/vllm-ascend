#include <acl/acl.h>

#include <string>

#include "model_tiling.hpp"

namespace {
thread_local std::string error;
}

extern "C" const char* fi_bf16_error()
{
    return error.c_str();
}

extern "C" int fi_bf16_core_count(uint32_t* cores)
{
    int32_t device = 0;
    int64_t cube = 0, vector = 0;
    auto status = aclrtGetDevice(&device);
    if (status == ACL_SUCCESS) status = aclrtGetDeviceInfo(device, ACL_DEV_ATTR_AICORE_CORE_NUM, &cube);
    if (status == ACL_SUCCESS) status = aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vector);
    if (status != ACL_SUCCESS) {
        error = "could not query Cube and Vector counts on the current device";
        return status;
    }
    if ((cube != 28 && cube != 32 && cube != 36) || vector != 2 * cube) {
        error = "unsupported device topology: Cube=" + std::to_string(cube) + ", Vector=" + std::to_string(vector);
        return ACL_ERROR_INVALID_DEVICE;
    }
    *cores = static_cast<uint32_t>(cube);
    return 0;
}

extern "C" int fi_bf16_prepare(flashinfer::deepseek::Bf16TilingData* data, uint32_t m, uint32_t n, uint32_t cores,
                               int* direct)
{
    try {
        *direct = flashinfer::deepseek::prepare_model_bf16(*data, m, n, cores);
        return 0;
    } catch (const std::exception& exception) {
        error = exception.what();
        return 1;
    }
}

extern "C" aclError fi_bf16_load(const char* path, const char* entry, aclrtBinHandle* binary, aclrtFuncHandle* function)
{
    auto status = aclrtBinaryLoadFromFile(path, nullptr, binary);
    if (status == ACL_SUCCESS) {
        status = aclrtBinaryGetFunction(*binary, entry, function);
        if (status != ACL_SUCCESS) {
            aclrtBinaryUnLoad(*binary);
            *binary = nullptr;
        }
    }
    if (status != ACL_SUCCESS)
        error = "could not load device entry " + std::string(entry) + ": " + aclGetRecentErrMsg();
    return status;
}

extern "C" aclError fi_bf16_launch(aclrtFuncHandle function, aclrtStream stream,
                                   flashinfer::deepseek::Bf16TilingData* data)
{
    aclrtLaunchKernelAttr timeout{};
    timeout.id = ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
    timeout.value.timeout = 300;
    aclrtLaunchKernelCfg config{};
    config.attrs = &timeout;
    config.numAttrs = 1;
    const auto status =
        aclrtLaunchKernelWithHostArgs(function, data->num_cores, stream, &config, data, sizeof(*data), nullptr, 0);
    if (status != ACL_SUCCESS) error = aclGetRecentErrMsg();
    return status;
}
