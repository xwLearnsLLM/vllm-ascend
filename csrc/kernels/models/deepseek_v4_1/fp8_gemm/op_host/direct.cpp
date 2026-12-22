#include <acl/acl.h>

#include <string>

#include "tiling.hpp"

namespace {
thread_local std::string error;
}

extern "C" const char* fi_fp8_error()
{
    return error.c_str();
}

extern "C" int fi_fp8_core_count(uint32_t* cores)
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

static int prepare(flashinfer::deepseek::Fp8TilingData* data, uint32_t m, uint32_t cores, int* direct,
                   flashinfer::deepseek::DType input)
{
    try {
        *direct = flashinfer::deepseek::prepare_model_fp8(*data, m, cores, input);
        return 0;
    } catch (const std::exception& exception) {
        error = exception.what();
        return 1;
    }
}

extern "C" int fi_fp8_prepare(flashinfer::deepseek::Fp8TilingData* data, uint32_t m, uint32_t cores, int* direct)
{
    return prepare(data, m, cores, direct, flashinfer::deepseek::DType::FP8);
}

extern "C" int fi_fp4_prepare(flashinfer::deepseek::Fp8TilingData* data, uint32_t m, uint32_t cores, int* direct)
{
    return prepare(data, m, cores, direct, flashinfer::deepseek::DType::PackedFP4);
}

extern "C" aclError fi_fp8_load(const char* path, const char* entry, aclrtBinHandle* binary, aclrtFuncHandle* function)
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

extern "C" aclError fi_fp8_launch(aclrtFuncHandle function, aclrtStream stream,
                                  flashinfer::deepseek::Fp8TilingData* data)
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
