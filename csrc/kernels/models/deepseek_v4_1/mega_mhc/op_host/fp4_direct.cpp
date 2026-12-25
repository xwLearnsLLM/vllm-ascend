#include <acl/acl.h>
#include <cstring>
#include <type_traits>
#define DG_MHC_DIRECT 1
#include <deep_gemm/mega_mhc_plan.hpp>

namespace geo = deep_gemm::layout::mega_mhc;

extern "C" aclError fi_mhc_plan(uint32_t t, uint32_t h, uint32_t* cores, uint32_t* lanes, uint64_t* bytes)
{
    int32_t dev = 0;
    int64_t cube = 0, vec = 0;
    auto status = aclrtGetDevice(&dev);
    if (status == ACL_SUCCESS) status = aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_AICORE_CORE_NUM, &cube);
    if (status == ACL_SUCCESS) status = aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vec);
    if (status != ACL_SUCCESS) return status;
    if (!geo::is_supported_core_count(cube) || vec != cube * 2) return ACL_ERROR_INVALID_DEVICE;
    const auto geometry = geo::get_geometry(cube, t, h);
    *cores = cube;
    *lanes = geometry.cores_per_split();
    *bytes = geo::MegaHCWorkspaceLayout<geo::kNumHCOutputs>(t, geometry.num_k_splits()).num_bytes;
    return ACL_SUCCESS;
}

extern "C" aclError fi_mhc_load(const char* path, const char* entry, aclrtBinHandle* binary, aclrtFuncHandle* fn)
{
    auto status = aclrtBinaryLoadFromFile(path, nullptr, binary);
    if (status != ACL_SUCCESS) return status;
    status = aclrtBinaryGetFunction(*binary, entry, fn);
    if (status != ACL_SUCCESS) aclrtBinaryUnLoad(*binary);
    return status;
}

template <size_t Copies>
static aclError launch_slots(aclrtFuncHandle fn, aclrtStream stream, uint32_t cores, const geo::KernelArgs& args)
{
    constexpr auto stride = deep_gemm::kArgCopyStrideBytes;
    static_assert(sizeof(args) <= stride && Copies * stride <= 4096);
    alignas(stride) uint8_t slots[Copies][stride]{};
    for (auto& slot : slots) {
        std::memcpy(slot, &args, sizeof(args));
    }
    return aclrtLaunchKernelWithHostArgs(fn, cores, stream, nullptr, slots, sizeof(slots), nullptr, 0);
}

// Nine inputs, nine outputs, then per-call workspace. The v2 entry also identifies
// graph images so they cannot be launched with the short eager argument buffer.
extern "C" aclError fi_mhc_launch_v2(aclrtFuncHandle fn, aclrtStream stream, uint32_t cores, uint32_t t, uint32_t h,
                                     const uintptr_t* p, uint32_t iters, const float* a, uint32_t bf16, uint32_t row,
                                     uint32_t arg_mode)
{
    static_assert(std::is_trivially_copyable_v<geo::KernelArgs>);
    constexpr uint32_t r = geo::kNumRoutes;
    geo::KernelArgs args{{r * h, p[1]},
                         {r * h, p[5]},
                         reinterpret_cast<float*>(p[18]),
                         {t,
                          {h, p[8]},
                          {r * h, p[9]},
                          a[0],
                          a[5],
                          {h, p[12]},
                          {h, p[14]},
                          {h / 64, p[15]},
                          h / 64,
                          {h / 2, p[16]},
                          {h / 64, p[17]},
                          row ? h / 64 : (t + 3) / 4 * 4,
                          bf16},
                         {h, p[0]},
                         {r, p[2]},
                         {r, p[3]},
                         {r, p[4], r * r},
                         {{3, p[6]},
                          {geo::kNumHCOutputs, p[7]},
                          {r, p[13]},
                          {r, p[10]},
                          {r, p[11], r * r},
                          a[1],
                          a[2],
                          a[3],
                          a[4],
                          iters}};
    // Only the preloaded short graph images read all eight slots.
    if (arg_mode == 1) {
        return launch_slots<8>(fn, stream, cores, args);
    }
    // The generic 36-core entry still receives its original single argument.
    if (cores == 36 && arg_mode == 2) {
        return launch_slots<deep_gemm::kNumArgCopies>(fn, stream, cores, args);
    }
    // The first slot is also the ABI of the general image. Spread reads of the same
    // cache lines across two slots for short launches and the FP8-free images.
    if ((cores == 28 && h == 5120 && (t <= 384 || p[14] == 0)) ||
        (cores == 32 && ((h == 5120 && t <= 384) || (h == 7168 && t == 1024) || (h == 4608 && t >= 768)))) {
        return launch_slots<deep_gemm::kNumArgCopies>(fn, stream, cores, args);
    }
    return aclrtLaunchKernelWithHostArgs(fn, cores, stream, nullptr, &args, sizeof(args), nullptr, 0);
}
