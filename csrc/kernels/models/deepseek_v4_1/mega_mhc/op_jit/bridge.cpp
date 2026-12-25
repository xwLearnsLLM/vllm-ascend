/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Host bridge between Python and the mHC kernel of DeepGEMM compiled at run time. The kernel of a shape is
// compiled the first time the shape is used, with the options of the DeepGEMM launcher, and it is launched
// the way DeepGEMM launches it. shape_jit.py next to the Ascend C implementation compiles this file into a
// Python module at first use.

#include <acl/acl.h>
#include <ATen/core/Tensor.h>
#include <torch/csrc/utils/pybind.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "jit.hpp"
#include <deep_gemm/mega_mhc_plan.hpp>

namespace {

namespace py = pybind11;
namespace Geo = deep_gemm::layout::mega_mhc;
using deep_gemm::AscendJIT;
using KernelArgs = Geo::KernelArgs;

// The tool chain of the run-time compiler is not available on this machine (no CANN toolkit, for
// example); the caller can then run the operator package instead
struct JitUnavailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};

std::optional<deep_jit::Config> kernel_config;
std::unordered_map<c10::DeviceIndex, std::shared_ptr<AscendJIT>> device_runtimes;
// The workspace of the kernel for each device, one buffer per size in bytes
std::unordered_map<c10::DeviceIndex, std::unordered_map<uint64_t, void*>> workspaces;

void initialize(const std::string& include_root, const std::string& cache_root)
{
    TORCH_CHECK(!include_root.empty() && !cache_root.empty(), "mHC JIT requires source and cache roots");
    const auto sources = std::filesystem::absolute(include_root).lexically_normal();
    const auto cache = std::filesystem::absolute(cache_root).lexically_normal();
    TORCH_CHECK(std::filesystem::is_regular_file(sources / "deep_gemm/mega_mhc.hpp"),
                "mHC device sources are missing from ", sources.string());
    if (kernel_config) {
        TORCH_CHECK(kernel_config->python_library_root == sources && kernel_config->cache_directory == cache,
                    "mHC JIT was already initialized with different roots");
        return;
    }
    kernel_config.emplace(sources, "FLASHINFER_MHC", "flashinfer-mega-mhc-fd5d22d-v1",
                          std::vector<std::filesystem::path>{sources}, std::vector<std::string>{"deep_gemm/"});
    kernel_config->cache_directory = cache;
}

AscendJIT& get_runtime(c10::DeviceIndex device_index)
{
    TORCH_CHECK(kernel_config.has_value(), "mHC JIT is uninitialized");
    if (auto found = device_runtimes.find(device_index); found != device_runtimes.end()) {
        return *found->second;
    }
    std::shared_ptr<AscendJIT> runtime;
    try {
        runtime = std::make_shared<AscendJIT>(*kernel_config);
    } catch (const std::exception& error) {
        throw JitUnavailable(std::string("the tool chain of the mHC JIT is unavailable: ") + error.what());
    }
    // The two options the DeepGEMM launcher adds to those of DeepJIT
    runtime->default_compiler_options.extra_bisheng_flags.emplace_back("--cce-disable-vf-stack-reserved-ubuf");
    runtime->default_compiler_options.extra_bisheng_flags.emplace_back("-std=c++20");
    return *device_runtimes.emplace(device_index, std::move(runtime)).first->second;
}

// The plan of the DeepGEMM launcher for a shape: the geometry and the block sizes that become the
// template arguments of the kernel
struct Plan {
    Geo::CoreGeometry geometry;
    uint32_t epilogue_block_m = 0;
    uint32_t norm_block_h = 0;
    uint32_t block_m = 0;
    uint32_t stages = 0;
    uint32_t keep_last_chunks = 0;
    uint32_t residual_l2_mode = 0;
    uint32_t x_l2_mode = 0;
    bool mix_on_tail = false;
    bool full_m_blocks = false;
    bool fn_window = false;
    uint64_t workspace_bytes = 0;
};

Plan make_plan(uint32_t tokens, uint32_t hidden, uint32_t num_cores)
{
    Plan plan;
    plan.geometry = Geo::get_geometry(num_cores, tokens, hidden);
    if (!plan.geometry.supported()) {
        throw std::runtime_error("the device has " + std::to_string(num_cores) +
                                 " Cube cores; the kernel supports 28, 32 and 36");
    }
    plan.epilogue_block_m = Geo::get_epilogue_block_m(tokens, plan.geometry);
    plan.norm_block_h = Geo::get_norm_block_h(tokens, hidden, plan.epilogue_block_m, plan.geometry);
    plan.mix_on_tail =
        Geo::get_mix_on_tail_aivs(tokens, hidden, plan.epilogue_block_m, plan.norm_block_h, plan.geometry);
    plan.block_m = Geo::get_main_block_m(tokens, hidden, plan.epilogue_block_m, plan.norm_block_h, plan.geometry);
    plan.stages = Geo::get_num_l1_coeff_stages(tokens, plan.block_m, plan.geometry);
    plan.full_m_blocks = tokens % plan.block_m == 0;
    plan.fn_window = num_cores == 36 && plan.geometry.cores_per_split() == 9 && hidden == 5120 && plan.block_m == 32 &&
                     plan.stages == 3 && !plan.mix_on_tail && tokens >= 640 && tokens <= 768;
    plan.keep_last_chunks = Geo::get_keep_last_chunks(tokens, hidden);
    // For long H5120 streams on 32 cores, reserve L2 for the intermediate BF16 rows.
    // Switch on the last 128-token wave of chunk four and reuse the existing JIT key.
    if (num_cores == 32 && hidden == 5120 && plan.keep_last_chunks == 2 &&
        tokens > 4 * plan.geometry.tokens_per_chunk() - plan.block_m * plan.geometry.cores_per_split()) {
        plan.keep_last_chunks = 1;
    }
    plan.residual_l2_mode = Geo::get_residual_l2_mode(tokens, hidden);
    plan.x_l2_mode = Geo::get_x_l2_mode(tokens);
    plan.workspace_bytes =
        Geo::MegaHCWorkspaceLayout<Geo::kNumHCOutputs>(tokens, plan.geometry.num_k_splits()).num_bytes;
    return plan;
}

std::string kernel_source(const Plan& plan, uint32_t hidden, bool sf_row_major, bool store_bf16, bool store_fp8,
                          bool store_fp4, bool fp4_row_major)
{
    // Only include the E2M1 intrinsics in kernels that need them. Both SF layouts
    // are template arguments and therefore part of the JIT cache key.
    return std::format(R"(
{}
#include <deep_gemm/mega_mhc.hpp>
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_mhc::mega_mhc_kernel<
        {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, false, {}, {}, {}, {}, {}, false, {}, {}>);
}}
)",
                       store_fp4 ? "#define DG_MHC_FP4 1" : "", plan.geometry.num_ai_cores,
                       plan.geometry.cores_per_split(), Geo::kNumRoutes * hidden, plan.norm_block_h, plan.stages,
                       sf_row_major ? 1 : 0, store_bf16 ? 1 : 0, store_fp8 ? 1 : 0, plan.epilogue_block_m,
                       plan.mix_on_tail ? 1 : 0, plan.block_m, plan.full_m_blocks ? 1 : 0, plan.keep_last_chunks,
                       plan.residual_l2_mode, plan.x_l2_mode, plan.fn_window ? 1 : 0, store_fp4 ? 1 : 0,
                       fp4_row_major ? 1 : 0);
}

void* workspace(c10::DeviceIndex device, uint64_t bytes)
{
    auto& buffers = workspaces[device];
    if (auto found = buffers.find(bytes); found != buffers.end()) {
        return found->second;
    }
    void* pointer = nullptr;
    const aclError error = aclrtMalloc(&pointer, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    TORCH_CHECK(error == ACL_SUCCESS && pointer != nullptr,
                "the workspace of the mHC kernel could not be allocated, error ", error);
    buffers.emplace(bytes, pointer);
    return pointer;
}

const at::Tensor& check_contiguous(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.is_contiguous(), "mega_mhc requires contiguous ND tensors, ", name, " is not");
    return tensor;
}

py::dict describe_kernel(const at::Tensor& like, int64_t tokens, int64_t hidden)
{
    c10_npu::NPUGuard guard(like.device());
    auto& runtime = get_runtime(like.get_device());
    const auto& properties = runtime.device.get_prop();
    const Plan plan =
        make_plan(static_cast<uint32_t>(tokens), static_cast<uint32_t>(hidden), properties.num_cube_cores);
    py::dict result;
    result["cube_cores"] = plan.geometry.num_ai_cores;
    result["lanes_per_split"] = plan.geometry.cores_per_split();
    result["splits"] = plan.geometry.num_k_splits();
    result["epilogue_block_m"] = plan.epilogue_block_m;
    result["norm_block_h"] = plan.norm_block_h;
    result["block_m"] = plan.block_m;
    result["stages"] = plan.stages;
    result["mix_on_tail"] = plan.mix_on_tail;
    result["full_m_blocks"] = plan.full_m_blocks;
    if (plan.geometry.num_ai_cores == 36) result["fn_window"] = plan.fn_window;
    result["keep_last_chunks"] = plan.keep_last_chunks;
    result["residual_l2_mode"] = plan.residual_l2_mode;
    result["x_l2_mode"] = plan.x_l2_mode;
    result["workspace_bytes"] = plan.workspace_bytes;
    return result;
}

py::tuple launch_kernel(const at::Tensor& x, const at::Tensor& residual, const at::Tensor& previous_mix,
                        const at::Tensor& post_mix, const at::Tensor& comb_res_mix, const at::Tensor& fn,
                        const at::Tensor& mix_scales, const at::Tensor& mix_bases, const at::Tensor& rmsnorm_weight,
                        int64_t sinkhorn_iters, double rmsnorm_eps, double hc_norm_eps, double hc_pre_eps,
                        double hc_post_scale, double sinkhorn_eps, double rmsnorm_scale, const std::string& y_sf_layout,
                        bool y_bf16, bool store_y_fp8, bool store_fp4, const std::string& fp4_layout,
                        const std::optional<std::vector<at::Tensor>>& outputs)
{
    TORCH_CHECK(y_sf_layout == "row" || y_sf_layout == "col", "y_sf_layout must be 'row' or 'col'");
    const bool sf_row_major = y_sf_layout == "row";
    TORCH_CHECK(fp4_layout == "row" || fp4_layout == "col", "y_fp4_sf_layout must be 'row' or 'col'");
    const bool fp4_row_major = fp4_layout == "row";
    const bool store_bf16 = y_bf16;
    const bool store_fp8 = store_y_fp8;
    TORCH_CHECK(store_bf16 || store_fp8 || store_fp4, "at least one output of y is required");
    TORCH_CHECK(x.dim() == 2 && x.size(0) > 0 && x.size(1) > 0, "x requires positive [T, H] dimensions");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && residual.scalar_type() == at::kBFloat16 &&
                    rmsnorm_weight.scalar_type() == at::kBFloat16,
                "x, residual and rmsnorm_weight must be BF16");
    for (const at::Tensor& tensor : {previous_mix, post_mix, comb_res_mix, fn, mix_scales, mix_bases}) {
        TORCH_CHECK(tensor.scalar_type() == at::kFloat, "the mix inputs must be FP32");
    }
    for (const at::Tensor& tensor :
         {x, residual, previous_mix, post_mix, comb_res_mix, fn, mix_scales, mix_bases, rmsnorm_weight}) {
        TORCH_CHECK(tensor.is_contiguous() && tensor.device() == x.device(),
                    "mega_mhc requires contiguous ND tensors on one device");
    }
    const uint32_t tokens = static_cast<uint32_t>(x.size(0));
    const uint32_t hidden = static_cast<uint32_t>(x.size(1));
    const uint32_t routes = Geo::kNumRoutes;
    const uint32_t mix_rows = Geo::kNumHCOutputs;

    c10_npu::NPUGuard guard(x.device());
    auto& runtime = get_runtime(x.get_device());
    const auto& properties = runtime.device.get_prop();
    TORCH_CHECK(properties.num_vec_cores == 2 * properties.num_cube_cores,
                "the device has to pair every Cube core with two Vector cores");
    const Plan plan = make_plan(tokens, hidden, properties.num_cube_cores);
    const auto kernel =
        runtime.compile("mega_mhc_deep_gemm",
                        kernel_source(plan, hidden, sf_row_major, store_bf16, store_fp8, store_fp4, fp4_row_major),
                        {.optimize_level = "3"});

    // The outputs in the order of the operator; allocated here unless the caller supplies them
    const bool supplied = outputs.has_value();
    TORCH_CHECK(!supplied || outputs->size() == (store_fp4 ? 9 : 7), "wrong number of output tensors");
    const at::TensorOptions bf16 = x.options();
    const at::TensorOptions fp32 = at::TensorOptions().dtype(at::kFloat).device(x.device());
    at::Tensor new_residual = supplied ? outputs->at(0) : at::empty({tokens, routes, hidden}, bf16);
    at::Tensor new_post_mix = supplied ? outputs->at(1) : at::empty({tokens, routes, 1}, fp32);
    at::Tensor new_comb_res_mix = supplied ? outputs->at(2) : at::empty({tokens, routes, routes}, fp32);
    at::Tensor y = supplied ? outputs->at(3) : at::empty({tokens, hidden}, bf16);
    at::Tensor new_previous_mix = supplied ? outputs->at(4) : at::empty({tokens, routes}, fp32);
    // The scale factors of the column-major layout need a column stride that is a multiple of four;
    // the row-major layout stores exactly one row per token
    const uint32_t sf_rows = sf_row_major ? tokens : (tokens + 3U) / 4U * 4U;
    at::Tensor y_fp8 = supplied ? outputs->at(5) : at::empty({tokens, hidden}, x.options().dtype(at::kFloat8_e4m3fn));
    at::Tensor y_sf = supplied ? outputs->at(6) : at::empty({sf_rows, hidden / 64U}, x.options().dtype(at::kShort));
    const uint32_t fp4_rows = fp4_row_major ? tokens : (tokens + 3U) / 4U * 4U;
    at::Tensor y_fp4, fp4_sf;
    if (store_fp4) {
        y_fp4 = supplied ? outputs->at(7) : at::empty({tokens, hidden / 2U}, x.options().dtype(at::kChar));
        fp4_sf = supplied ? outputs->at(8) : at::empty({fp4_rows, hidden / 64U}, x.options().dtype(at::kShort));
        TORCH_CHECK(y_fp4.scalar_type() == at::kChar && fp4_sf.scalar_type() == at::kShort && y_fp4.is_contiguous() &&
                        fp4_sf.is_contiguous() && y_fp4.device() == x.device() && fp4_sf.device() == x.device() &&
                        y_fp4.sizes() == at::IntArrayRef({tokens, hidden / 2U}) &&
                        fp4_sf.sizes() == at::IntArrayRef({fp4_rows, hidden / 64U}),
                    "invalid packed FP4 output or scale storage");
    }
    if (supplied) {
        TORCH_CHECK(new_residual.scalar_type() == at::kBFloat16 && y.scalar_type() == at::kBFloat16 &&
                        y_fp8.scalar_type() == at::kFloat8_e4m3fn && y_sf.scalar_type() == at::kShort &&
                        new_post_mix.scalar_type() == at::kFloat && new_comb_res_mix.scalar_type() == at::kFloat &&
                        new_previous_mix.scalar_type() == at::kFloat && new_residual.is_contiguous() &&
                        new_post_mix.is_contiguous() && new_comb_res_mix.is_contiguous() && y.is_contiguous() &&
                        new_previous_mix.is_contiguous() && y_fp8.is_contiguous() && y_sf.is_contiguous(),
                    "the output tensors must be contiguous with the dtypes of the operator");
    }

    const auto address = [](const at::Tensor& tensor) { return reinterpret_cast<uintptr_t>(tensor.data_ptr()); };
    // The arguments of the kernel in the form of the operator's entry; the scale factors are row-major
    // with the stride of a row, or column-major with the stride of a padded column. Without the FP8 output
    // the kernel gets no addresses for it, as in DeepGEMM, and the returned tensors stay unwritten.
    const KernelArgs args{
        .gm_residual = {routes * hidden, address(residual)},
        .gm_fn = {routes * hidden, address(fn)},
        .workspace = static_cast<float*>(workspace(x.get_device(), plan.workspace_bytes)),
        .norm_args =
            {
                .shape_m = tokens,
                .weight = {hidden, address(rmsnorm_weight)},
                .new_residual = {routes * hidden, address(new_residual)},
                .eps = static_cast<float>(rmsnorm_eps),
                .scale = static_cast<float>(rmsnorm_scale),
                .y_bf16 = {hidden, address(y)},
                .y_fp8 = {hidden, store_fp8 ? address(y_fp8) : 0U},
                .y_sf = {hidden / 64, store_fp8 ? address(y_sf) : 0U},
                .y_sf_stride = sf_row_major ? hidden / 64U : sf_rows,
                .y_fp4 = {hidden / 2U, store_fp4 ? address(y_fp4) : 0U},
                .y_fp4_sf = {hidden / 64U, store_fp4 ? address(fp4_sf) : 0U},
                .y_fp4_sf_stride = fp4_row_major ? hidden / 64U : fp4_rows,
            },
        .gm_layer_input = {hidden, address(x)},
        .gm_shifted_prev_mix = {routes, address(previous_mix)},
        .gm_post_mix = {routes, address(post_mix)},
        .gm_comb_res_mix = {routes, address(comb_res_mix), routes * routes},
        .mix_args =
            {
                .scales = {3, address(mix_scales)},
                .bases = {mix_rows, address(mix_bases)},
                .new_prev_mix = {routes, address(new_previous_mix)},
                .new_post_mix = {routes, address(new_post_mix)},
                .new_comb_res_mix = {routes, address(new_comb_res_mix), routes * routes},
                .hc_norm_eps = static_cast<float>(hc_norm_eps),
                .hc_pre_eps = static_cast<float>(hc_pre_eps),
                .hc_post_scale = static_cast<float>(hc_post_scale),
                .sinkhorn_eps = static_cast<float>(sinkhorn_eps),
                .num_sinkhorn_iters = static_cast<uint32_t>(sinkhorn_iters),
            },
    };

    const deep_jit::ascend::LaunchOptions options{
        .stream = c10_npu::getCurrentNPUStream(x.get_device()).stream(),
        .num_blocks = static_cast<int>(plan.geometry.num_ai_cores),
    };
    deep_gemm::launch_replicated(runtime, kernel, options, args);
    if (store_fp4) {
        return py::make_tuple(new_residual, new_post_mix, new_comb_res_mix, y, new_previous_mix, y_fp8, y_sf, y_fp4,
                              fp4_sf);
    }
    return py::make_tuple(new_residual, new_post_mix, new_comb_res_mix, y, new_previous_mix, y_fp8, y_sf);
}

// The Python class of the unavailability, and the two functions Python calls. The unavailability is raised
// as that class directly: the JIT backend installs a translator that would turn the C++ exception into a
// plain RuntimeError with a C++ trace.
PyObject* unavailable_type = nullptr;

[[noreturn]] void raise_unavailable(const JitUnavailable& error)
{
    PyErr_SetString(unavailable_type, error.what());
    throw py::error_already_set();
}

py::dict describe(const at::Tensor& like, int64_t tokens, int64_t hidden)
{
    try {
        return describe_kernel(like, tokens, hidden);
    } catch (const JitUnavailable& error) {
        raise_unavailable(error);
    }
}

py::tuple launch(const at::Tensor& x, const at::Tensor& residual, const at::Tensor& previous_mix,
                 const at::Tensor& post_mix, const at::Tensor& comb_res_mix, const at::Tensor& fn,
                 const at::Tensor& mix_scales, const at::Tensor& mix_bases, const at::Tensor& rmsnorm_weight,
                 int64_t sinkhorn_iters, double rmsnorm_eps, double hc_norm_eps, double hc_pre_eps,
                 double hc_post_scale, double sinkhorn_eps, double rmsnorm_scale, const std::string& y_sf_layout,
                 bool y_bf16, bool store_y_fp8, bool store_fp4, const std::string& fp4_layout,
                 const std::optional<std::vector<at::Tensor>>& outputs)
{
    try {
        return launch_kernel(x, residual, previous_mix, post_mix, comb_res_mix, fn, mix_scales, mix_bases,
                             rmsnorm_weight, sinkhorn_iters, rmsnorm_eps, hc_norm_eps, hc_pre_eps, hc_post_scale,
                             sinkhorn_eps, rmsnorm_scale, y_sf_layout, y_bf16, store_y_fp8, store_fp4, fp4_layout,
                             outputs);
    } catch (const JitUnavailable& error) {
        raise_unavailable(error);
    }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    unavailable_type = py::exception<JitUnavailable>(module, "ShapeJitUnavailable").ptr();
    module.doc() = "Run-time compiled mHC kernel of DeepGEMM";
    module.def("initialize", &initialize, "Set the source and cache roots");
    module.def("describe", &describe, "The plan of a shape on the device of a tensor");
    module.def("launch", &launch, py::arg("x"), py::arg("residual"), py::arg("previous_mix"), py::arg("post_mix"),
               py::arg("comb_res_mix"), py::arg("fn"), py::arg("mix_scales"), py::arg("mix_bases"),
               py::arg("rmsnorm_weight"), py::arg("sinkhorn_iters"), py::arg("rmsnorm_eps"), py::arg("hc_norm_eps"),
               py::arg("hc_pre_eps"), py::arg("hc_post_scale"), py::arg("sinkhorn_eps"), py::arg("rmsnorm_scale"),
               py::arg("y_sf_layout"), py::arg("y_bf16"), py::arg("y_fp8"), py::arg("y_fp4"),
               py::arg("y_fp4_sf_layout"), py::arg("outputs") = py::none());
}
