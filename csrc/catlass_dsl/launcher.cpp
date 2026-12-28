#include <cstdint>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <acl/acl_rt.h>
#include <c10/core/Storage.h>
#include <pybind11/stl.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/utils/pybind.h>

#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace {

void launch(const std::string& name, std::uintptr_t function, std::uint32_t blocks, std::string payload,
            std::vector<at::Tensor> tensors)
{
    TORCH_CHECK(function != 0 && blocks > 0, "Invalid CATLASS DSL kernel or block count");
    const auto stream = c10_npu::getCurrentNPUStream();
    std::vector<c10::Storage> storages;
    storages.reserve(tensors.size());
    for (const auto& tensor : tensors) {
        TORCH_CHECK(tensor.device() == stream.device() && tensor.has_storage(),
                    "CATLASS DSL tensors must have storage on the launch device");
        c10::Storage storage = tensor.storage();
        c10_npu::NPUCachingAllocator::recordStream(storage.data_ptr(), stream);
        storages.emplace_back(std::move(storage));
    }
    if (payload.empty()) {
        payload.resize(sizeof(std::uint64_t), '\0');
    }

    // Keep the packet and its storage owners alive until CANN consumes the launch.
    // Capture c10::Storage instead of at::Tensor so the taskqueue background thread
    // never destroys a TorchNPU TensorImpl/PyObject slot (which would take the GIL
    // while the main thread holds it waiting for the queue, causing AB-BA deadlock).
    const auto raw_stream = stream.stream(false);
    auto submit = [function, blocks, raw_stream, payload = std::move(payload),
                   storages = std::move(storages)]() mutable -> int {
        return aclrtLaunchKernelWithHostArgs(reinterpret_cast<aclrtFuncHandle>(function), blocks, raw_stream, nullptr,
                                             payload.data(), payload.size(), nullptr, 0);
    };
    at_npu::native::OpCommand::RunOpApiV2(name, submit);
}

std::uintptr_t drain_stream()
{
    const auto stream = c10_npu::getCurrentNPUStream();
    return reinterpret_cast<std::uintptr_t>(stream.stream(true));
}

// Keep the GIL while inspecting borrowed Python arguments. No tensor or address
// escapes the call, and a subsequent launch always sees current metadata.
py::tuple dimensions(at::IntArrayRef values)
{
    py::tuple result(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        result[i] = values[i];
    }
    return result;
}

py::object tensor_metadata(const py::sequence& tensors, int device)
{
    const size_t count = tensors.size();
    py::tuple result(count);
    for (size_t i = 0; i < count; ++i) {
        const auto obj = tensors[i];
        if (obj.is_none()) {
            result[i] = py::none();
            continue;
        }
        // Only ordinary torch.Tensor objects may bypass Python dispatch.
        if (reinterpret_cast<PyObject*>(Py_TYPE(obj.ptr())) != THPVariableClass) {
            return py::none();
        }
        if (i && obj.ptr() == tensors[i - 1].ptr()) {
            result[i] = result[i - 1];
            continue;
        }
        const auto& t = THPVariable_Unpack(obj.ptr());
        if (t.requires_grad() || t.layout() != at::kStrided || t.is_nested()) {
            return py::none();
        }
        py::object format = py::none();
        if (t.device().is_privateuseone() && t.device().index() == device) {
            format = py::int_(at_npu::native::get_npu_format(t));
        } else if (!t.device().is_cpu()) {
            return py::none();
        }
        result[i] = py::make_tuple(t.scalar_type(), dimensions(t.sizes()), dimensions(t.strides()), format);
    }
    return result;
}

// Snapshot the allocation strategy chosen by operators.fastpath._output_specs.
// Capture only scalar metadata. Every call allocates fresh outputs on the
// current stream, preserving both the ND layout and the flat view strategy.
using OutputSpec = std::tuple<std::vector<int64_t>, at::ScalarType, at::Device, int, int64_t>;

py::cpp_function output_allocator(std::vector<OutputSpec> specs)
{
    return py::cpp_function([specs = std::move(specs)]() {
        py::list outputs;
        for (const auto& [shape, dtype, device, mode, numel] : specs) {
            const auto options = at::TensorOptions().dtype(dtype).device(device);
            if (mode == 0) {
                outputs.append(at::empty(shape, options));
            } else if (mode == 1) {
                outputs.append(at::empty({numel}, options).view(shape));
            } else {
                TORCH_CHECK(mode == 2, "Unknown CATLASS output allocation strategy");
                outputs.append(at_npu::native::npu_format_cast(at::empty(shape, options), ACL_FORMAT_ND));
            }
        }
        return outputs;
    });
}

}  // namespace

PYBIND11_MODULE(_flashinfer_catlass_dsl_launcher, module)
{
    module.def("tensor_metadata", &tensor_metadata);
    module.def("output_allocator", &output_allocator);
    module.def("launch", &launch, pybind11::call_guard<pybind11::gil_scoped_release>());
    module.def("drain_stream", &drain_stream, pybind11::call_guard<pybind11::gil_scoped_release>());
}
