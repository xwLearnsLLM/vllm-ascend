# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Preserve paged Tensor views through the generated ACLNN adapter."""

from dataclasses import dataclass, replace

from flashinfer.ascendc._runtime import native_admission
from flashinfer.jit.tensor_adapter import package_tensor_runner


def admission(recipe, signature):
    attributes = dict(signature.specializations)
    if len(signature.shapes) != 9:
        return ("index_region_score requires six inputs and three outputs",)
    shapes, dtypes = list(signature.shapes), list(signature.dtypes)
    if attributes.pop("attribute.return_score", None) == "False" and shapes[-3] != (0,):
        return ("TopK-only score must have shape (0,)",)
    if shapes[-3][-1] == 0:
        # An empty public score has no storage and no valid candidates.
        shapes[-3], dtypes[-3] = (0,), "none"
    # Keep the paged Key descriptor, including its original stride.
    flags = list(attributes.get("tensor_contiguity", "1" * len(shapes)))
    for index in range(len(flags)):
        if index != 2:
            flags[index] = "x" if dtypes[index] == "none" else "1"
    attributes["tensor_contiguity"] = "".join(flags)
    normalized = replace(
        signature,
        shapes=tuple(shapes),
        dtypes=tuple(dtypes),
        physical_layouts=("ND",) * len(shapes),
        specializations=tuple(attributes.items()),
    )
    return native_admission(recipe, normalized)


def _dense(tensor, torch_npu):
    import torch

    if tensor is None:
        return None
    if torch_npu.get_npu_format(tensor) != 2:
        tensor = torch_npu.npu_format_cast(tensor, 2)
    if not tensor.is_contiguous() or tensor.data_ptr() % 32:
        tensor = tensor.clone(memory_format=torch.contiguous_format)
    return tensor


def _paged_view(tensor, torch_npu):
    """Return the original ND page view without copying or flattening it."""
    if tensor is None:
        return None
    # Torch-NPU also tags ordinary strided storage as NCHW or NCDHW.
    fmt = torch_npu.get_npu_format(tensor)
    if fmt in (0, 30):
        # Base formats share the same storage. Only change the format tag.
        view = torch_npu.npu_format_cast(tensor, 2)
        if (view.data_ptr(), view.stride(), view.storage_offset()) != (
            tensor.data_ptr(),
            tensor.stride(),
            tensor.storage_offset(),
        ):
            raise ValueError("ND format conversion changed the paged view")
        tensor = view
    elif fmt != 2:
        raise ValueError("paged Key must use ND format")
    if tensor.dim() != 4:
        raise ValueError("paged Key rank must be four")
    stride = tensor.stride()
    page_size = 1
    for axis in range(tensor.dim() - 1, 0, -1):
        if tensor.shape[axis] > 1 and stride[axis] != page_size:
            raise ValueError("paged Key contents must be contiguous within each page")
        page_size *= tensor.shape[axis]
    span = (tensor.shape[0] - 1) * stride[0] + page_size
    size = tensor.element_size()
    if (
        stride[0] < page_size
        or stride[0] * size % 32
        or tensor.data_ptr() % 32
        or (tensor.storage_offset() + span) * size > tensor.untyped_storage().nbytes()
    ):
        raise ValueError("paged Key span or alignment is invalid")
    return tensor


@dataclass(frozen=True)
class IndexRegionScoreRunner:
    native: object

    def __call__(
        self, query, weights, key_summary, actual_kv_lengths, block_table, cu_seq_lens, score, idx, counts, **attributes
    ):
        import torch_npu

        return_score = attributes.pop("return_score")
        if attributes["cache_mode"] != 1 or attributes.get("mask_mode", 3) != 3:
            raise ValueError("IRS requires paged causal inputs")
        key = _paged_view(key_summary, torch_npu)
        inputs = tuple(
            _dense(tensor, torch_npu) if index != 2 else tensor
            for index, tensor in enumerate((query, weights, key, actual_kv_lengths, block_table, cu_seq_lens))
        )
        return self.native(*inputs, score if return_score and score.numel() else None, idx, counts, **attributes)


def make_runner(module, spec, recipe):
    return IndexRegionScoreRunner(package_tensor_runner(module, recipe, spec=spec))
