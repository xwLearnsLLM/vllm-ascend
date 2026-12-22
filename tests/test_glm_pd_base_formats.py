"""CPU checks for dense base-format state views passed to the ACLNN adapter.

The native submission is mocked; device/CANN execution remains a hardware test.
"""

import sys
from itertools import count
from math import prod
from types import ModuleType, SimpleNamespace

import pytest

from flashinfer.aclnn import _native
from flashinfer.jit.recipe import TensorParameter
from flashinfer.jit.tensor_adapter import TorchOpPackageRunner

_addresses = count(0x100000, 0x10000)


class _Storage:
    def __init__(self, elements):
        self.values = list(range(elements))
        self.address = next(_addresses)

    def data_ptr(self):
        return self.address

    def nbytes(self):
        return len(self.values) * 4


class _Tensor:
    """Only metadata and shared storage, with no conversion/copy operations."""

    dtype = "torch.float32"
    device = SimpleNamespace(type="npu", index=0)
    shape = (2, 2, 2, 2)

    def __init__(self, format_code, *, strided=False):
        self.format_code = format_code
        self._strides = (12, 4, 2, 1) if strided else (8, 4, 2, 1)
        self._offset = 3
        self.storage = _Storage(32)

    def stride(self):
        return self._strides

    def storage_offset(self):
        return self._offset

    def untyped_storage(self):
        return self.storage

    def data_ptr(self):
        return self.storage.data_ptr() + self._offset * self.element_size()

    def element_size(self):
        return 4

    def numel(self):
        return prod(self.shape)

    def is_contiguous(self):
        return self._strides == (8, 4, 2, 1)


@pytest.fixture
def adapter(monkeypatch):
    torch = ModuleType("torch")
    torch._C = SimpleNamespace(_get_privateuse1_backend_name=lambda: "npu")
    torch_npu = ModuleType("torch_npu")
    torch_npu.get_npu_format = lambda tensor: tensor.format_code
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch_npu", torch_npu)
    submissions = []

    def submit(tensors):
        submissions.append(tensors)
        tensor = tensors[0]
        tensor.storage.values[tensor.storage_offset()] = -123

    monkeypatch.setattr(_native, "prepare", lambda module, recipe: submit)

    def make(*, layouts=("ND",), allow_strided=False, output=False):
        parameters = [
            TensorParameter(
                "history",
                "input",
                "float32",
                _Tensor.shape,
                physical_layouts=layouts,
                allow_strided=allow_strided,
            )
        ]
        if output:
            parameters.append(TensorParameter("out", "output", "float32", _Tensor.shape, allow_strided=True))
        recipe = SimpleNamespace(
            tensor_parameters=tuple(parameters),
            tensor_parameter_names=tuple(p.name for p in parameters),
            validate_tensor_metadata=lambda **kwargs: None,
            validate_attributes=lambda attributes: (),
        )
        return TorchOpPackageRunner(object(), recipe)

    return make, submissions


@pytest.mark.parametrize("format_code", (0, 1, 2, 30))
@pytest.mark.parametrize("strided", (False, True))
def test_dense_base_format_preserves_mutable_storage(adapter, format_code, strided):
    make, submissions = adapter
    tensor = _Tensor(format_code, strided=strided)
    storage, pointer = tensor.untyped_storage(), tensor.data_ptr()
    expected = storage.values.copy()
    expected[tensor.storage_offset()] = -123
    runner = make(allow_strided=strided)

    runner(tensor)
    runner(tensor)  # A warmed binding must also retain the caller's object.

    assert all(arguments[0] is tensor for arguments in submissions)
    assert tensor.untyped_storage() is storage
    assert tensor.data_ptr() == pointer
    assert storage.values == expected


@pytest.mark.parametrize("format_code", (3, 4))
@pytest.mark.parametrize("layouts", (("ND",), ("ND", "NZ")))
def test_internal_formats_remain_rejected(adapter, format_code, layouts):
    make, submissions = adapter
    with pytest.raises(ValueError, match="requires contiguous"):
        make(layouts=layouts)(_Tensor(format_code))
    assert not submissions


def test_fractal_nz_still_requires_explicit_layout(adapter):
    make, submissions = adapter
    tensor = _Tensor(29)
    with pytest.raises(ValueError, match="requires contiguous"):
        make()(tensor)
    assert not submissions
    make(layouts=("NZ",))(tensor)
    assert submissions[0][0] is tensor


def test_fractal_nz_does_not_gain_strided_support(adapter):
    make, submissions = adapter
    with pytest.raises(ValueError, match="requires contiguous"):
        make(layouts=("ND", "NZ"), allow_strided=True)(_Tensor(29, strided=True))
    assert not submissions


@pytest.mark.parametrize("format_code", (0, 1, 2, 30))
def test_base_format_still_requires_strided_permission(adapter, format_code):
    make, submissions = adapter
    with pytest.raises(ValueError, match="requires contiguous"):
        make()(_Tensor(format_code, strided=True))
    assert not submissions


@pytest.mark.parametrize("format_code", (0, 1, 2, 30))
def test_base_format_preserves_output_overlap_check(adapter, format_code):
    make, submissions = adapter
    tensor = _Tensor(format_code, strided=True)
    with pytest.raises(ValueError, match="output tensors must not overlap"):
        make(allow_strided=True, output=True)(tensor, tensor)
    assert not submissions
