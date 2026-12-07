"""Storage contract for paged INT8 QFA's view-aware paged tensors."""

import pytest
import torch

from flashinfer.ascendc.attention.quant_flash_attn._int8 import TENSORS
from flashinfer.operators.attention.quant_flash_attn._int8 import (
    INPUTS,
    STRIDED_INPUTS,
    check_storage,
)


def _contiguous_tensors():
    return {name: torch.empty(4) for name in INPUTS}


def _strided_tensor():
    return torch.empty(256).as_strided((2, 2), (64, 2))


def test_int8_binding_allows_only_paged_cache_views():
    parameters = {parameter.name: parameter for parameter in TENSORS}
    assert {name for name, parameter in parameters.items() if parameter.allow_strided} == STRIDED_INPUTS
    assert not parameters["q"].allow_strided
    assert not parameters["block_table"].allow_strided
    assert not parameters["metadata"].allow_strided


@pytest.mark.parametrize("name", sorted(STRIDED_INPUTS))
def test_int8_storage_accepts_supported_strided_nd_views(name):
    tensors = _contiguous_tensors()
    tensors[name] = _strided_tensor()
    layouts = {tensor_name: "ND" for tensor_name in INPUTS}
    check_storage(
        layouts,
        tuple(tensors[tensor_name] for tensor_name in INPUTS),
        allowed_strided=STRIDED_INPUTS,
    )


def test_int8_storage_rejects_strided_query_and_non_nd_storage():
    tensors = _contiguous_tensors()
    tensors["q"] = _strided_tensor()
    layouts = {tensor_name: "ND" for tensor_name in INPUTS}
    with pytest.raises(ValueError, match="contiguous storage for q"):
        check_storage(
            layouts,
            tuple(tensors[tensor_name] for tensor_name in INPUTS),
            allowed_strided=STRIDED_INPUTS,
        )

    layouts["k"] = "NZ"
    with pytest.raises(ValueError, match="physical ND storage"):
        check_storage(
            layouts,
            tuple(_contiguous_tensors()[tensor_name] for tensor_name in INPUTS),
            allowed_strided=STRIDED_INPUTS,
        )
