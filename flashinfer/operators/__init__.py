"""Backend-neutral logical contracts and implementation declarations."""

from typing import TYPE_CHECKING

from .definition import Invocation, OperatorDefinition, OutputSpec
from .implementation import ImplementationDefinition

if TYPE_CHECKING:
    from .author_api import (
        CANNImplementation,
        DimRange,
        PythonKernel,
        ReferenceImplementation,
        Support,
        TritonImplementation,
    )

__all__ = [
    "Invocation",
    "OperatorDefinition",
    "OutputSpec",
    "ImplementationDefinition",
    "Support",
    "DimRange",
    "PythonKernel",
    "CANNImplementation",
    "TritonImplementation",
    "ReferenceImplementation",
]


def __getattr__(name):
    if name in {
        "Support",
        "DimRange",
        "PythonKernel",
        "CANNImplementation",
        "TritonImplementation",
        "ReferenceImplementation",
    }:
        from . import author_api

        return getattr(author_api, name)
    if name == "BuildConfig":
        from flashinfer.ascendc.definition import BuildConfig

        return BuildConfig
    raise AttributeError(name)
