"""Explicit torch.library declarations and bridges for prepared Ascend C ops.

Import and declaration construction use no torch, SDK, compiler or device I/O.
Only enable_torch_library registers declarations; only device execution touches
torch_npu/CANN. BuildRecipe, build/store and loader contracts live in flashinfer.jit.recipe
and flashinfer.jit.runtime.
"""

from dataclasses import dataclass
import re
from typing import Callable, Tuple


@dataclass(frozen=True)
class AscendCOp:
    """One schema, PrivateUse1 implementation, and metadata-only implementation.

    Callables must follow ``schema``. ``mutates_args`` names its write aliases;
    returned tensors must not alias arguments. The device callable owns its
    prepared module/recipe and ABI conversion. The metadata callable must use
    only tensor metadata, never values, runtime dispatch or device allocation.
    """

    name: str
    schema: str
    device_impl: Callable
    meta_impl: Callable
    mutates_args: Tuple[str, ...] = ()

    def __post_init__(self):
        if (
            not isinstance(self.name, str)
            or not re.fullmatch(r"flashinfer::[a-z][a-z0-9_]*", self.name)
            or any(word in self.name.lower() for word in ("vllm", "_c_ascend"))
        ):
            raise ValueError("Ascend C op names must be flashinfer:: names without product semantics")
        if self.name in {"flashinfer::rmsnorm", "flashinfer::fused_add_rmsnorm"}:
            raise ValueError("Ascend C op name is reserved by a builtin")
        if not isinstance(self.schema, str) or not self.schema.startswith("("):
            raise ValueError("schema must be an unnamed torch schema starting with '('")
        if not callable(self.device_impl) or not callable(self.meta_impl):
            raise TypeError("device_impl and meta_impl must be callable")
        mutations = tuple(self.mutates_args)
        if any(not isinstance(arg, str) or not arg for arg in mutations) or len(set(mutations)) != len(mutations):
            raise ValueError("mutates_args must contain unique argument names")
        object.__setattr__(self, "mutates_args", mutations)


__all__ = ["AscendCOp"]
