"""Adapt state aliases to the native op-package outputs."""

from dataclasses import replace

from flashinfer.ascendc._runtime import native_admission
from flashinfer.jit.tensor_adapter import package_tensor_runner

_ALIAS_INDICES = (8, 10)


def admission(recipe, signature):
    if len(signature.shapes) != 17:
        return ("mega_gdn_decode requires its complete logical Tensor signature",)

    def with_state_aliases(values):
        return values + tuple(values[i] for i in _ALIAS_INDICES)

    options = dict(signature.specializations)
    if flags := options.get("tensor_contiguity"):
        options["tensor_contiguity"] = flags + "".join(flags[i] for i in _ALIAS_INDICES)
    return native_admission(
        recipe,
        replace(
            signature,
            shapes=with_state_aliases(signature.shapes),
            dtypes=with_state_aliases(signature.dtypes),
            physical_layouts=with_state_aliases(signature.physical_layouts),
            layouts=with_state_aliases(signature.layouts),
            specializations=tuple(options.items()),
        ),
    )


def make_runner(module, spec, recipe):
    native = package_tensor_runner(module, recipe, spec=spec)

    def run(*tensors, **attributes):
        return native(*tensors, *(tensors[i] for i in _ALIAS_INDICES), **attributes)

    return run
