"""Compressor ACLNN admission for Ascend910B and Ascend910C."""

from flashinfer.ascendc._runtime import native_admission


def admission(recipe, signature):
    reasons = native_admission(recipe, signature)
    if reasons:
        return reasons
    # native_admission checks known formats against each parameter's ND contract.
    # Only omitted optional tensors may have no physical layout.
    layouts = signature.physical_layouts
    for index, dtype in enumerate(signature.dtypes):
        if dtype != "none" and (index >= len(layouts) or not layouts[index]):
            return ("compressor requires a known ND format for " + recipe.tensor_parameter_names[index],)
    options = dict(signature.specializations)
    if options.get("cache_mode") == "2" and options.get("grad_enabled", "").lower() == "true":
        return ("grad_enabled=true is unsupported with cache_mode=2",)
    return ()
