"""Launch the native ABI of deepseek_v4_1.mega_mhc after selection.

NativeBinding lists nine inputs followed by seven outputs, including FP8 data and scales. The
shared package adapter owns the device checks, the layout and contiguity checks and the ACLNN
call; the constants of the layer go through as ACLNN attributes.
"""

from flashinfer.jit.tensor_adapter import package_tensor_runner


def make_runner(module, spec, recipe):
    return package_tensor_runner(module, recipe, spec=spec)
