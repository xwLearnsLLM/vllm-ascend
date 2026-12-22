"""Execute MegaGdnPrefill with graph-capture-safe device metadata."""

from flashinfer.ascendc._runtime import native_admission
from flashinfer.jit.tensor_adapter import package_tensor_runner
from flashinfer.runtime import SchemaError


def admission(recipe, signature):
    if len(signature.dtypes) != 17 or any(signature.dtypes[i] != "int32" for i in (13, 15)):
        return ("state_indices and query_start_loc must be int32",)
    return native_admission(recipe, signature)


def _is_capturing(x):
    import torch

    if x.device.type != torch._C._get_privateuse1_backend_name():
        return False
    import torch_npu

    return bool(torch_npu.npu.is_current_stream_capturing())


def make_runner(module, spec, recipe):
    native = package_tensor_runner(module, recipe, spec=spec)

    def run(*tensors, **attributes):
        inputs = list(tensors)
        validate_meta = bool(attributes.pop("validate_request_metadata", True))
        capturing = _is_capturing(inputs[0])
        if capturing or not validate_meta:
            if inputs[13].device != inputs[0].device or inputs[15].device != inputs[0].device:
                if capturing:
                    raise SchemaError("state_indices and query_start_loc must be on NPU during graph capture")
                raise ValueError(
                    "state_indices and query_start_loc must be on the same device as x "
                    "when validate_request_metadata=False"
                )
        else:
            from flashinfer.operators.models.qwen.mega_gdn_prefill.entry import validate_mega_gdn_prefill_metadata

            inputs[13], inputs[15] = validate_mega_gdn_prefill_metadata(
                inputs[13],
                inputs[15],
                num_tokens=inputs[0].shape[0],
                num_cache_slots=inputs[11].shape[0],
                device=inputs[0].device,
            )
        conv_inner = inputs[11].shape[1] * inputs[11].shape[2]
        ssm_inner = inputs[12].shape[1] * inputs[12].shape[2] * inputs[12].shape[3]
        attributes = dict(
            attributes,
            conv_slot_stride=int(inputs[11].stride(0)) if inputs[11].shape[0] > 1 else int(conv_inner),
            ssm_slot_stride=int(inputs[12].stride(0)) if inputs[12].shape[0] > 1 else int(ssm_inner),
        )
        return native(*inputs, **attributes)

    return run
