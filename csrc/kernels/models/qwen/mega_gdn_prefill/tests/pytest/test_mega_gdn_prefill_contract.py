import pytest
import torch

import flashinfer
from flashinfer.qwen import mega_gdn_prefill, validate_mega_gdn_prefill_metadata
from flashinfer.operators.models.qwen.mega_gdn_prefill.operator import TENSORS
from flashinfer.ascendc.models.qwen.mega_gdn_prefill.runner import make_runner


def arguments(h, k, v, mask):
    bf = torch.bfloat16
    c, z = (2 * k + v) * 128, v * 128

    def tensor(shape, dtype=bf):
        return torch.empty(shape, dtype=dtype, device="meta")

    def projection(i, j, bit):
        if mask & bit:
            return tensor((i, j), torch.int8), tensor((j,))
        return tensor((j, i)), None

    tensors = (
        tensor((33, h)),
        *projection(h, c + z, 1),
        *projection(h, v * 2, 2),
        tensor((4, c)),
        tensor((v,), torch.float32),
        tensor((v,), torch.float32),
        tensor((128,)),
        *projection(z, h, 4),
        tensor((3, 6, c)),
        tensor((3, v, 128, 128), torch.float32),
        tensor((2,), torch.int32),
        tensor((2,), torch.bool),
        tensor((3,), torch.int32),
    )
    return dict(zip(TENSORS, tensors), num_k_heads=k, num_v_heads=v)


@pytest.mark.parametrize("shape", [(2048, 16, 32), (4096, 2, 8), (5120, 8, 24)])
@pytest.mark.parametrize("mask", range(8))
def test_meta_and_out(shape, mask):
    assert not hasattr(flashinfer, "mega_gdn_prefill")
    assert flashinfer.qwen.mega_gdn_prefill is mega_gdn_prefill
    assert flashinfer.qwen.validate_mega_gdn_prefill_metadata is validate_mega_gdn_prefill_metadata
    args = arguments(*shape, mask)
    output = mega_gdn_prefill(**args)
    assert output.shape == args["x"].shape and output.dtype == torch.bfloat16
    assert mega_gdn_prefill(**args, out=output) is output
    for packet, expected in (
        (torch.ops.flashinfer.mega_gdn_prefill, {"conv_cache", "ssm_cache"}),
        (torch.ops.flashinfer.mega_gdn_prefill_out, {"conv_cache", "ssm_cache", "out"}),
    ):
        arg_order = [a.name for a in packet.default._schema.arguments]
        assert "head_k_dim" not in arg_order and "head_v_dim" not in arg_order
        assert arg_order.index("validate_request_metadata") < arg_order.index("backend") < arg_order.index("kernel_id")
        assert {a.name for a in packet.default._schema.arguments if a.alias_info and a.alias_info.is_write} == expected


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        ({"num_v_heads": 16}, "head count"),
        ({"qkvz_layout": "unknown"}, "layout"),
        ({"qkvz_scale": None}, "qkvz_scale"),
        ({"eps": float("nan")}, "eps"),
    ],
)
def test_rejected_metadata(updates, reason):
    args = arguments(4096, 2, 8, 1)
    with pytest.raises(ValueError, match=reason):
        mega_gdn_prefill(**dict(args, **updates))


@pytest.mark.parametrize(
    ("slots", "offsets", "reason"),
    [
        ([1, 1], [0, 1, 33], "distinct"),
        ([0, 3], [0, 1, 33], "cache slots"),
        ([1, 2], [1, 10, 33], "non-decreasing"),
        ([1, 2], [0, 10, 34], "non-decreasing"),
        ([1, 2], [0, 20, 10], "non-decreasing"),
    ],
)
def test_refuse_invalid_request_values_before_submission(monkeypatch, slots, offsets, reason):
    from flashinfer.ascendc.models.qwen.mega_gdn_prefill import runner

    monkeypatch.setattr(runner, "package_tensor_runner", lambda *a, **kw: lambda *a, **kw: pytest.fail("submitted"))
    args = arguments(4096, 2, 8, 0)
    args["state_indices"] = torch.tensor(slots, dtype=torch.int32)
    args["query_start_loc"] = torch.tensor(offsets, dtype=torch.int32)
    with pytest.raises(ValueError, match=reason):
        make_runner(None, None, None)(*(args[name] for name in TENSORS))


def test_value_dependent_input_uses_a_host_int_array(tmp_path):
    import importlib.util
    from pathlib import Path

    root = Path(flashinfer.__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "aclnn_adapter_generator", root / "csrc/cmake/operator/aclnn_adapter.py"
    )
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    recipe = {
        "host_entry": "aclnnSample",
        "tensor_parameters": [
            {"name": "indices", "role": "input", "device": "cpu", "dtype": "int64", "host_int_array": True},
            {"name": "out", "role": "output", "dtype": "bfloat16"},
        ],
    }
    header = tmp_path / "aclnn_sample.h"
    signature = "int aclnnSampleGetWorkspaceSize(const aclTensor* indices, const aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor);"
    header.write_text(signature)
    with pytest.raises(ValueError, match="ABI does not match"):
        generator.workspace_signature(recipe, tmp_path)
    header.write_text(signature.replace("aclTensor* indices", "aclIntArray* indices"))
    _, arguments = generator.workspace_signature(recipe, tmp_path)
    assert arguments[0] == ("const aclIntArray*", "indices")
    assert "at::IntArrayRef(array0.data_ptr<int64_t>(), array0.numel())" in generator.torch_call(recipe)
