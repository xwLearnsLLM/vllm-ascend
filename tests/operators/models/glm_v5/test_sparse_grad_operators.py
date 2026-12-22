# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Framework integration tests for sparse_flash_attention_grad and sparse_flash_mla_grad."""

import inspect
import os
import subprocess
import sys

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import flashinfer
from flashinfer.operators.models.glm_v5.sparse_flash_attention_grad import (
    cases as sfag_cases,
    operator as sfag_op,
)
from flashinfer.operators.models.glm_v5.sparse_flash_mla_grad import (
    cases as smlag_cases,
    operator as smlag_op,
)
from flashinfer.operators.runtime import fake, signature
from flashinfer.runtime import (
    Backend,
    CompileMode,
    DispatchError,
    GraphCapability,
    HardwareSignature,
    dispatch,
    get_global_registry,
)


SFAG_KID = "catlass_dsl/glm_v5/sparse_flash_attention_grad/Ascend950"
SMLAG_KID = "catlass_dsl/glm_v5/sparse_flash_mla_grad/Ascend950"


def _sfag_args(*, rope=True, dtype=torch.bfloat16, heads=64, topk=1024, s1=3, s2=1056):
    qshape, kshape = (2, s1, heads, 512), (2, s2, 1, 512)
    ishape, sshape = (2, s1, 1, topk), (2, 1, s1, heads)
    options = dict(layout="BSND")
    q = torch.zeros(qshape, dtype=dtype)
    k = torch.zeros(kshape, dtype=dtype)
    v = torch.zeros(kshape, dtype=dtype)
    idx = torch.zeros(ishape, dtype=torch.int32)
    smax = torch.zeros(sshape, dtype=torch.float32)
    ssum = torch.ones(sshape, dtype=torch.float32)
    if rope:
        options.update(
            query_rope=torch.zeros(qshape[:-1] + (64,), dtype=dtype),
            key_rope=torch.zeros(kshape[:-1] + (64,), dtype=dtype),
        )
    return sfag_op.OPERATOR.bind(q, k, v, idx, torch.zeros_like(q), torch.zeros_like(q), smax, ssum, 0.04, 1, **options)


def _smlag_args(*, rope=True, dtype=torch.bfloat16, heads=64, topk=128, cmp_ratio=4, s1=3, s2=140, s3=132):
    qshape, oshape, cshape = (2, s1, heads, 512), (2, s2, 1, 512), (2, s3, 1, 512)
    ishape, sshape = (2, s1, 1, topk), (2, 1, s1, heads)
    options = dict(layout_q="BSND", layout_kv="BSND")
    if cmp_ratio == 4:
        options["cmp_residual_kv"] = torch.zeros((2,), dtype=torch.int32)
    q = torch.zeros(qshape, dtype=dtype)
    ori = torch.zeros(oshape, dtype=dtype)
    cmp = torch.zeros(cshape, dtype=dtype)
    idx = torch.zeros(ishape, dtype=torch.int32)
    lse = torch.zeros(sshape, dtype=torch.float32)
    if rope:
        options.update(
            query_rope=torch.zeros(qshape[:-1] + (64,), dtype=dtype),
            ori_key_rope=torch.zeros(oshape[:-1] + (64,), dtype=dtype),
            cmp_key_rope=torch.zeros(cshape[:-1] + (64,), dtype=dtype),
        )
    return smlag_op.OPERATOR.bind(
        q, torch.zeros_like(q), torch.zeros_like(q), lse, ori, cmp, idx, 0.04, cmp_ratio, **options
    )


def test_public_exports_schemas_and_registry_metadata():
    assert not hasattr(flashinfer, "sparse_flash_attention_grad")
    assert not hasattr(flashinfer, "sparse_flash_mla_grad")
    assert inspect.signature(flashinfer.glm_v5.sparse_flash_attention_grad) == sfag_op.OPERATOR.public_signature
    assert inspect.signature(flashinfer.glm_v5.sparse_flash_mla_grad) == smlag_op.OPERATOR.public_signature

    assert "Tensor attn_out" in sfag_op.OPERATOR.torch_schema()[0]
    assert "Tensor(a!) dq" in sfag_op.OPERATOR.torch_schema(out=True)[0]
    assert "Tensor(i!) dcmp_key_rope" in smlag_op.OPERATOR.torch_schema(out=True)[0]

    for kid in (SFAG_KID, SMLAG_KID):
        descriptor = get_global_registry().get(kid)
        assert descriptor.backend == Backend.CATLASS_DSL
        assert descriptor.compile_mode == CompileMode.JIT
        assert descriptor.graph_capability == GraphCapability.NOT_CAPTURABLE


@pytest.mark.parametrize("rope", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_sfag_fake_tensor_and_dispatch(rope, dtype, monkeypatch):
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    args = _sfag_args(rope=rope, dtype=dtype)
    with FakeTensorMode():
        fake_args = {
            k: torch.empty(v.shape, dtype=v.dtype, device=v.device) if isinstance(v, torch.Tensor) else v
            for k, v in args.items()
        }
        outputs = fake(sfag_op.OPERATOR.op, fake_args)
    assert len(outputs) == 6
    assert outputs[0].shape == args["query"].shape and outputs[0].dtype == dtype
    assert outputs[3].shape == (args["query_rope"].shape if rope else (0,))
    assert outputs[5].shape == (0,) and outputs[5].dtype == torch.float32

    request, _, _ = signature(sfag_op.OPERATOR.op, args)
    assert dispatch(request, HardwareSignature("Ascend950", 32)).kernel_id == SFAG_KID
    for soc in ("Ascend910B", "Ascend910C"):
        with pytest.raises(DispatchError):
            dispatch(request, HardwareSignature(soc, 32))
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "1")
    with pytest.raises(DispatchError, match="FLASHINFER_NPU_JIT_DISABLE"):
        dispatch(request, HardwareSignature("Ascend950", 32))


@pytest.mark.parametrize("rope", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_smlag_fake_tensor_and_dispatch(rope, dtype, monkeypatch):
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    args = _smlag_args(rope=rope, dtype=dtype)
    with FakeTensorMode():
        fake_args = {
            k: torch.empty(v.shape, dtype=v.dtype, device=v.device) if isinstance(v, torch.Tensor) else v
            for k, v in args.items()
        }
        outputs = fake(smlag_op.OPERATOR.op, fake_args)
    assert len(outputs) == 9
    assert outputs[0].shape == args["q"].shape and outputs[0].dtype == dtype
    assert outputs[3].shape == (0,) and outputs[4].shape == (0,)
    assert outputs[5].shape == args["cmp_sparse_indices"].shape and outputs[5].dtype == torch.float32
    assert outputs[6].shape == (args["query_rope"].shape if rope else (0,))

    request, _, _ = signature(smlag_op.OPERATOR.op, args)
    assert dispatch(request, HardwareSignature("Ascend950", 32)).kernel_id == SMLAG_KID
    smlag_op.validate_values(args)
    for soc in ("Ascend910B", "Ascend910C"):
        with pytest.raises(DispatchError):
            dispatch(request, HardwareSignature(soc, 32))


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf"), 1e40, 1e-50])
def test_sparse_grad_invalid_scale(scale):
    with pytest.raises(ValueError, match="scale_value"):
        fake(sfag_op.OPERATOR.op, dict(_sfag_args(), scale_value=scale))
    with pytest.raises(ValueError, match="softmax_scale"):
        fake(smlag_op.OPERATOR.op, dict(_smlag_args(), softmax_scale=scale))


@pytest.mark.parametrize("length", [1, 131073, 262144, 524288, 1048576])
def test_sparse_grad_sequence_lengths(length):
    with FakeTensorMode():
        sfag = fake(sfag_op.OPERATOR.op, _sfag_args(s1=length, s2=length))
        smlag = fake(smlag_op.OPERATOR.op, _smlag_args(s1=length, s2=length, s3=length))
        for tensor in (*sfag[:3], *smlag[:3]):
            assert tensor.shape[1] == length


@pytest.mark.parametrize("length", [0, 1048577])
def test_sparse_grad_rejects_invalid_lengths(length):
    with FakeTensorMode():
        for axis in ("s1", "s2", "s3"):
            if axis != "s3":
                with pytest.raises(ValueError, match=axis.upper()):
                    fake(sfag_op.OPERATOR.op, _sfag_args(**{axis: length}))
            with pytest.raises(ValueError, match=axis.upper()):
                fake(smlag_op.OPERATOR.op, _smlag_args(**{axis: length}))


@pytest.mark.parametrize("heads", [32, 128])
def test_sparse_grad_rejects_unsupported_heads(heads):
    with pytest.raises(ValueError, match="N1=64"):
        fake(sfag_op.OPERATOR.op, _sfag_args(heads=heads))
    with pytest.raises(ValueError, match="N1=64"):
        fake(smlag_op.OPERATOR.op, _smlag_args(heads=heads))


def test_invalid_inputs_and_out_overlap_rejected():
    sfag_a = _sfag_args()
    with pytest.raises(ValueError, match="sinks"):
        fake(sfag_op.OPERATOR.op, dict(sfag_a, sinks=torch.zeros((64,), dtype=torch.float32)))
    with pytest.raises(ValueError, match="together"):
        fake(sfag_op.OPERATOR.op, dict(sfag_a, key_rope=None))
    outputs = fake(sfag_op.OPERATOR.op, sfag_a)
    with pytest.raises(ValueError, match="overlap"):
        signature(sfag_op.OPERATOR.op, dict(sfag_a, out=(sfag_a["query"], *outputs[1:])))

    smlag_a = _smlag_args()
    with pytest.raises(ValueError, match="BSND"):
        fake(sfag_op.OPERATOR.op, dict(sfag_a, layout="TND"))
    for key in ("actual_seq_qlen", "actual_seq_kvlen"):
        with pytest.raises(ValueError, match=key):
            fake(sfag_op.OPERATOR.op, dict(sfag_a, **{key: torch.tensor([3, 3], dtype=torch.int32)}))
    for lq, lkv in (("TND", "TND"), ("BSND", "TND"), ("TND", "BSND")):
        with pytest.raises(ValueError, match="BSND"):
            fake(smlag_op.OPERATOR.op, dict(smlag_a, layout_q=lq, layout_kv=lkv))
    with pytest.raises(ValueError, match="ori_topk_length"):
        fake(smlag_op.OPERATOR.op, dict(smlag_a, ori_topk_length=torch.ones((2, 3, 1), dtype=torch.int32)))
    for key in ("cu_seqlens_q", "cu_seqlens_ori_kv", "cu_seqlens_cmp_kv"):
        with pytest.raises(ValueError, match=key):
            fake(smlag_op.OPERATOR.op, dict(smlag_a, **{key: torch.tensor([0, 3, 6], dtype=torch.int32)}))


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("queue_mode", [0, 1, 2])
def test_sparse_grad_public_api_task_queue_modes(queue_mode):
    env = dict(os.environ, TASK_QUEUE_ENABLE=str(queue_mode), FLASHINFER_NPU_JIT_DISABLE="0")
    result = subprocess.run(
        [sys.executable, "-B", "-m", "tests.operators.models.glm_v5.test_sparse_grad_operators", str(queue_mode)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"SPARSE_GRAD_QUEUE_PASS={queue_mode}" in result.stdout


def _check_queue_mode(queue_mode):
    import torch_npu

    torch.npu.set_device(int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    assert torch_npu.npu.get_task_queue_enable() == queue_mode
    side = torch.npu.Stream()
    main = torch.npu.current_stream()

    args, opts, expected = sfag_cases.sample(
        torch, torch_npu, dtype="bfloat16", layout="BSND", heads=64, rows=2, kv_rows=1056, topk=1024, rope=True
    )
    with torch.npu.stream(side):
        out = flashinfer.glm_v5.sparse_flash_attention_grad(*args, **opts)
        supplied = tuple(torch.empty_like(t) for t in out)
        out2 = flashinfer.glm_v5.sparse_flash_attention_grad(*args, out=supplied, **opts)
        assert all(a is b for a, b in zip(out2, supplied))
    main.wait_stream(side)
    torch.testing.assert_close(out2[0].cpu(), expected[0], atol=0.005, rtol=0.015)

    margs, mopts, mexpected = smlag_cases.sample(
        torch,
        torch_npu,
        dtype="bfloat16",
        layout="BSND",
        heads=64,
        rows=2,
        ori_rows=140,
        cmp_rows=132,
        topk=128,
        cmp_ratio=4,
        rope=True,
    )
    with torch.npu.stream(side):
        mout = flashinfer.glm_v5.sparse_flash_mla_grad(*margs, **mopts)
        msupplied = tuple(torch.empty_like(t) for t in mout)
        mout2 = flashinfer.glm_v5.sparse_flash_mla_grad(*margs, out=msupplied, **mopts)
        assert all(a is b for a, b in zip(mout2, msupplied))
    main.wait_stream(side)
    torch.testing.assert_close(mout2[0].cpu(), mexpected[0], atol=0.005, rtol=0.015)
    print(f"SPARSE_GRAD_QUEUE_PASS={queue_mode}")


if __name__ == "__main__":
    _check_queue_mode(int(sys.argv[1]))
