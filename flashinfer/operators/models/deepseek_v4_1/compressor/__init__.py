# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Explicit public entry and Torch declarations for Compressor; state_cache is mutated.

``compressor`` is the single public callable behind both
``flashinfer.deepseek_v4_1.compressor`` and ``torch.ops.flashinfer.compressor``. Both
entries accept the optional ``backend``/``kernel_id`` keywords so either one can
pin a registered implementation (currently the Ascend950 CATLASS DSL one) the
same way the schema-generated entries do; the Torch schema carries the same
selectors.
"""

from dataclasses import replace

from flashinfer.jit.torch_library import AscendCOp

__all__ = ["compressor"]


def _run(
    x,
    wkv,
    wgate,
    state_cache,
    norm_weight,
    ape,
    state_block_table,
    cu_seqlens,
    seqused,
    start_pos,
    *,
    cmp_ratio,
    coff,
    cache_mode,
    grad_enabled,
    backend=None,
    kernel_id=None,
):
    from flashinfer.operators.models.deepseek_v4_1.compressor.operator import infer, validate_values
    from flashinfer.operators.runtime import allocate_output
    from flashinfer.runtime import build_signature, current_hardware, dispatch
    from flashinfer.runtime.runner import run_selected

    arguments = dict(
        x=x,
        wkv=wkv,
        wgate=wgate,
        state_cache=state_cache,
        norm_weight=norm_weight,
        ape=ape,
        cmp_ratio=cmp_ratio,
        state_block_table=state_block_table,
        cu_seqlens=cu_seqlens,
        seqused=seqused,
        start_pos=start_pos,
        coff=coff,
        cache_mode=cache_mode,
        state_cache_stride_dim0=int(state_cache.stride(0)),
        grad_enabled=grad_enabled,
    )
    invocation = infer(arguments, None)
    # Host-resident control tensors are value-checked here; NPU control tensors
    # would need a device sync and are left to the kernel.
    validate_values(arguments)
    outputs = tuple(allocate_output(spec) for spec in invocation.outputs)
    # Empty TH/BSH requests have no cache updates. Native dispatch requires positive dimensions.
    if x.numel() == 0:
        return outputs

    # The ACLNN interface exposes state_cache as an input reference and also
    # declares it in the OpDef output metadata. Pass the same exact view as the
    # fourth native output while returning only the three fresh public outputs.
    native_outputs = (outputs[0], state_cache, outputs[1], outputs[2])
    tensors = invocation.inputs + native_outputs
    request = build_signature(
        "deepseek_v4_1.compressor",
        tensors,
        inference=invocation.inference,
        specializations=dict(invocation.attributes, tensor_contract="supported"),
    )
    request = replace(
        request, dtypes=tuple("none" if tensor is None else dtype for tensor, dtype in zip(tensors, request.dtypes))
    )
    decision = dispatch(request, current_hardware(), backend=backend, kernel_id=kernel_id)
    run_selected(decision.kernel_id, *tensors, **invocation.attributes)
    return outputs


def _compressor(
    x,
    wkv,
    wgate,
    state_cache,
    norm_weight,
    ape=None,
    state_block_table=None,
    cu_seqlens=None,
    seqused=None,
    start_pos=None,
    *,
    cmp_ratio,
    coff=1,
    cache_mode=1,
    grad_enabled=False,
    backend=None,
    kernel_id=None,
):
    return _run(
        x,
        wkv,
        wgate,
        state_cache,
        norm_weight,
        ape,
        state_block_table,
        cu_seqlens,
        seqused,
        start_pos,
        cmp_ratio=cmp_ratio,
        coff=coff,
        cache_mode=cache_mode,
        grad_enabled=grad_enabled,
        backend=backend,
        kernel_id=kernel_id,
    )


def _compressor_meta(
    x,
    wkv,
    wgate,
    state_cache,
    norm_weight,
    ape=None,
    state_block_table=None,
    cu_seqlens=None,
    seqused=None,
    start_pos=None,
    *,
    cmp_ratio,
    coff=1,
    cache_mode=1,
    grad_enabled=False,
    backend=None,
    kernel_id=None,
):
    from flashinfer.operators.models.deepseek_v4_1.compressor.operator import infer
    from flashinfer.operators.runtime import allocate_output

    invocation = infer(
        dict(
            x=x,
            wkv=wkv,
            wgate=wgate,
            state_cache=state_cache,
            norm_weight=norm_weight,
            ape=ape,
            cmp_ratio=cmp_ratio,
            state_block_table=state_block_table,
            cu_seqlens=cu_seqlens,
            seqused=seqused,
            start_pos=start_pos,
            coff=coff,
            cache_mode=cache_mode,
            state_cache_stride_dim0=int(state_cache.stride(0)),
            grad_enabled=grad_enabled,
        ),
        None,
    )
    return tuple(allocate_output(spec) for spec in invocation.outputs)


def compressor(
    x,
    wkv,
    wgate,
    state_cache,
    norm_weight,
    ape=None,
    state_block_table=None,
    cu_seqlens=None,
    seqused=None,
    start_pos=None,
    *,
    cmp_ratio,
    coff=1,
    cache_mode=1,
    grad_enabled=False,
    backend=None,
    kernel_id=None,
):
    if not isinstance(cmp_ratio, int) or isinstance(cmp_ratio, bool):
        raise ValueError("cmp_ratio must be an integer")
    if coff not in (1, 2):
        raise ValueError("coff must be 1 or 2")
    if cache_mode not in (1, 2):
        raise ValueError("cache_mode must be 1 or 2")
    return _run(
        x,
        wkv,
        wgate,
        state_cache,
        norm_weight,
        ape,
        state_block_table,
        cu_seqlens,
        seqused,
        start_pos,
        cmp_ratio=cmp_ratio,
        coff=coff,
        cache_mode=cache_mode,
        grad_enabled=grad_enabled,
        backend=backend,
        kernel_id=kernel_id,
    )


def torch_declarations():
    inputs = (
        "Tensor x, Tensor wkv, Tensor wgate, Tensor(a!) state_cache, Tensor norm_weight, "
        "Tensor? ape=None, Tensor? state_block_table=None, "
        "Tensor? cu_seqlens=None, Tensor? seqused=None, Tensor? start_pos=None"
    )
    options = (
        "*, int cmp_ratio, int coff=1, int cache_mode=1, bool grad_enabled=False, "
        "str? backend=None, str? kernel_id=None"
    )
    return (
        AscendCOp(
            "flashinfer::compressor",
            "(%s, %s) -> (Tensor, Tensor, Tensor)" % (inputs, options),
            _compressor,
            _compressor_meta,
            ("state_cache",),
        ),
    )
