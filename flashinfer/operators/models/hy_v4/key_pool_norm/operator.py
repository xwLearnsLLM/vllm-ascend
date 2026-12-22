# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Key compression with optional paged state and a cache-free HY V4 path."""

import inspect

from flashinfer.jit.torch_library import AscendCOp
from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec

OP = "hy_v4.key_pool_norm"
INPUTS = (
    "hidden_states",
    "wk",
    "gate_weight",
    "ape",
    "state_cache",
    "cache_block_table",
    "start_pos",
    "cos",
    "sin",
    "cu_seqlens",
    "rms_norm_weight",
)


def infer(arguments, layouts):
    import torch

    tensors = tuple(arguments[name] for name in INPUTS)
    x, wk, gate, ape, cache, table, start, cos, sin, cu, rms = tensors
    no_cache = cache is None
    if (table is None) != no_cache or (start is None) != no_cache:
        raise ValueError("state_cache, cache_block_table and start_pos must be all None or all provided")
    ratio, eps = arguments["cmp_ratio"], arguments["norm_eps"]
    if type(ratio) is not int or not 2 <= ratio <= 128 or not 2**-149 <= eps <= 3.4028234663852886e38:
        raise ValueError("invalid cmp_ratio or norm_eps")
    if arguments["rotary_mode"] not in (0, 1):
        raise ValueError("rotary_mode must be 0 or 1")
    if (cos is None) != (sin is None):
        raise ValueError("RoPE requires cos and sin together")
    if cos is not None and (not no_cache or rms is None or arguments["rotary_mode"] != 1):
        raise ValueError("RoPE requires cache-free RMSNorm and rotary_mode=1")
    if x.ndim not in (2, 3) or wk.ndim != 2 or (x.ndim == 2) != (cu is not None):
        raise ValueError("expected BSH or TH with cu_seqlens and rank-two weights")
    d, h = wk.shape
    if x.shape[-1] != h or gate.shape != wk.shape or ape.shape != (ratio, d):
        raise ValueError("inconsistent projection or APE dimensions")
    if wk.dtype != x.dtype or gate.dtype != x.dtype:
        raise ValueError("projection dtype must match hidden_states")
    if x.dtype == torch.float32:
        if (h, d, ratio) != (128, 128, 4):
            raise ValueError("FP32 requires H=D=128 and ratio=4")
    elif x.dtype not in (torch.float16, torch.bfloat16) or h % 512 or not 1024 <= h <= 10240 or d not in (128, 512):
        raise ValueError("unsupported KeyPoolNorm dtype or dimensions")
    for tensor in (ape, cache, rms):
        if tensor is not None and tensor.dtype != torch.float32:
            raise ValueError("ape, state_cache and rms_norm_weight must be FP32")
    if rms is not None and rms.shape != (d,):
        raise ValueError("rms_norm_weight must have shape [D]")
    for name, tensor in zip(INPUTS, tensors):
        if tensor is None:
            continue
        if tensor.device != x.device or (name != "state_cache" and not tensor.is_contiguous()):
            raise ValueError("expected contiguous tensors on a common device except for cache page strides")
        if layouts and layouts.get(name, "ND") != "ND":
            raise ValueError("KeyPoolNorm requires ND tensors")
    if x.numel() > 2**32 - 1:
        raise ValueError("input exceeds device offset range")
    if no_cache:
        if cu is not None or x.dtype != torch.float32:
            raise ValueError("no-cache KeyPoolNorm requires FP32 BSH")
        shape = (x.shape[0], x.shape[1] // ratio, d)
        if cos is not None:
            for factor in (cos, sin):
                if factor.dtype != torch.float32 or factor.shape != (*shape[:2], 32):
                    raise ValueError("RoPE cos and sin must be FP32 [B, S // cmp_ratio, 32]")
        stride = 0
    else:
        if rms is not None or table.ndim != 2 or table.shape[1] < 1:
            raise ValueError("cached KeyPoolNorm needs a block table and does not support RMSNorm")
        b = table.shape[0]
        if start.shape != (b,) or any(t.dtype != torch.int32 for t in (table, start)):
            raise ValueError("expected INT32 table [B,L] and start_pos [B]")
        if cache.ndim != 3 or cache.shape[0] < 1 or not 1 <= cache.shape[1] <= 1024 or cache.shape[2] != 2 * d:
            raise ValueError("expected nonempty state_cache [N,BS,2D]")
        stride = cache.stride(0)
        if cache.stride()[1:] != (2 * d, 1) or not cache.shape[1] * 2 * d <= stride <= 2**31 - 1:
            raise ValueError("invalid cache page stride")
        if cu is not None:
            if cu.dtype != torch.int32 or cu.shape != (b + 1,):
                raise ValueError("cu_seqlens must be INT32 [B+1]")
            shape = (min(x.shape[0], x.shape[0] // ratio + b), d)
        else:
            if x.shape[0] != b:
                raise ValueError("inconsistent batch size")
            shape = (b, (x.shape[1] + ratio - 1) // ratio, d)
    dtype = "bfloat16" if rms is not None else str(x.dtype).removeprefix("torch.")
    attrs = dict(cmp_ratio=ratio, norm_eps=eps, rotary_mode=arguments["rotary_mode"], state_cache_stride_dim0=stride)
    return Invocation(tensors, (OutputSpec(shape, dtype, x.device),), attrs, None)


def key_pool_norm(
    hidden_states,
    wk,
    gate_weight,
    ape,
    state_cache=None,
    cache_block_table=None,
    start_pos=None,
    *,
    cos=None,
    sin=None,
    cu_seqlens=None,
    cmp_ratio=4,
    norm_eps=1e-6,
    rotary_mode=1,
    rms_norm_weight=None,
    backend=None,
    kernel_id=None,
):
    """Pool complete groups. Supply all three cache arguments together or omit all three.

    For cache-free RMSNorm, pass FP32 cos and sin of shape [B, S // 4, 32]
    to rotate the last 64 channels before the final BF16 cast.
    """
    arguments = locals().copy()
    import torch
    from flashinfer.aclnn._ops import ensure_registered

    arguments["backend"] = getattr(backend, "value", backend)
    ensure_registered()
    return torch.ops.flashinfer.key_pool_norm(**arguments)


# Torch custom_op requires tensor arguments to be positional-capable.
_TORCH_SIGNATURE = inspect.Signature(
    p.replace(kind=inspect.Parameter.POSITIONAL_OR_KEYWORD)
    for p in inspect.signature(key_pool_norm).parameters.values()
)


def _invoke(*args, **kwargs):
    from flashinfer.operators.runtime import execute, fake

    bound = _TORCH_SIGNATURE.bind(*args, **kwargs)
    bound.apply_defaults()
    arguments = bound.arguments
    x = arguments["hidden_states"]
    if x.numel() == 0 or (arguments["state_cache"] is None and x.ndim == 3 and x.shape[1] < 4):
        return fake(OP, arguments)
    return execute(OP, arguments)


def _meta(*args, **kwargs):
    from flashinfer.operators.runtime import fake

    bound = _TORCH_SIGNATURE.bind(*args, **kwargs)
    bound.apply_defaults()
    return fake(OP, bound.arguments)


def torch_declarations():
    return (
        AscendCOp(
            "flashinfer::key_pool_norm",
            "(Tensor hidden_states, Tensor wk, Tensor gate_weight, Tensor ape, Tensor(a!)? state_cache, "
            "Tensor? cache_block_table=None, Tensor? start_pos=None, "
            "Tensor? cos=None, Tensor? sin=None, Tensor? cu_seqlens=None, "
            "int cmp_ratio=4, float norm_eps=1e-6, int rotary_mode=1, "
            "Tensor? rms_norm_weight=None, *, str? backend=None, str? kernel_id=None) -> Tensor",
            _invoke,
            _meta,
            ("state_cache",),
        ),
    )


OPERATOR = OperatorDefinition(
    name="key_pool_norm",
    domain="hy_v4",
    model="hy_v4",
    op=OP,
    public_entry="flashinfer.operators.models.hy_v4.key_pool_norm.operator:key_pool_norm",
    torch_declarations=torch_declarations,
    output_names=("pooled_key",),
    infer=infer,
    description=key_pool_norm.__doc__,
)
