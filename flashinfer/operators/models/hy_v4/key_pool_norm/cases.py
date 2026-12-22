# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU FP64 reference for independent complete four-token groups."""


def golden(torch, x, wk, gate_weight, ape, weight=None, eps=1e-6, cos=None, sin=None):
    batch, seq, hidden = x.shape
    groups = seq // 4
    valid = x[:, : groups * 4].double().reshape(batch, groups, 4, hidden)
    k = valid @ wk.double().T
    logits = valid @ gate_weight.double().T + ape.double()
    y = (k * logits.softmax(dim=2)).sum(dim=2)
    if weight is None:
        return y.float()
    y = y * (y.square().mean(dim=-1, keepdim=True) + eps).rsqrt() * weight.double()
    if cos is not None:
        even, odd = y[..., 64::2], y[..., 65::2]
        y = torch.cat((y[..., :64], even * cos - odd * sin, odd * cos + even * sin), dim=-1)
    return y.bfloat16()


def sample(torch, torch_npu, *, batch=16, seq=4, fused=True, eps=1e-6, rope=False):
    generator = torch.Generator().manual_seed(173 + seq)
    x = torch.randn(batch, seq, 128, generator=generator)
    x[:, seq // 4 * 4 :] = float("nan")
    wk, gate = (torch.randn(128, 128, generator=generator) * 0.02 for _ in range(2))
    ape = torch.randn(4, 128, generator=generator)
    weight = torch.randn(128, generator=generator) if fused else None
    factors = {}
    if rope:
        phase = torch.randn(batch, seq // 4, 32, generator=generator)
        factors = {"cos": phase.cos(), "sin": phase.sin()}
    expected = golden(torch, x, wk, gate, ape, weight, eps, **factors)
    inputs = tuple(t.npu() for t in (x, wk, gate, ape))
    kwargs = {"norm_eps": eps, "rms_norm_weight": weight.npu() if fused else None}
    kwargs.update({name: tensor.npu() for name, tensor in factors.items()})
    return inputs, kwargs, expected


CASE_PARAMETERS = (
    {},
    dict(seq=0),
    dict(seq=3),
    dict(seq=5, fused=False),
    dict(seq=7, eps=1e-4),
    dict(batch=3, seq=9),
    dict(batch=1, seq=4096),
    dict(batch=1024, seq=4),
    dict(rope=True),
    dict(rope=True, seq=3),
    dict(rope=True, batch=3, seq=13, eps=1e-4),
    dict(rope=True, batch=1, seq=4096),
    dict(rope=True, batch=1024, seq=4),
)
# (atol, rtol) for the default fused BF16 output and the unfused FP32 output.
TOLERANCES = ((1e-5, 0.008),)
FP32_TOLERANCES = ((1e-5, 1e-4),)


def tolerances(configuration):
    return TOLERANCES if configuration.get("fused", True) else FP32_TOLERANCES
