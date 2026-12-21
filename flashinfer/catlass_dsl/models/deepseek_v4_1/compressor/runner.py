# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Compile with CATLASS DSL on Ascend950 and launch on the calling TorchNPU stream."""

from threading import Lock

from flashinfer import config


class CatlassDslCompressorRunner:
    def __init__(self, _descriptor):
        self._compiled = {}
        self._lock = Lock()

    def __call__(
        self,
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
        cmp_kv,
        state_cache_out,
        softmax_score,
        kv,
        *,
        cmp_ratio,
        coff,
        cache_mode,
        state_cache_stride_dim0,
        grad_enabled,
    ):
        import torch

        # ``state_cache_out`` is the ACLNN-style native output alias of the
        # ``state_cache`` input (the same view, handed over by the public
        # facade). This kernel updates the input view in place, so the slot is
        # accepted for ABI parity and otherwise ignored.
        # Empty BSH/TH calls produce only empty outputs and must leave
        # state_cache untouched; launching the kernel would be pointless and
        # the tiling/workspace plan assumes at least one token.
        if x.numel() == 0:
            return
        if config.jit_disabled():
            raise RuntimeError("CATLASS DSL requires JIT (FLASHINFER_NPU_JIT_DISABLE=1)")
        try:
            from catlass import tla
        except ModuleNotFoundError as error:
            if error.name != "catlass":
                raise
            raise RuntimeError("CATLASS DSL requires ascend-catlass. Install the 'catlass-dsl' extra.") from error
        from catlass.tla.runtime import from_dlpack

        from . import kernels

        plan = kernels.make_plan(
            torch,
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
            cmp_kv,
            softmax_score,
            kv,
            cmp_ratio=int(cmp_ratio),
            coff=int(coff),
            cache_mode=int(cache_mode),
            grad_enabled=bool(grad_enabled),
        )
        with torch.npu.device(x.device):
            prepared = self._compiled.get(plan.key)
            if prepared is None:
                with self._lock:
                    prepared = self._compiled.get(plan.key)
                    if prepared is None:
                        prepared = kernels.prepare(from_dlpack, tla, plan)
                        self._compiled[plan.key] = prepared
            kernels.launch(prepared, from_dlpack, tla, plan)
