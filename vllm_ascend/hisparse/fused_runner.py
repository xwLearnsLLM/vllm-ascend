# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Fused HiSparse state owned by one ModelState and its current KV binding."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.utils.torch_utils import async_tensor_h2d as async_copy_to_gpu

from vllm_ascend.hisparse.fused_ops import fused_decode_unsupported_reason
from vllm_ascend.hisparse.plan_pipeline import AicpuPlanPipeline
from vllm_ascend.hisparse.qlih_fe import bind_qlih_fe

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class FusedHiSparseDecode:
    """Keep request admission off the decode path and capture the first plan with the model."""

    def __init__(
        self,
        config: VllmConfig,
        model: torch.nn.Module,
        empty_slots: int,
        mtp: tuple[set[str], torch.Tensor] | None,
    ) -> None:
        layers = config.compilation_config.static_forward_context
        draft_names: set[str] = set()
        if mtp is not None:
            draft_names, last_token_indices = mtp
            self._bind_mtp_rows(layers, draft_names, last_token_indices)
        speculative = config.speculative_config
        self.eviction_stream = bind_qlih_fe(
            layers,
            empty_slots,
            max_query_rows=max(4, 1 + ((speculative.num_speculative_tokens if speculative else 0) or 0)),
        )
        self.plan_pipeline = AicpuPlanPipeline(layers, draft_names)
        self.new_rows: list[int] = []
        # ModelWithContext calls the target inside capture. Replay runs the recorded
        # fork/join itself. Never enqueue a second plan from the host on replay.
        self._entry = model.register_forward_pre_hook(self._start_forward)
        self._exit = model.register_forward_hook(self._end_forward, always_call=True)

    def close(self) -> None:
        """Profiling and real KV initialization can share one model instance."""
        self._entry.remove()
        self._exit.remove()
        for stream in (self.plan_pipeline, self.plan_pipeline.draft):
            if stream is not None:
                for impl in stream.target.values():
                    impl._plan_pipeline = None
        self.eviction_stream.groups.clear()

    def _start_forward(self, module, args) -> None:
        if is_forward_context_available():
            self.plan_pipeline.prime(get_forward_context())

    def _end_forward(self, module, args, output) -> None:
        self.plan_pipeline.finish(failed=output is None)

    def apply_staged_writes(self) -> None:
        """Core admits resumed requests like new ones, including same-step row reuse."""
        if not self.new_rows:
            return
        indices = async_copy_to_gpu(np.asarray(self.new_rows, dtype=np.int64), device=self.eviction_stream.device)
        self.eviction_stream.invalidate(indices)
        self.new_rows.clear()

    @staticmethod
    def _bind_mtp_rows(layers: dict[str, Any], draft_layer_names: set[str], last_token_indices: torch.Tensor) -> None:
        """Share the speculator's persistent last-token indices with its HiSparse layer."""
        drafts = []
        for name in draft_layer_names:
            if getattr(layers[name], "hisparse_cache", None) is not None:
                drafts.append(layers[name].impl)
        if len(drafts) != 1:
            raise RuntimeError(f"HiSparse fused MTP TopK reuse requires one draft attention layer, got {len(drafts)}")
        drafts[0].bind_mtp_topk(last_token_indices)


def bind_fused_hisparse_decode(
    config: VllmConfig, model: torch.nn.Module, empty_slots: int, mtp: tuple[set[str], torch.Tensor] | None
) -> FusedHiSparseDecode | None:
    """Bind after Core has installed the layer caches, before graph capture."""
    reason = fused_decode_unsupported_reason(config)
    if reason is not None:
        logger.info("HiSparse keeps the default decode path: the fused one needs %s", reason)
        return None
    return FusedHiSparseDecode(config, model, empty_slots, mtp)
