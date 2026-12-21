"""Eager runner for the Kimi V3.1 indexer_prolog CATLASS Python DSL kernel."""

from __future__ import annotations


class CatlassDslIndexerPrologRunner:
    """Write the three outputs and scatter K into the caller's cache tensors."""

    def __init__(self, descriptor):
        self.descriptor = descriptor

    def __call__(
        self,
        hidden_states,
        wk_weights,
        q_c,
        q_c_scale,
        wqb_weights,
        wqb_weights_scale,
        ln_w,
        ln_b,
        hadamard,
        k_cache,
        k_scale_cache,
        slots,
        q_fp8,
        q_scale,
        weights,
        *,
        weights_dtype=None,
        output_dtype=None,
        wqb_layout="auto",
        validate_slots=False,
        synchronize=False,
        **kwargs,
    ):
        del kwargs
        from . import api

        api.run(
            hidden_states,
            wk_weights,
            q_c,
            q_c_scale,
            wqb_weights,
            wqb_weights_scale,
            ln_w,
            ln_b,
            hadamard,
            k_cache,
            k_scale_cache,
            slots,
            q_fp8_out=q_fp8,
            q_scale_out=q_scale,
            weights_out=weights,
            weights_dtype=weights.dtype,
            wqb_layout=wqb_layout,
            validate_slots=validate_slots,
            synchronize=synchronize,
        )
