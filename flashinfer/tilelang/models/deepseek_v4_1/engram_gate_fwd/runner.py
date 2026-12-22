"""Compile the engram gate with TileLang and launch it on the calling stream."""

from threading import Lock

from flashinfer import config


class TileLangEngramGateRunner:
    """One compiled kernel per specialisation, kept for the process lifetime.

    Every argument the kernel closes over is part of the cache key, ``eps`` and
    ``clamp_value`` included: they are baked into the generated code, so two
    calls that differ only there need two kernels.
    """

    def __init__(self, _descriptor):
        self._compiled = {}
        self._lock = Lock()

    def __call__(
        self,
        hidden_states,
        kv,
        weight_xk_fused,
        weight_value,
        image_token_mask,
        output,
        dot_out,
        gate_score,
        rstd_x,
        rstd_kv,
        *,
        eps,
        clamp_value,
        save_for_backward,
    ):
        import torch

        if config.jit_disabled():
            raise RuntimeError(
                "the TileLang backend compiles at call time and is unavailable with FLASHINFER_NPU_JIT_DISABLE=1"
            )
        try:
            from tilelang import language as T
        except ModuleNotFoundError as error:
            if (error.name or "").split(".")[0] != "tilelang":
                raise
            raise RuntimeError(
                "the TileLang backend requires tilelang==0.1.16; install the 'tilelang' extra"
            ) from error

        from .kernels import get_engram_gate_fwd_kernel_asc

        tokens, hc_mult, hidden_size = (int(d) for d in hidden_states.shape)
        if tokens == 0:
            return

        # ``out=hidden_states`` is how a caller asks for upstream's in-place
        # mode. It is only legal without the backward statistics, which read
        # the hidden states the in-place write destroys.
        aliases_input = output.data_ptr() == hidden_states.data_ptr()
        if aliases_input and save_for_backward:
            raise ValueError("in-place output is incompatible with save_for_backward=True")
        inplace = aliases_input

        properties = torch.npu.get_device_properties(hidden_states.device)
        # Upstream derives this as cube cores x 2; torch_npu reports the vector
        # core count itself, so take it rather than reconstruct it.
        num_vec_cores = properties.vector_core_num
        x_dtype = T.dtype(hidden_states.dtype)
        wv_dtype = T.dtype(weight_value.dtype) if weight_value is not None else T.bfloat16
        inference_l2_cache_ctrl = (
            "NORMAL_LV"
            if (
                hidden_size == 5120
                and hidden_states.dtype == torch.bfloat16
                and not save_for_backward
                and weight_value is None
                and not inplace
                and num_vec_cores == 56
                and tokens in (6, 96, 132, 192, 288, 384)
                and (image_token_mask is None or tokens == 384)
            )
            else "NOTALLOC_KEEP"
        )

        key = (
            hidden_size,
            hc_mult,
            float(eps),
            float(clamp_value),
            bool(save_for_backward),
            image_token_mask is not None,
            weight_value is not None,
            x_dtype,
            wv_dtype,
            inplace,
            num_vec_cores,
            inference_l2_cache_ctrl,
        )
        kernel = self._compiled.get(key)
        if kernel is None:
            with self._lock:
                kernel = self._compiled.get(key)
                if kernel is None:
                    kernel = self._compiled[key] = get_engram_gate_fwd_kernel_asc(
                        hidden_size,
                        float(eps),
                        hidden_size**-0.5,
                        float(clamp_value),
                        hc_mult,
                        bool(save_for_backward),
                        image_token_mask is not None,
                        weight_value is not None,
                        x_dtype,
                        wv_dtype,
                        inplace,
                        num_vec_cores,
                        inference_l2_cache_ctrl,
                    )

        # Disabled statistics are passed as None, not as the empty tensors the
        # framework allocated for the call's output slots: the kernel declares
        # those parameters with their full shapes and never writes them.
        with torch.npu.device(hidden_states.device):
            kernel(
                hidden_states,
                kv,
                weight_xk_fused,
                weight_value,
                image_token_mask,
                None if inplace else output,
                dot_out if save_for_backward else None,
                gate_score if save_for_backward else None,
                rstd_x if save_for_backward else None,
                rstd_kv if save_for_backward else None,
            )
