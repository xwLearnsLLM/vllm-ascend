"""Select Step5 sparse tiles and submit a static CATLASS specialization.

Ported from step-kernel atten_prologue sparse_step5.
"""

from collections import OrderedDict
from threading import Lock

from flashinfer import config
from flashinfer.catlass_dsl._launcher import PreparedLaunch


def _aligned_rows(tokens, tiles=1):
    return ((tokens + tiles * 16 - 1) // (tiles * 16)) * 16


def _sparse_tiling(tokens, mixed_rope, wide_ub):
    from .kernels import PrologueTiling

    if not tokens:
        return PrologueTiling()
    max_bm = 192
    if tokens > 1024 and wide_ub:
        max_bm = 224 if tokens <= 8192 or mixed_rope else 240
    tiles = (tokens + max_bm - 1) // max_bm
    return PrologueTiling(bm=_aligned_rows(tokens, tiles))


def _weight_format(weight, rows, device):
    import torch
    import torch_npu

    if tuple(weight.shape) != (rows, 4096) or weight.dtype != torch.bfloat16 or weight.device != device:
        raise ValueError("projection weight requires BF16 [%d,4096] on x.device" % rows)
    fmt = torch_npu.get_npu_format(weight)
    if fmt not in (2, "ND", 29, "FRACTAL_NZ") or not weight.is_contiguous() or weight.data_ptr() % 32:
        raise ValueError("projection weight requires aligned contiguous ND or native FRACTAL_NZ")
    nz = fmt in (29, "FRACTAL_NZ")
    if nz and (weight.storage_offset() != 0 or weight._base is not None):
        raise ValueError("FRACTAL_NZ weight must be an allocation root")
    return nz


class GbsaPrologRunner:
    def __init__(self, _descriptor):
        self._compiled = OrderedDict()
        self._lock = Lock()

    def __call__(
        self,
        x,
        weight,
        score_weight,
        q_norm,
        k_norm,
        iq_norm,
        ik_norm,
        ik_bias,
        cos,
        sin,
        index_cos,
        index_sin,
        positions,
        slots,
        query_start_loc,
        seq_lens,
        ring_base,
        mean,
        ring,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        *,
        capacity,
        eps,
        index_eps,
        zero_centered,
        index_zero_centered,
    ):
        import torch
        import torch_npu

        if config.jit_disabled():
            raise RuntimeError("Step5 GBSA prologue requires CATLASS DSL JIT")
        weight_nz = _weight_format(weight, 5008, x.device)
        score_nz = _weight_format(score_weight, 4, x.device)
        if any(
            t.data_ptr() % 32
            for t in (weight, score_weight, cos, sin, index_cos, index_sin, k_cache, v_cache, mean, ring)
        ):
            raise ValueError("weights, rotary tables, caches, mean and ring require 32-byte alignment")
        plain = (
            x,
            q_norm,
            k_norm,
            iq_norm,
            ik_norm,
            ik_bias,
            cos,
            sin,
            index_cos,
            index_sin,
            positions,
            slots,
            query_start_loc,
            seq_lens,
            ring_base,
            mean,
            ring,
            k_cache,
            v_cache,
            k_scale,
            v_scale,
        )
        if any(torch_npu.get_npu_format(t) not in (0, 2, "NCHW", "ND") for t in plain):
            raise ValueError("all tensors except the projection weights require plain storage")

        t = x.size(0)
        if not t:
            return (
                x.new_empty((t, 16, 192)),
                torch.empty((t, 1, 4, 256), dtype=torch.float8_e4m3fn, device=x.device),
                x.new_empty((t, 1, 256)),
                x.new_empty((t, 1, 256)),
                torch.empty((t, 1, 4), dtype=torch.float32, device=x.device),
                x.new_empty((t, 16)),
            )

        try:
            from catlass import tla  # noqa: F401
        except ModuleNotFoundError as error:
            if error.name != "catlass":
                raise
            raise RuntimeError("Install the 'catlass-dsl' extra to use the Step5 GBSA prologue") from error

        from .kernels import prepare

        x = x.contiguous()
        positions = positions.contiguous()
        q_norm, k_norm = q_norm.contiguous(), k_norm.contiguous()
        iq_norm, ik_norm, ik_bias = iq_norm.contiguous(), ik_norm.contiguous(), ik_bias.contiguous()
        device_name = torch.npu.get_device_name(x.device)
        tiling = _sparse_tiling(t, cos.dtype != index_cos.dtype, t > 1024 and device_name.startswith("Ascend950PR"))
        # Main K/V are not returned. Dummy destinations keep the kernel ABI while
        # store_bf16=False compiles the BF16 cache write out.
        dummy = positions
        (compiled, _), views, tensors, output = prepare(
            x,
            weight,
            score_weight,
            q_norm,
            k_norm,
            iq_norm,
            ik_norm,
            ik_bias,
            cos,
            sin,
            index_cos,
            index_sin,
            positions,
            slots,
            query_start_loc,
            seq_lens,
            ring_base,
            dummy,
            dummy,
            mean,
            ring,
            capacity,
            eps,
            index_eps,
            0.5,
            tiling=tiling,
            merged=True,
            model_outputs=True,
            main_bias=float(zero_centered),
            index_q_bias=float(index_zero_centered),
            summary_slots=slots,
            fp8_buffers=(k_cache, v_cache, k_scale, v_scale),
            store_bf16=False,
        )
        # FRACTAL_NZ keeps the logical ND shape and stride, so the launch cache
        # must record the packed layout separately from tensor metadata.
        signature = (
            x.device,
            tiling,
            float(eps),
            float(index_eps),
            float(zero_centered),
            float(index_zero_centered),
            int(capacity),
            bool(weight_nz),
            bool(score_nz),
            int(mean.size(1)),
            tuple((tuple(tensor.shape), tensor.stride(), tensor.dtype) for tensor in tensors),
        )
        with self._lock:
            launch = self._compiled.get(signature)
            if launch is None:
                launch = self._compiled[signature] = PreparedLaunch(compiled)
                if len(self._compiled) > 128:
                    self._compiled.popitem(last=False)
            else:
                self._compiled.move_to_end(signature)
        cores = torch.npu.get_device_properties(x.device).cube_core_num
        launch(views, tensors, block_num=cores)
        q_out, _, _, iq, ik, iz, head_weights, gate_out = output
        stream = torch.npu.current_stream(x.device)
        for tensor in tensors:
            tensor.record_stream(stream)
        # Torch custom ops reject outputs that alias each other. The packed
        # [index_k | z] buffer is split into independent tensors here.
        return q_out, iq, ik.clone(), iz.clone(), head_weights, gate_out
