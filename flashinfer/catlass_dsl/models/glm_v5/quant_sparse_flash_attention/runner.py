"""Adapt the public QSFA contract to one CATLASS DSL mixed kernel."""

from flashinfer import config
from flashinfer.catlass_dsl.models.glm_v5._attention_cores import attention_cores
from flashinfer.runtime.targets import canonical_soc_model


class Runner:
    def __init__(self, descriptor):
        self.kernel_id = descriptor.kernel_id

    def __call__(
        self,
        query,
        kv,
        sparse_indices,
        block_table,
        kv_lengths,
        cu_seqlens_q,
        topk_lengths,
        sinks,
        attention_out,
        softmax_lse,
        *,
        softmax_scale,
        sparse_mode,
        return_softmax_lse,
    ):
        import torch

        if config.jit_disabled():
            raise RuntimeError(f"{self.kernel_id} requires CATLASS DSL JIT")
        if query.device.type != "npu" or canonical_soc_model(torch.npu.get_device_name(query.device)) != "Ascend950":
            raise ValueError("quant_sparse_flash_attention requires Ascend950")
        try:
            from flashinfer.catlass_dsl.models.glm_v5._paged_kv import base_kv

            from .kernels import attend
            from .qsfa_uniform_partition import query_partition
        except ModuleNotFoundError as error:
            if error.name != "catlass":
                raise
            raise RuntimeError("Install the catlass-dsl extra to run quant_sparse_flash_attention") from error

        with torch.npu.device(query.device):
            offsets, span = query_partition(cu_seqlens_q, kv_lengths, query.shape[0])
            pool = base_kv(kv)
            cube_cores, _ = attention_cores(torch.npu, query.device)
            attend(
                query,
                pool,
                sparse_indices,
                block_table,
                kv_lengths,
                offsets,
                span,
                topk_lengths,
                sinks,
                attention_out,
                softmax_lse if return_softmax_lse else None,
                softmax_scale,
                causal=sparse_mode == 3,
                cube_cores=cube_cores,
            )
