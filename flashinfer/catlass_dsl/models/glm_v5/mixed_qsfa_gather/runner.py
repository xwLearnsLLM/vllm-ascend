"""Adapt the public fused gather + QSFA contract to the CATLASS DSL kernel."""

from flashinfer import config
from flashinfer.runtime.targets import canonical_soc_model


class Runner:
    def __init__(self, descriptor):
        self.kernel_id = descriptor.kernel_id

    def __call__(
        self,
        query,
        hot_kv,
        miss_host_physical_rows,
        miss_device_physical_rows,
        host_kv,
        miss_counts,
        attention_out,
        *,
        host_device_address,
        host_rows,
        softmax_scale,
        sparse_mode,
        decode_batch,
    ):
        import torch

        if config.jit_disabled():
            raise RuntimeError(f"{self.kernel_id} requires CATLASS DSL JIT")
        if query.device.type != "npu" or canonical_soc_model(torch.npu.get_device_name(query.device)) != "Ascend950":
            raise ValueError("mixed_qsfa_gather requires Ascend950")
        if attention_out.device != query.device or not attention_out.is_contiguous():
            raise ValueError("mixed_qsfa_gather requires a contiguous output on the query device")
        try:
            from .kernels import run_full_miss_fused
        except ModuleNotFoundError as error:
            if error.name != "catlass":
                raise
            raise RuntimeError("Install the catlass-dsl extra to run mixed_qsfa_gather") from error
        with torch.npu.device(query.device):
            result = run_full_miss_fused(
                query,
                host_device_address,
                host_rows,
                hot_kv,
                miss_host_physical_rows,
                miss_device_physical_rows,
                softmax_scale=softmax_scale,
                miss_counts=miss_counts,
                sparse_mode=sparse_mode,
                decode_batch=decode_batch,
            )
            attention_out.copy_(result)
