"""Compile and launch the fused W13 kernel on the caller's TorchNPU stream."""

from threading import Lock

from flashinfer import config
from flashinfer.catlass_dsl._launcher import PreparedLaunch


class GroupedMatmulSituQuantRunner:
    def __init__(self):
        self._compiled = {}
        self._lock = Lock()

    def __call__(self, x, weight, weight_scale, x_scale, group_list, output, output_scale, *, group_list_type):
        import torch
        import torch_npu

        if config.jit_disabled():
            raise RuntimeError("grouped_matmul_situ_quant requires CATLASS DSL JIT")
        from catlass import tla
        from catlass.tla.runtime import from_dlpack

        from .kernels import grouped_matmul_situ_quant

        c0 = {0: 0, 2: 0, 29: 32, 50: 16}[int(torch_npu.get_npu_format(weight))]
        if weight.shape[1] == 1792:
            weight = weight.transpose(1, 2)
            weight_scale = weight_scale.transpose(1, 2)
        key = (x.device, c0, group_list_type)
        tensors = (x, x_scale, weight, weight_scale, output, output_scale, group_list)

        def bind(tensor, dtype):
            return from_dlpack(
                tensor, layout_tag=tla.arch.VectorLayout, origin_shape=(tensor.numel(),), element_type=dtype
            ).mark_layout_dynamic()

        with torch.npu.device(x.device):
            args = (
                bind(x.view(torch.int8), tla.Float8E4M3FN),
                bind(x_scale.view(torch.int8), tla.Float8E8M0),
                bind(weight.view(torch.int8), tla.Int8),
                bind(weight_scale.view(torch.int8), tla.Float8E8M0),
                bind(output.view(torch.int32), tla.Int32),
                bind(output_scale.view(-1).view(torch.int32), tla.Int32),
                bind(group_list, tla.Int64),
            )
            launch = self._compiled.get(key)
            if launch is None:
                with self._lock:
                    launch = self._compiled.get(key)
                    if launch is None:
                        compiled = tla.compile(
                            grouped_matmul_situ_quant, *args, group_list_type == 0, c0, options="--npu-arch 3510"
                        )
                        launch = self._compiled[key] = PreparedLaunch(compiled)
            cores = int(torch.npu.get_device_properties(x.device).cube_core_num)
            if cores < 1:
                raise RuntimeError("No Cube cores available for grouped_matmul_situ_quant")
            # Each expert has 24 independent 128-column tiles, even in the smallest schedule.
            launch(args, tensors, block_num=min(cores, group_list.numel() * 24))


run = GroupedMatmulSituQuantRunner()
