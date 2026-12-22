# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""Device capabilities shared by the 950 attention launchers."""

from dataclasses import dataclass
from functools import lru_cache

import torch


@dataclass(frozen=True)
class AttentionDevice:
    cube_cores: int
    vector_cores: int
    l2_bytes: int
    compile_options: str

    @property
    def mixed_blocks(self):
        # These kernels pair each Cube block with two Vector sub-blocks.
        return min(self.cube_cores, self.vector_cores // 2)


@lru_cache(maxsize=None)
def attention_device(device):
    props = torch.npu.get_device_properties(device)
    # 950 uses the 3510 CATLASS ISA. The model name is read from the device
    # so new 950 variants share the target without a per-SKU table.
    if not props.name.startswith("Ascend950"):
        raise ValueError(f"CATLASS attention requires an Ascend 950 device, got {props.name}")
    info = AttentionDevice(
        props.cube_core_num, props.vector_core_num, getattr(props, "L2_cache_size", 0), "--npu-arch 3510"
    )
    if info.mixed_blocks < 1:
        raise RuntimeError(f"NPU {device} reports no resident Cube/Vector block capacity")
    return info
