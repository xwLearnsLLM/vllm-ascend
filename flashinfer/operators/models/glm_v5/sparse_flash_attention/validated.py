# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Validate GLM V5 logical indices before any indexed KV access."""


def validate_values(arguments):
    """Use device validation for NPU execution and a CPU reference for parity tests."""
    q = arguments["query"]
    if q.device.type == "npu":
        from flashinfer.catlass_dsl.models.glm_v5.sparse_flash_attention.runner import validate_on_device

        return validate_on_device(arguments)

    import torch

    batch, seq = q.shape[:2]
    table = arguments["block_table"]
    lengths = arguments["actual_seq_lengths_kv"]
    capacity = table.shape[1] * 128 if table is not None else arguments["key"].shape[1]
    lengths = [capacity] * batch if lengths is None else lengths.tolist()
    if any(length < 0 or length > capacity for length in lengths):
        raise ValueError("actual_seq_lengths_kv values exceed the storage capacity")
    for b, length in enumerate(lengths):
        rows = arguments["sparse_indices"][b, :, 0]
        if ((rows < -1) | (rows >= length)).any():
            raise ValueError("sparse_indices contains an out-of-range KV block")
        if ((rows[:, :-1] == -1) & (rows[:, 1:] != -1)).any():
            raise ValueError("sparse_indices must place all -1 padding after valid indices")
        for start in range(0, seq, 256):
            chunk = rows[start : start + 256]
            visible = (torch.arange(start, start + len(chunk)) + (length - seq + 1)).clamp_min(0)
            if (chunk >= visible[:, None]).any() or ((chunk >= 0).sum(dim=-1) > visible).any():
                raise ValueError(
                    "Ascend950 CATLASS SFA needs a prefix of at most the visible length, containing only visible KV indices"
                )
        if table is not None:
            used = table[b, : (length + 127) // 128]
            if ((used < 0) | (used >= arguments["key"].shape[0])).any():
                raise ValueError("block_table contains an out-of-range physical KV block")
