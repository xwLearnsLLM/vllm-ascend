"""Device model and topology detection for LightningIndexer dispatch."""

from functools import lru_cache


@lru_cache(maxsize=64)
def device_sku(device):
    import torch

    if torch.device(device).type != "npu":
        return ""
    return torch.npu.get_device_name(device).partition("_")[0]


@lru_cache(maxsize=64)
def _device_topology_cached(dev_index):
    import torch

    dev = torch.device("npu", dev_index)
    props = torch.npu.get_device_properties(dev)
    cube_cores = max(1, int(getattr(props, "cube_core_num", 32) or 32))
    vec_cores = max(1, int(getattr(props, "vector_core_num", cube_cores * 2) or cube_cores * 2))
    is_pr = device_sku(dev) == "Ascend950PR"
    return cube_cores, vec_cores, is_pr


def device_topology(device):
    """Return ``(cube_core_num, vector_core_num, is_pr)`` for an NPU device."""
    import torch

    dev = torch.device(device)
    if dev.type != "npu":
        return 32, 64, False
    idx = torch.npu.current_device() if dev.index is None else int(dev.index)
    return _device_topology_cached(idx)
