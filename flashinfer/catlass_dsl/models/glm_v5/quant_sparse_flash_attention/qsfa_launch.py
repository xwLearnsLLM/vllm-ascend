"""Bind QSFA tensors and queue launches on the caller's TorchNPU stream."""

from threading import Lock

import torch_npu
from catlass import tla

from flashinfer.catlass_dsl._launcher import PreparedLaunch
from flashinfer.catlass_dsl.models.glm_v5._capture import launch_owners
from flashinfer.catlass_dsl.models.glm_v5._paged_kv import bind_tensor

_compile_lock = Lock()


def launch_args(cache, key, kernel, tensors, scalars, constants, arch, limit=None):
    buffers = tuple(bind_tensor(t) for t in tensors)
    args = (*buffers, *scalars)
    key = (tensors[0].device.index, tuple((t.dtype, len(b.shape)) for t, b in zip(tensors, buffers)), key)
    launch = cache.get(key)
    if launch is None:
        if torch_npu.npu.is_current_stream_capturing():
            raise RuntimeError("Warm up GLM sparse attention with these shapes and options before capture")
        with _compile_lock:
            launch = cache.get(key)
            if launch is None:
                compiled = tla.compile(kernel, *args, *constants, options=arch)
                if limit is not None and len(cache) >= limit:
                    cache.clear()
                launch = cache[key] = PreparedLaunch(compiled)
    return launch, (args, launch_owners(tensors))
