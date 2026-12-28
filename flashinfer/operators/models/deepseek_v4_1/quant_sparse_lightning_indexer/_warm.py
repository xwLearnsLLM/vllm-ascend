# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""QSLI-specific lookup of ordinary dispatch entries. No live tensors in this map."""

import os

from flashinfer.runtime.dispatch import operator_runner_profiles
from flashinfer.runtime.hardware import current_hardware
from flashinfer.runtime.registry import get_global_registry
from flashinfer.runtime.runner import _argument_profile
from flashinfer.tuning import store as tuning_store

# A compact signature maps only to the framework's immutable argument key.
# The active registry owns every runner and decides when to evict it.
_keys = {}

_last_check = None


def _profiles(registry, op, hardware):
    """Cache the result of a successful framework check for the same live group.

    Never write the registry. A different policy, profile group, hardware or
    registry revision forces the ordinary context check. Only absolute default
    tuning paths are eligible so no working directory can affect resolution.
    """
    global _last_check
    selector = (op, None, None)
    group = registry._operator_runner_profiles.get(selector)
    if group is None:
        return None
    env = getattr(os.environ, "_data", None)
    if type(env) is not dict or env is not getattr(getattr(os, "environb", None), "_data", None):
        return None
    # Respect the framework's opt-outs even when an earlier call was cached.
    if (
        env.get(b"FLASHINFER_NPU_DISABLE_FASTPATH") == b"1"
        or env.get(b"FLASHINFER_NPU_VALIDATE_VALUES") == b"1"
        or env.get(b"FLASHINFER_NPU_FASTPATH_QUERY_FORMATS") == b"1"
    ):
        return None
    home = env.get(b"HOME")
    if (
        not isinstance(home, bytes)
        or not home.startswith(b"/")
        or env.get(b"FLASHINFER_NPU_BACKEND") is not None
        or env.get(b"FLASHINFER_NPU_DISABLE_DISPATCH_CACHE") is not None
        or env.get(b"FLASHINFER_NPU_DISPATCH_ORDER") is not None
        or env.get(b"FLASHINFER_NPU_ALLOW_CUSTOM_KERNELS") is not None
        or env.get(b"FLASHINFER_NPU_JIT_DISABLE") is not None
        or env.get(b"FLASHINFER_NPU_TUNING_DB") is not None
        or env.get(b"XDG_CACHE_HOME") is not None
    ):
        return operator_runner_profiles(registry, selector, hardware)
    stamp = (home, hardware, registry.revision, tuning_store._revision, tuning_store._RELEASE_DATA_ROOT)
    previous = _last_check
    if previous is not None and previous[0] is group[0] and previous[1] == stamp:
        return group[1]
    profiles = operator_runner_profiles(registry, selector, hardware)
    if profiles is group[1]:
        _last_check = group[0], stamp
    return profiles


def cached_tensor_runner(op, tensors, encode, torch):
    """Return an already admitted runner for a plain, default QSLI call."""
    registry = get_global_registry()
    profiles = _profiles(registry, op, current_hardware())
    if not profiles:
        return None
    try:
        if (
            torch.overrides.has_torch_function(tensors)
            or torch.utils._python_dispatch.is_in_torch_dispatch_mode()
            or torch.npu.is_current_stream_capturing()
        ):
            return None
        sig = encode(*tensors)
    except RuntimeError:
        return None
    if sig is None:
        return None
    key = _keys.get(sig)
    if key is None:
        # Store only the canonical argument key. Every call still checks
        # membership in the active registry, including profile evictions.
        profile = _argument_profile(tensors, None)
        if profile is None:
            return None
        key = (profile, (), None)
        if len(_keys) >= 128:
            _keys.pop(next(iter(_keys)), None)
        _keys[sig] = key
    hit = profiles.get(key)
    return hit[1] if hit else None
