"""Chip scope and route isolation for every test; no NPU or Torch at import time.

Collection alone sees all target SoCs. A run narrows to the local chip and
deselects the rest rather than silently passing them, and the terminal
summary says how many went unverified.
"""

import os
import pytest

from flashinfer.runtime.dispatch import clear_dispatch_cache
from flashinfer.runtime.targets import GENERAL_ASCEND_SOCS, canonical_soc_model


def _soc_scope(value):
    aliases = {"a2": "Ascend910B", "a3": "Ascend910C", "a5": "Ascend950", "all": "all", "auto": "auto"}
    if value.lower() in aliases:
        return aliases[value.lower()]
    return canonical_soc_model(value)


def pytest_addoption(parser):
    parser.addoption(
        "--soc",
        type=_soc_scope,
        metavar="auto|all|A2|A3|A5|SOC",
        help="Run tests for the local chip by default. Collection alone defaults to all target SoCs.",
    )


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    requirements = {}
    for item in items:
        for marker in item.iter_markers("requires_soc"):
            if not marker.args or not set(marker.args).issubset(GENERAL_ASCEND_SOCS):
                raise pytest.UsageError(f"{item.nodeid}: requires_soc needs explicit canonical SoC names")
            requirements.setdefault(item, set(GENERAL_ASCEND_SOCS)).intersection_update(marker.args)
    target = config.getoption("--soc")
    if target is None:
        if config.getoption("collectonly") or not requirements:
            return
        target = "auto"
    if target == "all":
        return
    if target == "auto":
        from flashinfer.runtime import current_hardware

        target = current_hardware().soc_model
        if target not in GENERAL_ASCEND_SOCS:
            raise pytest.UsageError("--soc=auto requires a visible supported NPU; use --soc=all for host-only tests")
    selected, incompatible = [], []
    for item in items:
        (incompatible if item in requirements and target not in requirements[item] else selected).append(item)
    if incompatible:
        config.hook.pytest_deselected(items=incompatible)
    items[:] = selected
    config._flashinfer_soc_scope = (target, len(incompatible))


def pytest_runtestloop(session):
    # CANN snapshots custom vendors on device initialization. The operators
    # tryfirst hook publishes the selected AOT packages before this hook runs.
    target = session.config.getoption("--soc")
    if target in (None, "auto", "all") or session.config.getoption("collectonly"):
        return
    _select_device()
    from flashinfer.runtime import current_hardware

    actual = current_hardware().soc_model
    if actual != target:
        raise pytest.UsageError(
            f"--soc selects {target}; local device is {actual}. Use --collect-only to inspect another chip's cases."
        )


def pytest_terminal_summary(terminalreporter, config):
    scope = getattr(config, "_flashinfer_soc_scope", None)
    if scope is not None:
        target, count = scope
        terminalreporter.write_line(f"SoC scope: {target}; {count} incompatible-chip tests deselected (not verified).")


def pytest_sessionstart(session):
    if session.config.getoption("--soc") in (None, "auto", "all") and not session.config.getoption("collectonly"):
        _select_device()


def _select_device():
    """Opt in to a free test device without hiding any visible devices."""
    value = os.environ.get("FLASHINFER_TEST_NPU_DEVICE")
    if value is not None:
        import torch
        import torch_npu  # noqa: F401

        index = int(value)
        if not 0 <= index < torch.npu.device_count():
            raise ValueError("FLASHINFER_TEST_NPU_DEVICE is outside the visible device range")
        torch.npu.set_device(index)


@pytest.fixture(autouse=True)
def _clean_dispatch_cache():
    clear_dispatch_cache()
    yield
    clear_dispatch_cache()
