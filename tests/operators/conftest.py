"""Device/build setup stays outside public-API numerical tests."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


@pytest.fixture(scope="session")
def device_runtime():
    import torch
    import torch_npu

    if not torch.npu.is_available():
        pytest.fail("operator accuracy tests require an available NPU")
    torch.npu.set_device(int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    return torch, torch_npu


@pytest.fixture
def npu_runtime(device_runtime):
    torch, torch_npu = device_runtime
    # TorchNPU exposes a setter here; its option API supplies the previous value.
    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    assert previous in (b"enable", b"disable"), "cannot preserve the NPU internal-format option"
    torch.npu.config.allow_internal_format = True
    try:
        yield torch, torch_npu
    finally:
        torch.npu.set_option({"ALLOW_INTERNAL_FORMAT": previous.decode("ascii")})


def _prepare_local_aot(root, target=None):
    from flashinfer.aclnn.build import build_adapter
    from flashinfer.aot.build import build_production_packages
    from flashinfer.runtime import Backend, current_hardware, get_global_registry

    release = os.environ.get("FLASHINFER_OPERATOR_TEST_RELEASE")
    adapter = os.environ.get("FLASHINFER_OPERATOR_TEST_ADAPTER")
    if release is None:
        release = root / "release"
        target = target or current_hardware().soc_model
        kernel_ids = tuple(
            d.kernel_id
            for d in get_global_registry().descriptors()
            if d.backend == Backend.ASCENDC and d.target_soc == target
        )
        assert kernel_ids, "the local SoC has no registered production AOT implementation"
        build_production_packages(
            kernel_ids=kernel_ids,
            output_dir=release,
            cache_dir=os.environ.get("FLASHINFER_AOT_CACHE_DIR", root / "cache"),
        )
    if adapter is None:
        adapter = root / "adapter"
        build_adapter(adapter)
    return {"FLASHINFER_AOT_PATHS": str(release), "FLASHINFER_ACLNN_ADAPTER_PATH": str(adapter)}


@pytest.hookimpl(tryfirst=True)
def pytest_runtestloop(session):
    if (
        session.testsfailed
        or session.config.option.collectonly
        or not any("aot_runtime" in item.fixturenames for item in session.items)
    ):
        return
    from flashinfer.ascendc import load_contract
    from flashinfer.jit.discovery import AotMissingError, AotPackageIndex
    from flashinfer.operators.implementation import implementations
    from flashinfer.operators.testing import vendor_directory, vendor_search_path
    from flashinfer.runtime import current_hardware

    # CANN snapshots vendor search paths on its first operator, including CANN
    # operators from earlier tests in the same process. Prepare before test one.
    temporary = TemporaryDirectory(prefix="flashinfer-operator-tests-")
    session.config.add_cleanup(temporary.cleanup)
    root = Path(temporary.name)
    soc = session.config.getoption("--soc")
    if soc in (None, "auto", "all"):
        soc = current_hardware().soc_model
    release = _prepare_local_aot(root, soc)
    session.config._flashinfer_operator_release = release
    index = AotPackageIndex(roots=release["FLASHINFER_AOT_PATHS"].split(os.pathsep))
    vendors = []
    for impl in implementations(backend="ascendc"):
        if impl.native.target_soc != soc:
            continue
        descriptor, _, spec = load_contract(impl.kernel_id)
        try:
            match = index.find(spec, descriptor=descriptor, target_soc=soc)
        except AotMissingError:
            continue  # A supplied subset is valid. Its requested kernels must still load.
        vendors.append(vendor_directory(match, root))
    environment = pytest.MonkeyPatch()
    session.config.add_cleanup(environment.undo)
    environment.setenv("ASCEND_CUSTOM_OPP_PATH", vendor_search_path(vendors, replace={Path(p).name for p in vendors}))


@pytest.fixture(scope="session")
def local_aot_release(device_runtime, request, tmp_path_factory):
    release = getattr(request.config, "_flashinfer_operator_release", None)
    return release if release is not None else _prepare_local_aot(tmp_path_factory.mktemp("operator-accuracy-aot"))


@pytest.fixture
def aot_runtime(local_aot_release, monkeypatch):
    for name, value in local_aot_release.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "1")
    monkeypatch.setenv("FLASHINFER_NPU_TUNING_DB", "")


def public_cases(op, *, backend="ascendc"):
    """pytest params for one operator: every declared case of every implementation.

    ``aot_params`` already carries each implementation's ``requires_soc`` and
    ``real_compile`` marks, so a per-operator script inherits its own hardware
    gating without restating it. The case list comes from the author's
    ``cases.py``; an implementation may narrow it through ``parameters_for``.
    """
    from flashinfer.operators.catalog import cases_module
    from flashinfer.operators.pytest_support import aot_params
    from flashinfer.operators.testing import case_parameters

    params = []
    for param in aot_params(op, backend=backend):
        (impl,) = param.values
        for index, configuration in enumerate(case_parameters(cases_module(op), impl.kernel_id)):
            params.append(pytest.param(configuration, marks=param.marks, id=f"{param.id}-case{index}"))
    if not params:
        raise AssertionError("no declared implementation or numerical case for %s on backend %s" % (op, backend))
    return params


def check_public_case(npu_runtime, op, configuration, *, backend=None):
    """Call the exported public entry and compare every output to the golden.

    The call is the default route, not a pinned kernel id: that is the path a
    caller actually takes. Tolerances are the author's, per output and
    optionally per case; ``atol == rtol == 0`` additionally demands the exact
    dtype, and a typed public call must hand back ND storage.
    """
    from importlib import import_module

    import flashinfer
    from flashinfer.operators.catalog import cases_module, definition
    from flashinfer.operators.testing import (
        case_output_count,
        case_tolerances,
        comparison_values,
        is_void_mutation,
        run_void_mutation,
    )

    torch, torch_npu = npu_runtime
    operator = definition(op)
    if operator.public_entry:
        if operator.model:
            call = getattr(getattr(flashinfer, operator.model), operator.name)
        else:
            module, name = operator.public_entry.split(":")
            call = getattr(flashinfer, name, getattr(import_module(module), name))
    else:
        # A model-owned operator is reachable only through its own namespace,
        # so this is the call a user actually writes: flashinfer.<model>.<name>.
        owner = getattr(flashinfer, operator.model) if operator.model else flashinfer
        call = getattr(owner, operator.name)
    cases = cases_module(op)
    args, options, expected = cases.sample(torch, torch_npu, **configuration)
    if backend is not None:
        # Without this the default route decides, which stops testing the
        # backend the script is named after as soon as a second one is declared.
        options = dict(options, backend=backend)
    if is_void_mutation(operator, cases):
        run_void_mutation(torch, call, cases, args, options, expected)
        return
    count = case_output_count(operator, cases, configuration)
    actual = call(*args, **options)
    tolerances = case_tolerances(cases, configuration)[:count]
    if count == 1:
        actual, expected = (actual,), (expected,)
    else:
        actual, expected = tuple(actual)[:count], tuple(expected)[:count]
    assert len(actual) == len(expected) == len(tolerances)
    for index, (output, golden, (atol, rtol)) in enumerate(zip(actual, expected, tolerances)):
        if operator.schema:
            assert torch_npu.get_npu_format(output) == 2  # Typed public calls allocate ND outputs.
        if output is None or golden is None:
            assert output is None and golden is None, f"output {index} must be None exactly when its golden is None"
            continue
        if atol == rtol == 0:
            assert output.dtype == golden.dtype
        output, golden = comparison_values(cases, index, output, golden)
        torch.testing.assert_close(output, golden, atol=atol, rtol=rtol)
