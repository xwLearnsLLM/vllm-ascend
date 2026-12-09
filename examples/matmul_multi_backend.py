"""One public call, three backends: flashinfer.matmul on CANN, Ascend C and Triton.

    python examples/matmul_multi_backend.py
    python examples/matmul_multi_backend.py --soc A5     # what another chip would pick

``gemm.matmul`` is the operator every execution backend implements against the
same contract, so this is where one interface over many backends is visible end
to end: the same call, the same tensors, three implementations, and a routing
decision that explains itself.

Listing and routing read declarations only -- no NPU, no allocation, no kernel.
Execution needs a machine whose SoC the implementations declare, and the Ascend
C backend additionally needs its AOT package built. A backend that cannot run
here prints why and the script exits non-zero, so a run that executed nothing is
never mistaken for a pass. Nothing is timed and no performance claim is made.

Inputs, the independent FP64 CPU reference and the tolerance all come from the
operator author's flashinfer/operators/gemm/matmul/cases.py, so this file holds
no test data and no magic numbers of its own.
"""

import argparse

OP = "gemm.matmul"
SOC_ALIASES = {"A2": "Ascend910B", "A3": "Ascend910C", "A5": "Ascend950"}


def print_detail(error, prefix):
    """Print the whole diagnostic: the elimination reasons follow the first line."""
    for line in str(error).splitlines():
        if line.strip():
            print(prefix + line.strip())


def implementations():
    """Every declared implementation of OP, straight from the registry."""
    from flashinfer.runtime import get_global_registry

    return sorted(get_global_registry().descriptors(OP), key=lambda d: d.kernel_id)


def show_implementations(descriptors):
    print("registered implementations of " + OP)
    for descriptor in descriptors:
        socs = ",".join(descriptor.capability.soc_models) if descriptor.capability else "-"
        print(
            "  %-48s backend=%-8s compile=%-5s soc=%s"
            % (descriptor.kernel_id, descriptor.backend.value, descriptor.compile_mode.value, socs)
        )


def show_routing(soc):
    """Who wins on this chip and why every other candidate lost."""
    from flashinfer.runtime import DispatchError, HardwareSignature, InputSignature, dispatch

    request = InputSignature(
        OP,
        dtypes=("bfloat16",) * 3,
        shapes=((16, 16),) * 3,
        physical_layouts=("ND",) * 3,
        specializations=(("tensor_contract", "supported"),),
    )
    print("\nrouting on %s with backend=auto" % soc)
    try:
        decision = dispatch(request, HardwareSignature(soc, 32), backend="auto")
    except DispatchError as error:
        print("  no candidate")
        print_detail(error, "    ")
        return None
    print("  selected %s" % decision.kernel_id)
    print("  reason   %s" % (decision.reason or "-"))
    for report in decision.reports:
        print(
            "  %-6s %-48s %s"
            % ("accept" if report.accepted else "reject", report.kernel_id, "; ".join(report.reasons) or "-")
        )
    return decision


def run_every_backend(descriptors, device):
    """Same tensors into every declared backend, each checked against the author's reference."""
    import torch
    import torch_npu  # noqa: F401  # registers torch.npu

    import flashinfer
    from flashinfer.jit.discovery import AotMissingError
    from flashinfer.operators.gemm.matmul import cases
    from flashinfer.runtime import DispatchError

    torch.npu.set_device(device)
    ((atol, rtol),) = cases.TOLERANCES
    executed = []
    print("\nexecution (atol=%g rtol=%g, from the author's cases.py)" % (atol, rtol))
    for configuration in cases.CASE_PARAMETERS:
        (a, b), options, expected = cases.sample(torch, torch_npu, **configuration)
        shape = "%(m)dx%(k)dx%(n)d" % configuration
        for descriptor in descriptors:
            backend = descriptor.backend.value
            try:
                out = flashinfer.matmul(a, b, backend=backend, **options)
            except (DispatchError, AotMissingError) as error:
                print("  %-8s %-12s unavailable" % (backend, shape))
                print_detail(error, "      ")
                continue
            torch.testing.assert_close(out.double().cpu(), expected, atol=atol, rtol=rtol)
            print("  %-8s %-12s OK  %s" % (backend, shape, descriptor.kernel_id))
            executed.append(backend)
    return executed


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--soc", help="explain routing for another chip: A2, A3, A5 or the full SoC name")
    parser.add_argument("--device", type=int, default=0, help="NPU device index")
    parser.add_argument("--list-only", action="store_true", help="list and explain, never execute")
    arguments = parser.parse_args()

    from flashinfer.runtime import current_hardware

    descriptors = implementations()
    show_implementations(descriptors)

    local = current_hardware().soc_model
    soc = SOC_ALIASES.get(arguments.soc, arguments.soc) if arguments.soc else local
    decision = show_routing(soc)

    if arguments.list_only:
        return 0
    if soc != local:
        print("\nNOT EXECUTED: asked about %s, this machine is %s" % (soc, local))
        return 1
    if decision is None:
        # The rejections are already printed above; repeating them per backend
        # and per case would bury the one line that matters.
        print("\nNOT EXECUTED: no implementation of %s is routable on %s" % (OP, local))
        return 1
    executed = run_every_backend(descriptors, arguments.device)
    if not executed:
        print("\nNOT EXECUTED: no declared backend can run on %s" % local)
        return 1
    print("\nOK: %d of %d backends executed and matched" % (len(set(executed)), len(descriptors)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
