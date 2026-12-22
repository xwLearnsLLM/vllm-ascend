"""Cold requests yield identical results for the functional and out replay."""

from functools import lru_cache

from .model_inputs import model_inputs
from .reference import benchmark_outputs


@lru_cache(maxsize=4)
def _cpu_expected(model, lengths):
    args, attrs = model_inputs(model, list(lengths))
    args[14].zero_()
    control = benchmark_outputs(*args, high_precision=False, **attrs)[0]
    if args[10] is None:
        return control, TOLERANCES
    # O dynamic quantization can move an activation across an INT8 rounding
    # boundary. Measure the CPU control's error against an independent FP64
    # reference before running the NPU. The max-error ratio budget is five.
    golden = benchmark_outputs(*args, high_precision=True, **attrs)[0]
    maximum = (control.double() - golden).abs().max().item()
    return golden, ((5 * maximum, 0.0),)


def tolerances(configuration):
    return _cpu_expected(configuration.get("model", "397B"), tuple(configuration.get("lengths", (1, 3))))[1]


def sample(torch, torch_npu, *, model="397B", lengths=(1, 3)):
    args, attrs = model_inputs(model, list(lengths))
    args[14].zero_()
    expected, _ = _cpu_expected(model, tuple(lengths))
    tensors = tuple(None if t is None else torch_npu.npu_format_cast(t.npu(), 2) for t in args)
    return tensors, attrs, expected


CASE_PARAMETERS = ({}, {"model": "35B", "lengths": (33,)}, {"model": "27B", "lengths": (1, 32)})
TOLERANCES = ((0.02, 0.002),)
