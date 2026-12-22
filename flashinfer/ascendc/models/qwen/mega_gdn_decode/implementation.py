"""Ascend C op-package declaration for qwen.mega_gdn_decode."""

from dataclasses import replace
from itertools import product

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import BuildDependency, CATLASS_REVISION, ShapeConstraint, TensorParameter
from flashinfer.operators.author_api import Support
from flashinfer.operators.models.qwen.mega_gdn_decode.operator import OPERATOR
from flashinfer.runtime import GraphCapability
from flashinfer.runtime.schema import GraphReplaySpec
from flashinfer.runtime.targets import ARCH22_SOCS
from .runner import admission, make_runner

BF16, FP32, INT8 = "bfloat16", "float32", "int8"
INDEX_DTYPES = ("int32", "int64")
_INT_MAX = (1 << 31) - 1


def _binding_data():
    native, logical = [], []
    for (qkvz, ba, o), cp, starts, ids in product(
        product((BF16, INT8), repeat=3), (BF16, FP32), INDEX_DTYPES, INDEX_DTYPES
    ):
        prefix = (BF16, qkvz, ba, o, BF16, FP32, FP32, BF16, BF16, cp, FP32, starts, ids)
        native.append(prefix + (BF16, BF16, BF16, BF16, BF16, FP32))
        logical.append(prefix + tuple("none" if dtype == BF16 else BF16 for dtype in (qkvz, ba, o)) + (BF16,))
    return tuple(native), tuple(logical)


def _p(name, dtype, shape, **kwargs):
    return TensorParameter(name=name, role=kwargs.pop("role", "input"), dtype=dtype, shape=shape, **kwargs)


def _weight(name, out, inner):
    return _p(name + "_weight", BF16, (out, inner), shape_alternatives=((out + "n", inner + "k", 16, 32),))


def _scale(name, out, weight_index):
    return _p(name + "_scale", BF16, (out,), optional=True, optional_for_dtypes=((weight_index, BF16),))


def _cache(name, dtype, shape, **options):
    return _p(name, dtype, shape, allow_strided=True, paged_span=True, **options)


_NATIVE_DTYPES, _LOGICAL_DTYPES = _binding_data()
_HISTORY = ("M", "L", "C")
_REPLAY = ("M", "V", "S", 257)

_IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    default_target="Ascend910B",
    name="catlass/op_package",
    support=Support(soc_models=ARCH22_SOCS, dtype_signatures=_LOGICAL_DTYPES),
    build=BuildConfig(
        device="op_kernel/mega_gdn_decode.cpp",
        host=("op_host/mega_gdn_decode.cpp",),
        op_type="MegaGdnDecode",
        tiling="MegaGdnDecodeTiling",
        includes=("include", "op_kernel", "op_host"),
        implementation="catlass",
        dependencies=(BuildDependency(name="catlass", revision=CATLASS_REVISION),),
        definitions=("CATLASS_ARCH=2201", "K_MAX_SHAPE_DIM=0"),
        link_options=("-lascendcl",),
        device_entry="mega_gdn_decode",
    ),
    binding=NativeBinding(
        tensors=(
            _p("x", BF16, ("T", "H")),
            _weight("qkvz", "P", "H"),
            _weight("ba", "BA", "H"),
            _weight("o", "H", "Z"),
            _p("conv_weight", BF16, (4, "C")),
            _p("a_log", FP32, ("V",)),
            _p("dt_bias", FP32, ("V",)),
            _p("gated_norm_weight", BF16, (128,)),
            _cache("conv_cache", BF16, _HISTORY),
            _cache("checkpoint_state", BF16, ("M", "V", 128, 128)),
            _cache("replay_cache", FP32, _REPLAY),
            _p("query_start_loc", "int32", ("NS",)),
            _p("state_indices", "int32", ("N",)),
            _scale("qkvz", "P", 1),
            _scale("ba", "BA", 2),
            _scale("o", "H", 3),
            _p("o_local", BF16, ("T", "H"), role="output"),
            _cache("conv_cache_out", BF16, _HISTORY, role="output", alias_of="conv_cache"),
            _cache("replay_cache_out", FP32, _REPLAY, role="output", alias_of="replay_cache"),
        ),
        dimensions=tuple(
            ShapeConstraint(v, 1, _INT_MAX)
            for v in (
                "T",
                "H",
                "P",
                "BA",
                "Z",
                "C",
                "V",
                "M",
                "L",
                "S",
                "NS",
                "N",
                "Pn",
                "Hk",
                "BAn",
                "Hn",
                "Zk",
            )
        ),
        dtype_signatures=_NATIVE_DTYPES,
        attributes=(AttributeParameter("gated_eps", "float64", default=1.0e-6, minimum=0.0),)
        + tuple(
            AttributeParameter(name, "int64", 0, 0)
            for name in (
                "cache_slots",
                "cache_window",
                "conv_page_stride",
                "checkpoint_page_stride",
                "replay_page_stride",
            )
        ),
    ),
    workspace_bound=9 << 30,
    runner_factory=make_runner,
    admission=admission,
)


def _with_graph_replay(implementations):
    result = []
    for impl in implementations:
        if impl.native.target_soc in ARCH22_SOCS:
            validated_environment = {
                "Ascend910B": "Ascend910B3, CANN 9.3.0, torch_npu 2.10.0.post7",
                "Ascend910C": "Ascend910C (shared arch22 dav-2201 kernel; graph replay validated on Ascend910B3, CANN 9.3.0, torch_npu 2.10.0.post7)",
            }[impl.native.target_soc]
            metadata = dict(impl.native.descriptor_metadata or {})
            metadata.update(
                graph_capability=GraphCapability.CAPTURE_SAFE,
                graph_replay=GraphReplaySpec(
                    validated_kernel_id=impl.kernel_id,
                    validation_tests=(
                        "tests/operators/models/qwen/test_mega_gdn_decode.py::test_paged_graph_reuses_slots",
                    ),
                    validated_environment=validated_environment,
                    strategy="none",
                ),
            )
            object.__setattr__(impl, "native", replace(impl.native, descriptor_metadata=metadata))
        result.append(impl)
    return tuple(result)


IMPLEMENTATIONS = _with_graph_replay(_IMPLEMENTATIONS)
IMPLEMENTATION = IMPLEMENTATIONS[0]
NATIVE = IMPLEMENTATION.native
