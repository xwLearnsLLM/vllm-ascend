"""Immutable Ascend C build contracts; importing/constructing them performs no I/O.

Resolution is an explicit build preparation step. Only the selected recipe's
dependency closure is read, and the result is bound into the ordinary JitSpec.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import cached_property
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
from typing import Mapping, Optional, Tuple, Union

from flashinfer.runtime import KernelDescriptor, SchemaError, SourceRef

from .core import _canonical_hash, _sha256
from .aclnn_contract import AttributeParameter, TensorDtypeConversion


CATLASS_REVISION = "599d727990147bcfe8ebacc7ef01c849acc389d5"  # v2.3.0
_LEGACY_CATLASS_REVISION = "41bf90da655bba3c66d0acd7e00abe33960ecfd6"
_SYMBOL = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_TENSOR_DTYPES = frozenset(
    {
        "bfloat16",
        "float16",
        "float32",
        "float64",
        "int8",
        "uint8",
        "int16",
        "int32",
        "int64",
        "bool",
        "uint16",
        "uint32",
        "uint64",
        "complex32",
        "complex64",
        "complex128",
        "uint1",
        "int4",
        "float8_e5m2",
        "float8_e4m3fn",
        "float8_e8m0fnu",
        "float4_e2m1fn_x2",
    }
)


def _matching_signatures(choices, declared, message):
    # An empty/absent slot supplies no dtype. Every observed combination in the
    # remaining slots needs an explicit signature, including heterogeneous lists.
    known = [i for i, values in enumerate(choices) if values]
    matched = [s for s in declared if all(s[i] in choices[i] for i in known)]
    observed = {tuple(s[i] for i in known) for s in matched}
    if len(observed) != math.prod(len(choices[i]) for i in known):
        raise SchemaError(message)
    return matched


def _path(value):
    if (
        not isinstance(value, str)
        or not value
        or value == "."
        or str(PurePosixPath(value)) != value
        or PurePosixPath(value).is_absolute()
        or ".." in PurePosixPath(value).parts
        or "\\" in value
        or any(c in value for c in "\0\n\r;")
    ):
        raise SchemaError("recipe paths must be normalized relative POSIX paths")
    return value


def _strings(values):
    if not isinstance(values, (tuple, list)) or any(
        not isinstance(v, str) or not v or any(c in v for c in "\0\n\r;") for v in values
    ):
        raise SchemaError("recipe flags must be an array of safe non-empty strings")
    return tuple(values)


@dataclass(frozen=True)
class BuildDependency:
    name: str
    revision: str
    include_dir: str = "include"

    def __post_init__(self):
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", self.name):
            raise SchemaError("invalid recipe dependency name")
        if not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise SchemaError("dependency revision must be a full Git commit")
        _path(self.include_dir)
        required = _LEGACY_CATLASS_REVISION if type(self) is _LegacyBuildDependency else CATLASS_REVISION
        if self.name == "catlass" and self.revision != required:
            raise SchemaError("this adapter requires the pinned CATLASS revision")


class _LegacyBuildDependency(BuildDependency):
    """Decode the old frozen input exactly; never admit it to new recipes."""


@dataclass(frozen=True)
class TensorParameter:
    """An ordered ACLNN tensor argument and its device-visible shape contract."""

    name: str
    role: str
    dtype: str
    shape: Tuple[Union[str, int], ...]
    optional: bool = False
    physical_layouts: Tuple[str, ...] = ("ND",)
    shape_alternatives: Tuple[Tuple[Union[str, int], ...], ...] = ()
    native_conversions: Tuple[TensorDtypeConversion, ...] = ()
    optional_for_dtypes: Tuple[Tuple[int, str], ...] = ()
    tensor_list: bool = False
    device: str = "npu"
    allow_strided: bool = False
    alias_of: Optional[str] = None
    host_int_array: bool = False
    paged_span: bool = False

    def __post_init__(self):
        if (
            not isinstance(self.name, str)
            or not _SYMBOL.fullmatch(self.name)
            or self.name in {"workspace", "tiling", "executor", "stream", "workspace_bytes"}
        ):
            raise SchemaError("invalid/reserved tensor parameter name")
        if not isinstance(self.role, str) or self.role not in {"input", "output"}:
            raise SchemaError("tensor parameter role must be input or output")
        if not isinstance(self.dtype, str) or self.dtype not in _TENSOR_DTYPES:
            raise SchemaError("unsupported tensor parameter dtype")
        if not isinstance(self.shape, (tuple, list)) or any(
            not ((type(d) is int and d > 0) or (isinstance(d, str) and _SYMBOL.fullmatch(d))) for d in self.shape
        ):
            raise SchemaError("tensor parameter shape requires positive dimensions or declared symbols")
        object.__setattr__(self, "shape", tuple(self.shape))
        if type(self.optional) is not bool:
            raise SchemaError("Tensor parameter optional must be bool")
        if type(self.tensor_list) is not bool or self.device not in ("npu", "cpu"):
            raise SchemaError("Invalid ACLNN tensor list/device declaration")
        if self.tensor_list and self.native_conversions or self.device == "cpu" and self.role != "input":
            raise SchemaError("Packed TensorList or host output requires a different data representation")
        if (
            type(self.host_int_array) is not bool
            or self.host_int_array
            and (
                self.device != "cpu"
                or self.dtype != "int64"
                or self.role != "input"
                or len(self.shape) != 1
                or self.optional
                or self.tensor_list
                or self.shape_alternatives
                or self.native_conversions
            )
        ):
            raise SchemaError("an ACLNN host IntArray requires a contiguous rank-one CPU int64 input")
        layouts = tuple(self.physical_layouts)
        if not layouts or len(set(layouts)) != len(layouts) or set(layouts) - {"ND", "NZ"}:
            raise SchemaError("Tensor physical_layouts must explicitly declare ND/NZ")
        object.__setattr__(self, "physical_layouts", layouts)
        if type(self.allow_strided) is not bool or self.allow_strided and (self.device != "npu" or "ND" not in layouts):
            raise SchemaError("strided storage requires a declared NPU ND layout")
        if (
            type(self.paged_span) is not bool
            or self.paged_span
            and (
                not self.allow_strided
                or layouts != ("ND",)
                or self.tensor_list
                or self.optional
                or self.native_conversions
                or len(self.shape) < 2
            )
        ):
            raise SchemaError("paged_span requires an ND Tensor with contiguous slots and an explicit slot axis")
        if self.alias_of is not None and (
            self.role != "output"
            or self.device != "npu"
            or self.tensor_list
            or not isinstance(self.alias_of, str)
            or not _SYMBOL.fullmatch(self.alias_of)
        ):
            raise SchemaError("alias_of requires an NPU Tensor output and a named input")
        alternatives = tuple(tuple(s) for s in self.shape_alternatives)
        if len({len(s) for s in alternatives + (self.shape,)}) != len(alternatives) + 1:
            raise SchemaError("Tensor shape alternatives must be unique")
        for shape in alternatives:
            if any(not (type(d) is int and d > 0 or isinstance(d, str) and _SYMBOL.fullmatch(d)) for d in shape):
                raise SchemaError("invalid Tensor shape alternative")
        object.__setattr__(self, "shape_alternatives", alternatives)
        conversions = tuple(self.native_conversions)
        if (
            len(conversions) > 1
            or any(not isinstance(c, TensorDtypeConversion) for c in conversions)
            or len({c.storage_dtype for c in conversions}) != len(conversions)
        ):
            raise SchemaError("Tensor native conversions must have unique storage dtypes")
        object.__setattr__(self, "native_conversions", conversions)
        conditional = tuple(tuple(v) for v in self.optional_for_dtypes)
        if (
            conditional
            and not self.optional
            or any(len(v) != 2 or type(v[0]) is not int or v[0] < 0 or v[1] not in _TENSOR_DTYPES for v in conditional)
        ):
            raise SchemaError("conditional optional Tensor requires explicit operand dtype declarations")
        object.__setattr__(self, "optional_for_dtypes", conditional)

    def native_type(self, storage_dtype):
        return next(
            (c.native_dtype for c in self.native_conversions if c.storage_dtype == storage_dtype), storage_dtype
        )

    def to_dict(self):
        value = asdict(self)
        for name, default in (
            ("optional", False),
            ("physical_layouts", ("ND",)),
            ("shape_alternatives", ()),
            ("native_conversions", ()),
            ("optional_for_dtypes", ()),
            ("tensor_list", False),
            ("device", "npu"),
            ("allow_strided", False),
            ("alias_of", None),
            ("host_int_array", False),
            ("paged_span", False),
        ):
            if getattr(self, name) == default:
                value.pop(name)
        return value

    @classmethod
    def from_dict(cls, value):
        data = dict(value)
        data["native_conversions"] = tuple(TensorDtypeConversion(**c) for c in data.get("native_conversions", ()))
        return cls(**data)


@dataclass(frozen=True)
class ShapeConstraint:
    """Finite host/dispatch bounds for one shared tensor dimension."""

    name: str
    minimum: int
    maximum: int
    multiple_of: int = 1

    def __post_init__(self):
        if (
            not isinstance(self.name, str)
            or not _SYMBOL.fullmatch(self.name)
            or any(type(v) is not int for v in (self.minimum, self.maximum, self.multiple_of))
            or self.minimum < 1
            or self.maximum < self.minimum
            or self.multiple_of < 1
            or ((self.minimum + self.multiple_of - 1) // self.multiple_of) * self.multiple_of > self.maximum
        ):
            raise SchemaError("shape constraint requires a named, nonempty finite positive range")


@dataclass(frozen=True)
class _Recipe:
    recipe_id: str
    version: int
    kernel_id: str
    implementation: str
    target_soc: str
    npu_arch: str
    source: SourceRef
    sources: Tuple[SourceRef, ...]
    headers: Tuple[SourceRef, ...]
    include_dirs: Tuple[str, ...]
    dependencies: Tuple[BuildDependency, ...]
    definitions: Tuple[str, ...]
    compile_options: Tuple[str, ...]
    link_options: Tuple[str, ...]
    device_entry: str
    host_entry: str
    launch_abi: str
    tiling_mode: str
    tiling_schema_version: int
    block_dim: int
    workspace_bytes: Union[int, str]
    task_type: str
    sync_policy: str
    toolchain: str = "ascendc"
    output_kind: str = "host_shared"
    output_adapter: str = "ascendc.host_shared.v1"
    schema_version: int = 1
    host_sources: Tuple[SourceRef, ...] = ()
    package_vendor: Optional[str] = None
    package_op_type: Optional[str] = None
    tensor_parameters: Tuple[TensorParameter, ...] = ()
    shape_constraints: Tuple[ShapeConstraint, ...] = ()
    tiling_host_entry: Optional[str] = None
    workspace_host_entry: Optional[str] = None
    dtype_signatures: Tuple[Tuple[str, ...], ...] = ()
    allow_jit_fallback: bool = True
    attributes: Tuple[AttributeParameter, ...] = ()
    extra_build_files: Tuple[SourceRef, ...] = ()
    cmake_entry: Optional[str] = None

    def __post_init__(self):
        attributes = tuple(self.attributes)
        if any(not isinstance(a, AttributeParameter) for a in attributes) or len({a.name for a in attributes}) != len(
            attributes
        ):
            raise SchemaError("ACLNN attributes must be unique AttributeParameter declarations")
        object.__setattr__(self, "attributes", attributes)
        extra = tuple(self.extra_build_files)
        if (
            any(not isinstance(r, SourceRef) for r in extra)
            or len({r.locator for r in extra}) != len(extra)
            or extra
            and (self.schema_version != 2 or self.output_kind != "op_package")
        ):
            raise SchemaError("extra build inputs require unique explicit v2 op-package source references")
        for ref in extra:
            _path(ref.locator)
        if self.cmake_entry is not None:
            _path(self.cmake_entry)
            if self.cmake_entry not in {r.locator for r in extra}:
                raise SchemaError("operator CMake entry must be a hashed extra build input")
        object.__setattr__(self, "extra_build_files", extra)
        if type(self.allow_jit_fallback) is not bool:
            raise SchemaError("allow_jit_fallback must be a boolean")
        if not self.allow_jit_fallback and (self.schema_version != 2 or self.output_kind != "op_package"):
            raise SchemaError("AOT-only execution requires a v2 op_package recipe")
        if (
            type(self.schema_version) is not int
            or self.schema_version not in {1, 2}
            or type(self.version) is not int
            or self.version < 1
        ):
            raise SchemaError("unsupported BuildRecipe version")
        for name in ("recipe_id", "kernel_id", "target_soc", "npu_arch", "launch_abi"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value or any(c.isspace() or c in "\0;" for c in value):
                raise SchemaError("invalid recipe " + name)
        if self.implementation not in {"native", "catlass"} or self.toolchain != "ascendc":
            raise SchemaError("recipe requires native/catlass Ascend C implementation")
        if (self.output_kind, self.output_adapter) not in {
            ("host_shared", "ascendc.host_shared.v1"),
            ("op_package", "ascendc.op_package.v1"),
        }:
            raise SchemaError("unsupported Ascend C output kind/adapter")
        if self.output_kind == "host_shared":
            if self.host_sources or self.package_vendor is not None or self.package_op_type is not None:
                raise SchemaError("host_shared cannot declare an op-package contract")
        elif (
            not self.host_sources
            or not isinstance(self.package_vendor, str)
            or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", self.package_vendor)
            or not isinstance(self.package_op_type, str)
            or not _SYMBOL.fullmatch(self.package_op_type)
            or self.host_entry != "aclnn" + self.package_op_type
        ):
            raise SchemaError("op_package requires host sources, vendor and matching ACLNN op type/entry")
        for name in ("sources", "headers", "host_sources", "dependencies"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        refs = self.sources + self.headers + self.host_sources
        if (
            not isinstance(self.source, SourceRef)
            or self.source not in self.sources
            or any(not isinstance(r, SourceRef) or r.language != "ascendc" for r in refs)
            or len({r.locator for r in refs}) != len(refs)
        ):
            raise SchemaError("recipe requires unique Ascend C sources/headers including source")
        if {r.locator for r in refs} & {r.locator for r in extra}:
            raise SchemaError("extra build inputs must not duplicate native sources")
        for ref in refs:
            _path(ref.locator)
        if any(not isinstance(d, BuildDependency) for d in self.dependencies):
            raise SchemaError("recipe dependencies must be BuildDependency")
        names = tuple(d.name for d in self.dependencies)
        if len(set(names)) != len(names) or ("catlass" in names) != (self.implementation == "catlass"):
            raise SchemaError("CATLASS dependency belongs only to a catlass recipe")
        object.__setattr__(self, "include_dirs", tuple(_path(p) for p in self.include_dirs))
        for name in ("definitions", "compile_options", "link_options"):
            object.__setattr__(self, name, _strings(getattr(self, name)))
        if any(not _SYMBOL.fullmatch(d.partition("=")[0]) or d.startswith("FI_") for d in self.definitions):
            raise SchemaError("invalid/reserved recipe definition")
        if any(not _SYMBOL.fullmatch(getattr(self, n)) for n in ("host_entry", "device_entry")):
            raise SchemaError("recipe entries must be C symbols")
        object.__setattr__(self, "tensor_parameters", tuple(self.tensor_parameters))
        object.__setattr__(self, "shape_constraints", tuple(self.shape_constraints))
        if not isinstance(self.dtype_signatures, (tuple, list)) or any(
            not isinstance(signature, (tuple, list)) for signature in self.dtype_signatures
        ):
            raise SchemaError("dtype_signatures must be an array of ordered dtype arrays")
        object.__setattr__(self, "dtype_signatures", tuple(tuple(s) for s in self.dtype_signatures))
        if self.schema_version == 1:
            # Do not relax the frozen v1 protocol when adding a new contract.
            expected_tiling = "none" if self.output_kind == "host_shared" else "fixed"
            if (
                self.tiling_mode != expected_tiling
                or self.tiling_schema_version != 1
                or type(self.block_dim) is not int
                or self.block_dim < 1
                or self.workspace_bytes != 0
                or self.task_type != "aic_only"
                or self.sync_policy != "compiler_default"
            ):
                raise SchemaError("Ascend C v1 supports explicit fixed tiling, AIC-only, no workspace")
            if (
                self.tensor_parameters
                or self.shape_constraints
                or self.tiling_host_entry is not None
                or self.workspace_host_entry is not None
                or self.dtype_signatures
                or self.attributes
            ):
                raise SchemaError("Ascend C v1 cannot declare v2 tensor/host contracts")
        else:
            self._validate_v2()

    def _validate_v2(self):
        if (
            self.output_kind != "op_package"
            or type(self.tiling_schema_version) is not int
            or self.tiling_schema_version < 2
            or type(self.block_dim) is not int
            or self.block_dim < 1
        ):
            raise SchemaError("Ascend C v2 requires op_package, tiling schema >= 2 and positive block_dim")
        if self.task_type == "aicpu":
            if (
                self.tiling_mode != "none"
                or self.tiling_host_entry is not None
                or self.device_entry != "RunCpuKernel"
                or self.block_dim != 1
                or self.cmake_entry is None
                or self.implementation != "native"
                or self.allow_jit_fallback
            ):
                raise SchemaError("AICPU requires a standalone native AOT package with no AI Core tiling")
            if self.workspace_bytes != "dynamic" or self.workspace_host_entry != self.host_entry + "GetWorkspaceSize":
                raise SchemaError("AICPU workspace must use the ACLNN GetWorkspaceSize entry")
        else:
            if self.tiling_mode != "host_dynamic":
                raise SchemaError("Ascend C v2 requires host_dynamic tiling for AI Core")
            if not isinstance(self.tiling_host_entry, str) or not _SYMBOL.fullmatch(self.tiling_host_entry):
                raise SchemaError("host_dynamic tiling requires a tiling_host_entry C symbol")
        if self.workspace_bytes == "dynamic":
            if not isinstance(self.workspace_host_entry, str) or not _SYMBOL.fullmatch(self.workspace_host_entry):
                raise SchemaError("dynamic workspace requires a workspace_host_entry C symbol")
        elif type(self.workspace_bytes) is not int or self.workspace_bytes < 0:
            raise SchemaError("v2 workspace_bytes must be nonnegative integer or dynamic")
        elif self.workspace_host_entry is not None:
            raise SchemaError("fixed workspace must not declare workspace_host_entry")
        if self.task_type in {"aic_aiv", "aiv_hard_sync"}:
            if self.sync_policy != "cross_core_flags":
                raise SchemaError(f"{self.task_type} requires explicit cross_core_flags synchronization")
        elif self.task_type not in {"aic_only", "aiv_only", "aicpu"} or self.sync_policy != "compiler_default":
            raise SchemaError("unsupported v2 task_type/sync_policy")
        parameters = self.tensor_parameters
        if (
            not parameters
            or any(not isinstance(p, TensorParameter) for p in parameters)
            or len({p.name for p in parameters}) != len(parameters)
        ):
            raise SchemaError("v2 requires unique ordered tensor_parameters")
        if any(index >= len(parameters) for p in parameters for index, _ in p.optional_for_dtypes):
            raise SchemaError("conditional optional Tensor refers to an unknown operand")
        # CANN-generated ACLNN APIs place input tensors before output tensors.
        roles = [p.role for p in parameters]
        if roles != sorted(roles):
            raise SchemaError("ACLNN tensor_parameters must declare inputs before outputs")
        by_name = {p.name: p for p in parameters}
        aliased_inputs = set()
        for output in parameters:
            if output.alias_of is None:
                continue
            source = by_name.get(output.alias_of)
            if (
                source is None
                or source.role != "input"
                or source.optional
                or source.tensor_list
                or source.device != "npu"
                or source.name in aliased_inputs
                or source.dtype != output.dtype
                or source.shape != output.shape
                or source.shape_alternatives != output.shape_alternatives
                or source.physical_layouts != output.physical_layouts
                or source.native_conversions != output.native_conversions
            ):
                raise SchemaError("alias_of must name one matching required NPU Tensor input")
            aliased_inputs.add(source.name)
        signatures = self.dtype_signatures
        if (
            any(
                len(s) != len(parameters) or any(not isinstance(d, str) or d not in _TENSOR_DTYPES for d in s)
                for s in signatures
            )
            or len(set(signatures)) != len(signatures)
            or (signatures and tuple(p.dtype for p in parameters) not in signatures)
        ):
            raise SchemaError(
                "dtype_signatures require unique complete supported dtype tuples including the base signature"
            )
        if any(
            signature[source] != signature[output] for source, output in self.alias_pairs for signature in signatures
        ):
            raise SchemaError("alias_of requires matching input and output dtypes in every signature")
        constraints = self.shape_constraints
        symbols = {
            d for p in parameters for shape in (p.shape,) + p.shape_alternatives for d in shape if isinstance(d, str)
        }
        if set(a.name for a in self.attributes) & set(p.name for p in parameters):
            raise SchemaError("ACLNN attributes and Tensor parameters must have distinct names")
        if (
            any(not isinstance(c, ShapeConstraint) for c in constraints)
            or len({c.name for c in constraints}) != len(constraints)
            or {c.name for c in constraints} != symbols
        ):
            raise SchemaError("shape_constraints must bind every tensor shape symbol exactly once")

    @cached_property
    def tensor_parameter_names(self):
        """ACLNN stage-one order; the frozen probe ABI supplies the v1 default."""
        return tuple(p.name for p in self.tensor_parameters) if self.schema_version == 2 else ("a", "b", "c")

    @property
    def device_parameter_order(self):
        """AI Core GM arguments. AICPU receives operands through its CPU context."""
        if self.task_type == "aicpu":
            return ()
        return self.tensor_parameter_names + ("workspace", "tiling")

    @cached_property
    def alias_pairs(self):
        indices = {p.name: index for index, p in enumerate(self.tensor_parameters)}
        return tuple(
            (indices[p.alias_of], index) for index, p in enumerate(self.tensor_parameters) if p.alias_of is not None
        )

    @property
    def tensor_dtype_signatures(self):
        """Exact legal combinations in Tensor ABI order; omission preserves the fixed-type contract."""
        return self.dtype_signatures or (tuple(p.dtype for p in self.tensor_parameters),)

    @property
    def native_dtype_signatures(self):
        return tuple(
            tuple(p.native_type(dtype) for p, dtype in zip(self.tensor_parameters, signature))
            for signature in self.tensor_dtype_signatures
        )

    @cached_property
    def extended_aclnn(self):
        return bool(
            self.attributes
            or any(
                p.optional
                or p.tensor_list
                or p.device == "cpu"
                or p.physical_layouts != ("ND",)
                or p.native_conversions
                or p.allow_strided
                or p.alias_of
                for p in self.tensor_parameters
            )
        )

    def validate_attributes(self, values=None):
        values = {} if values is None else dict(values)
        if set(values) - {a.name for a in self.attributes}:
            raise SchemaError("undeclared ACLNN attributes")
        return tuple(a.validate(values.get(a.name, a.default)) for a in self.attributes)

    def validate_tensor_dtypes(self, dtypes):
        if set(dtypes) != set(self.tensor_parameter_names):
            raise SchemaError(
                "dispatch tensor arguments must match recipe parameters: " + ", ".join(self.tensor_parameter_names)
            )
        actual = tuple(dtypes[name] for name in self.tensor_parameter_names)
        if actual not in self.tensor_dtype_signatures:
            for index, parameter in enumerate(self.tensor_parameters):
                allowed = tuple(dict.fromkeys(s[index] for s in self.tensor_dtype_signatures))
                if actual[index] not in allowed:
                    expected = allowed[0] if len(allowed) == 1 else str(allowed)
                    raise SchemaError(
                        "dispatch dtype for %s must be %s; got %s" % (parameter.name, expected, actual[index])
                    )
            raise SchemaError(
                "dispatch dtype signature %s is not a declared combination for %s"
                % (actual, self.tensor_parameter_names)
            )
        return actual

    @cached_property
    def _list_local_dimensions(self):
        # Axes shared with another parameter describe a common extent. An axis
        # unique to one dynamic list can take a different value in each member.
        owners = {}
        lists = {p.name for p in self.tensor_parameters if p.tensor_list}
        for p in self.tensor_parameters:
            for shape in (p.shape,) + p.shape_alternatives:
                for axis in shape:
                    if isinstance(axis, str):
                        owners.setdefault(axis, set()).add(p.name)
        return {axis for axis, params in owners.items() if len(params) == 1 and params <= lists}

    def validate_tensor_metadata(self, *, shapes, dtypes):
        """Reject unsupported v2 metadata before dispatch can resolve/build a unit.

        No tensor library import, device access, source read or compiler discovery
        is required. Returned dimensions may also be used by host preparation.
        """
        if self.schema_version != 2:
            raise SchemaError("tensor metadata validation requires recipe v2")
        names = set(self.tensor_parameter_names)
        if set(shapes) != names or set(dtypes) != names:
            raise SchemaError(
                "dispatch tensor arguments must match recipe parameters: " + ", ".join(self.tensor_parameter_names)
            )
        absent = {p.name for p in self.tensor_parameters if shapes[p.name] is None}
        if any(not p.optional for p in self.tensor_parameters if p.name in absent):
            raise SchemaError("required Tensor parameter is absent")
        for p in self.tensor_parameters:
            if (
                p.name in absent
                and p.optional_for_dtypes
                and not any(
                    dtypes[self.tensor_parameters[index].name] == dtype for index, dtype in p.optional_for_dtypes
                )
            ):
                raise SchemaError("Tensor %s is required for this dtype combination" % p.name)
        members, choices = [], []
        for parameter in self.tensor_parameters:
            name = parameter.name
            if name in absent:
                if dtypes[name] is not None:
                    raise SchemaError("absent Tensor must have absent dtype metadata")
                choices.append(set())
            elif parameter.tensor_list:
                shapes_list, dtypes_list = shapes[name], dtypes[name]
                if (
                    not isinstance(shapes_list, (tuple, list))
                    or not isinstance(dtypes_list, (tuple, list))
                    or len(shapes_list) != len(dtypes_list)
                ):
                    raise SchemaError("ACLNN TensorList shape/dtype count mismatch: " + name)
                choices.append(set(dtypes_list))
                members.extend((parameter, tuple(shape)) for shape in shapes_list)
            else:
                choices.append({dtypes[name]})
                members.append((parameter, tuple(shapes[name])))
        if absent or any(p.tensor_list for p in self.tensor_parameters):
            _matching_signatures(
                choices, self.tensor_dtype_signatures, "ACLNN Tensor/List dtype signature is not a declared combination"
            )
        else:
            self.validate_tensor_dtypes(dtypes)
        dimensions, list_dimensions = {}, {}
        for parameter, shape in members:
            member = {}
            variants = (parameter.shape,) + parameter.shape_alternatives
            declared_shape = next((s for s in variants if len(s) == len(shape)), None)
            if declared_shape is None:
                raise SchemaError(
                    "dispatch shape for %s requires rank %d; got %s" % (parameter.name, len(parameter.shape), shape)
                )
            for actual, declared in zip(shape, declared_shape):
                if type(actual) is not int or actual < 1:
                    raise SchemaError("dispatch shape for %s requires positive integer dimensions" % parameter.name)
                if isinstance(declared, str):
                    axes = member if parameter.tensor_list and declared in self._list_local_dimensions else dimensions
                    if declared in axes and axes[declared] != actual:
                        raise SchemaError("dispatch shape symbol %s is inconsistent across tensor arguments" % declared)
                    axes[declared] = actual
                elif actual != declared:
                    raise SchemaError(
                        "dispatch shape for %s requires dimension %d; got %d" % (parameter.name, declared, actual)
                    )
            for axis, value in member.items():
                list_dimensions.setdefault(axis, []).append(value)
        for constraint in self.shape_constraints:
            name = constraint.name
            values = (dimensions[name],) if name in dimensions else list_dimensions.get(name, ())
            for actual in values:
                if not constraint.minimum <= actual <= constraint.maximum or actual % constraint.multiple_of:
                    raise SchemaError(
                        "dispatch shape %s=%d is outside declared range [%d, %d], multiple_of=%d"
                        % (name, actual, constraint.minimum, constraint.maximum, constraint.multiple_of)
                    )
        dimensions.update((axis, tuple(values)) for axis, values in list_dimensions.items())
        return dimensions

    def to_dict(self):
        value = asdict(self)
        if not self.attributes:
            value.pop("attributes")
        else:
            value["attributes"] = tuple(a.to_dict() for a in self.attributes)
        if not self.extra_build_files:
            value.pop("extra_build_files")
        else:
            value["extra_build_files"] = [r.to_dict() for r in self.extra_build_files]
        if self.cmake_entry is None:
            value.pop("cmake_entry")
        value["tensor_parameters"] = [p.to_dict() for p in self.tensor_parameters]
        if self.allow_jit_fallback:
            value.pop("allow_jit_fallback")
        # An absent extension preserves every existing v1/v2 serialized identity.
        if not self.dtype_signatures:
            value.pop("dtype_signatures")
        else:
            value["dtype_signatures"] = [list(s) for s in self.dtype_signatures]
        value["source"] = self.source.to_dict()
        for name in ("sources", "headers", "host_sources"):
            value[name] = [r.to_dict() for r in getattr(self, name)]
        if self.schema_version == 1:
            # Preserve all existing v1 identities, including op-package recipes.
            for name in ("tensor_parameters", "shape_constraints", "tiling_host_entry", "workspace_host_entry"):
                value.pop(name)
        # Preserve the 13-I serialization/fingerprints for host_shared recipes.
        if self.output_kind == "host_shared":
            for name in ("host_sources", "package_vendor", "package_op_type"):
                value.pop(name)
        return value

    @classmethod
    def from_dict(cls, value):
        try:
            data = dict(value)
            data["source"] = SourceRef.from_dict(data["source"])
            for name in ("sources", "headers"):
                data[name] = tuple(SourceRef.from_dict(r) for r in data[name])
            data["host_sources"] = tuple(SourceRef.from_dict(r) for r in data.get("host_sources", ()))
            dependency_type = _LegacyBuildDependency if data.get("schema_version", 1) == 1 else BuildDependency
            data["dependencies"] = tuple(dependency_type(**d) for d in data["dependencies"])
            data["tensor_parameters"] = tuple(TensorParameter.from_dict(p) for p in data.get("tensor_parameters", ()))
            data["attributes"] = tuple(AttributeParameter(**a) for a in data.get("attributes", ()))
            data["extra_build_files"] = tuple(SourceRef.from_dict(r) for r in data.get("extra_build_files", ()))
            data["shape_constraints"] = tuple(ShapeConstraint(**c) for c in data.get("shape_constraints", ()))
            return cls(**data)
        except (KeyError, TypeError, ValueError) as error:
            raise SchemaError("invalid BuildRecipe manifest: %s" % error) from error

    @property
    def fingerprint(self):
        return _canonical_hash(self.to_dict())

    def validate_descriptor(self, descriptor: KernelDescriptor):
        target = descriptor.artifact.target_soc if descriptor.artifact else descriptor.target_soc
        if (
            descriptor.kernel_id != self.kernel_id
            or descriptor.source != self.source
            or target != self.target_soc
            or descriptor.tiling_schema_version != self.tiling_schema_version
        ):
            raise SchemaError("BuildRecipe does not bind kernel/source/target_soc/tiling")
        if descriptor.launch_abi is None or (
            descriptor.launch_abi.abi_name != self.launch_abi or descriptor.launch_abi.entry_point != self.host_entry
        ):
            raise SchemaError("BuildRecipe does not bind host launch ABI")


@dataclass(frozen=True)
class BuildRecipe(_Recipe):
    """Public Ascend C contract: explicit Tensor ABI and host tiling only.

    Legacy records are decoded only by the internal artifact compatibility
    reader. New declarations must never silently produce the old probe ABI.
    """

    output_kind: str = "op_package"
    output_adapter: str = "ascendc.op_package.v1"
    schema_version: int = 2

    def __post_init__(self):
        if type(self.schema_version) is not int or self.schema_version != 2:
            raise SchemaError("public BuildRecipe requires schema_version=2; legacy v1 is read-only compatibility")
        if any(d.name == "catlass" and d.revision != CATLASS_REVISION for d in self.dependencies):
            raise SchemaError("public recipes require the current pinned CATLASS revision")
        super().__post_init__()


def _recipe_from_artifact(value):
    """Decode an existing identity without upgrading its serialized contract."""
    if value.get("schema_version") == 1:
        return _Recipe.from_dict(value)
    return BuildRecipe.from_dict(value)


@dataclass(frozen=True)
class _BuildConfig:
    """Select an existing variant before resolving dependencies or declaring a unit."""

    implementation: str = "native"
    output_kind: str = "host_shared"
    target_soc: str = "Ascend950"
    overrides: Tuple[Tuple[str, str], ...] = ()
    # ``all`` selects the frozen production registry, including each entry's
    # own implementation rather than the global implementation default, and
    # is the default now that no explicit probe recipe ships with the tree.
    recipe_id: str = "all"

    def __post_init__(self):
        try:
            pairs = tuple(tuple(p) for p in self.overrides)
        except TypeError as error:
            raise SchemaError("invalid Ascend C build overrides") from error
        if (
            self.implementation not in {"native", "catlass"}
            or self.output_kind not in {"host_shared", "op_package"}
            or not isinstance(self.target_soc, str)
            or not self.target_soc
            or not isinstance(self.recipe_id, str)
            or not self.recipe_id
            or any(
                len(p) != 2 or not isinstance(p[0], str) or not p[0] or p[1] not in {"native", "catlass"} for p in pairs
            )
            or len({p[0] for p in pairs}) != len(pairs)
        ):
            raise SchemaError("invalid Ascend C build configuration")
        object.__setattr__(self, "overrides", tuple(sorted(pairs)))

    @classmethod
    def from_file(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data["overrides"] = tuple(data.get("overrides", {}).items())
        return cls(**data)

    def select(self, recipes, recipe_id):
        implementation = dict(self.overrides).get(recipe_id, self.implementation)
        matches = [
            r
            for r in recipes
            if (r.recipe_id, r.implementation, r.target_soc, r.output_kind)
            == (recipe_id, implementation, self.target_soc, self.output_kind)
        ]
        if len(matches) != 1:
            raise SchemaError(
                "expected one recipe for %s implementation=%s target=%s output=%s; found %d"
                % (recipe_id, implementation, self.target_soc, self.output_kind, len(matches))
            )
        return matches[0]


def load_build_recipes(path):
    """Explicit manifest read; never done by import or the auto selector."""
    return tuple(BuildRecipe.from_dict(r) for r in json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class AscendCBuildConfig(_BuildConfig):
    """Select a public v2 ACLNN op-package recipe."""

    output_kind: str = "op_package"

    def __post_init__(self):
        super().__post_init__()
        if self.output_kind != "op_package":
            raise SchemaError("public Ascend C configuration requires v2 op_package; host_shared is internal legacy")

    def select(self, recipes, recipe_id):
        recipe = super().select(recipes, recipe_id)
        if not isinstance(recipe, BuildRecipe) or recipe.schema_version != 2:
            raise SchemaError("public Ascend C configuration cannot select a legacy v1 recipe")
        return recipe


def _source_bytes(root, ref):
    path = (root / ref.locator).resolve(strict=True)
    if not path.is_relative_to(root):
        raise SchemaError("recipe source escapes source_root")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != ref.digest:
        raise SchemaError("SourceRef digest mismatch: %s" % ref.locator)
    return payload


def _header_tree(root):
    if not root.is_dir():
        raise SchemaError(
            "dependency include directory is missing: %s; initialize the pinned submodule explicitly" % root
        )
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise SchemaError("dependency headers must not contain symlinks: %s" % path)
        if path.is_file():
            files[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    if not files:
        raise SchemaError("dependency header tree is empty: %s" % root)
    return _canonical_hash(files)


@dataclass(frozen=True)
class ResolvedDependency:
    declaration: BuildDependency
    root: Path
    headers_digest: str

    def __post_init__(self):
        if not isinstance(self.declaration, BuildDependency):
            raise SchemaError("resolved dependency requires BuildDependency")
        object.__setattr__(self, "root", Path(self.root))
        _sha256("dependency headers_digest", self.headers_digest)

    def to_dict(self):
        return dict(**asdict(self.declaration), headers_digest=self.headers_digest)


@dataclass(frozen=True)
class ResolvedBuildRecipe:
    recipe: _Recipe
    source_root: Path
    dependencies: Tuple[ResolvedDependency, ...]
    toolchain_fingerprint: str
    build_files: Tuple[Tuple[str, str], ...]

    def __post_init__(self):
        if not isinstance(self.recipe, _Recipe):
            raise SchemaError("resolved recipe requires BuildRecipe")
        object.__setattr__(self, "source_root", Path(self.source_root))
        dependencies = tuple(self.dependencies)
        if tuple(d.declaration for d in dependencies) != self.recipe.dependencies:
            raise SchemaError("resolved dependencies must bind the recipe dependency closure")
        object.__setattr__(self, "dependencies", dependencies)
        _sha256("toolchain_fingerprint", self.toolchain_fingerprint)
        files = tuple((_path(p), _sha256("build input digest", h)) for p, h in self.build_files)
        expected = _build_inputs(self.recipe)
        if {p for p, _ in files} != set(expected) or len(files) != len(expected):
            raise SchemaError("resolved recipe must bind all output adapter CMake inputs")
        object.__setattr__(self, "build_files", files)

    def to_dict(self):
        return dict(
            recipe=self.recipe.to_dict(),
            dependencies=[d.to_dict() for d in self.dependencies],
            toolchain_fingerprint=self.toolchain_fingerprint,
            build_files=list(self.build_files),
        )

    @property
    def fingerprint(self):
        return _canonical_hash(self.to_dict())


def _build_inputs(recipe):
    adapter_inputs = (
        (
            "csrc/cmake/operator/aclnn_adapter.py",
            *(
                "csrc/aclnn_torch_adapter/" + f
                for f in (
                    "call.h",
                    "aclnn_adapter.h",
                    "op_api_common.h",
                    "NPUBridge.h",
                    "NPUBridge.cpp",
                    "NPUStorageImpl.h",
                )
            ),
        )
        if recipe.schema_version == 2 and recipe.output_kind == "op_package"
        else ()
    )
    if recipe.task_type == "aicpu":
        return (
            ("csrc/cmake/operator/aicpu/CMakeLists.txt",)
            + adapter_inputs
            + tuple(r.locator for r in recipe.extra_build_files)
        )
    if recipe.extra_build_files:
        return (
            (
                "csrc/cmake/operator/CMakeLists.txt",
                "csrc/cmake/operator/OpPackage.cmake",
                "csrc/cmake/operator/host/CMakeLists.txt",
                "csrc/cmake/operator/kernel/CMakeLists.txt",
            )
            + adapter_inputs
            + tuple(r.locator for r in recipe.extra_build_files)
        )
    if recipe.output_kind == "host_shared":
        return ("csrc/CMakeLists.txt", "csrc/cmake/HostShared.cmake")
    if recipe.schema_version == 1:
        # Internal frozen fixtures retain their original paths and identity.
        return (
            "csrc/CMakeLists.txt",
            "csrc/cmake/OpPackage.cmake",
            "csrc/op_package/host/CMakeLists.txt",
            "csrc/op_package/kernel/CMakeLists.txt",
        )
    return (
        (
            "csrc/CMakeLists.txt",
            "csrc/cmake/OpPackage.cmake",
            "csrc/cmake/op_package/host/CMakeLists.txt",
            "csrc/cmake/op_package/kernel/CMakeLists.txt",
        )
        + adapter_inputs
        + tuple(r.locator for r in recipe.extra_build_files)
    )


def _resolve_build_recipe(
    recipe: _Recipe,
    *,
    source_root: Path,
    toolchain_fingerprint: str,
    dependency_roots: Optional[Mapping[str, Path]] = None,
):
    """Read selected inputs, verify pinned commits and hash actual header content.

    Native resolution never looks up CATLASS, runs Git, or reads its directory.
    Toolchain discovery is a separate explicit operation, not a resolver side effect.
    """
    import subprocess

    root = Path(source_root).resolve(strict=True)
    for ref in recipe.sources + recipe.headers + recipe.host_sources:
        _source_bytes(root, ref)
    for ref in recipe.extra_build_files:
        _source_bytes(root, ref)
    dependencies = []
    for declaration in recipe.dependencies:
        location = Path((dependency_roots or {}).get(declaration.name, root / "3rdparty" / declaration.name)).resolve()
        include = location / declaration.include_dir
        # Check headers first: an uninitialized submodule must not accidentally
        # inherit the parent repository's HEAD from `git -C ...`.
        digest = _header_tree(include)
        git = shutil.which("git")
        if git is None:
            raise FileNotFoundError("git is required to verify native build dependencies")
        revision = subprocess.check_output(
            [str(Path(git).absolute()), "-C", str(location), "rev-parse", "HEAD"], text=True, stderr=subprocess.STDOUT
        ).strip()
        if revision != declaration.revision:
            raise SchemaError(
                "dependency %s revision mismatch: expected %s, got %s"
                % (declaration.name, declaration.revision, revision)
            )
        dependencies.append(ResolvedDependency(declaration, location, digest))
    build_files = tuple((p, hashlib.sha256((root / p).read_bytes()).hexdigest()) for p in _build_inputs(recipe))
    return ResolvedBuildRecipe(recipe, root, tuple(dependencies), toolchain_fingerprint, build_files)


def resolve_build_recipe(
    recipe: BuildRecipe,
    *,
    source_root: Path,
    toolchain_fingerprint: str,
    dependency_roots: Optional[Mapping[str, Path]] = None,
):
    """Resolve only a public v2 contract; old artifacts are read-only."""
    if not isinstance(recipe, BuildRecipe) or recipe.schema_version != 2:
        raise SchemaError("resolve_build_recipe requires a public v2 recipe; legacy artifacts are read-only")
    return _resolve_build_recipe(
        recipe, source_root=source_root, toolchain_fingerprint=toolchain_fingerprint, dependency_roots=dependency_roots
    )


__all__ = [
    "BuildRecipe",
    "BuildDependency",
    "AscendCBuildConfig",
    "ResolvedBuildRecipe",
    "load_build_recipes",
    "resolve_build_recipe",
]
