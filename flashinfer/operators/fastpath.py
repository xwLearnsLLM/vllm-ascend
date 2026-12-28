from __future__ import annotations

import inspect
import os
import sys
import threading
from enum import IntEnum

from .. import config
from ..runtime.schema import Backend, GraphCapability

_MAX_ENTRIES = 64

MISS = object()
"""慢路径哨兵：快路径不适用时返回它，调用方照常走原有实现。"""

_SLOW = object()
"""摊平闭包的“我不处理，交给结构化路径”信号。

与 ``MISS`` 分开：结构化路径接手后还可能建档成功并正常返回结果，
所以 ``_SLOW`` 只是内部转交信号，不会送到调用方。"""

_plans = {}
_lock = threading.Lock()

_counters = [0, 0, 0, 0]
_reasons = {}


def stats():
    return tuple(_counters)


def reasons():
    return dict(_reasons)


def reset_stats():
    _counters[:] = [0, 0, 0, 0]
    _reasons.clear()


_QUERY_RETRIES = 8
_NO_DEFAULT = object()
_FRAMEWORK_DEFAULTS = {"out": None, "backend": None, "kernel_id": None}


class _Ineligible(Exception):
    def __init__(self, reason="", sticky=False):
        super().__init__(reason)
        self.reason = reason
        self.sticky = sticky


def _note(reason):
    _reasons[reason] = _reasons.get(reason, 0) + 1


def _put_bounded(entries, key, value):
    if len(entries) >= _MAX_ENTRIES and key not in entries:
        del entries[next(iter(entries))]
    entries[key] = value


class _Entry:
    __slots__ = ("native", "scalars", "out_specs", "input_positions", "runner", "attributes", "adopt_out")

    def __init__(self, native, scalars, out_specs, input_positions, runner, attributes, adopt_out=False):
        self.native = native
        self.scalars = scalars
        self.out_specs = out_specs
        self.input_positions = input_positions
        self.runner = runner
        self.attributes = attributes
        self.adopt_out = adopt_out


class _Plan:
    __slots__ = (
        "op",
        "names",
        "positional_count",
        "index",
        "defaults",
        "required",
        "tensor_flags",
        "needs_capture_probe",
        "context",
        "entries",
        "ineligible",
        "has_value_check",
        "ineligible_reason",
        "query_retries",
        "hot",
        "sole",
        "sole_identity",
        "format_free",
        "templates",
    )

    def __init__(self, operator):
        declarations = operator.arguments
        self.op = operator.op
        self.has_value_check = operator.validate_values is not None
        self.names = tuple(name for _, name, _, _ in declarations)
        self.positional_count = sum(not keyword_only for _, _, _, keyword_only in declarations)
        self.index = {name: i for i, name in enumerate(self.names)}
        self.defaults = tuple(default for _, _, default, _ in declarations)
        self.required = tuple(default is inspect.Parameter.empty for _, _, default, _ in declarations)
        self.tensor_flags = tuple(dtype.startswith("Tensor") for dtype, _, _, _ in declarations)
        self.needs_capture_probe = True
        self.context = None
        self.entries = {}
        self.templates = {}
        self.ineligible = None
        self.ineligible_reason = ""
        self.query_retries = _QUERY_RETRIES
        self.hot = None
        self.sole = None
        self.sole_identity = None
        self.format_free = None

    def bind(self, args, kwargs):
        if len(args) > self.positional_count:
            raise _Ineligible("too many positional arguments")
        values = list(args) + list(self.defaults[len(args) :])
        out = None
        if kwargs:
            index = self.index
            for key, value in kwargs.items():
                position = index.get(key)
                if position is None:
                    if value is _FRAMEWORK_DEFAULTS.get(key, _NO_DEFAULT) or (key == "backend" and value == "auto"):
                        continue
                    if key == "out":
                        out = value
                        continue
                    identity = self.sole_identity
                    if key == "backend":
                        if identity is None or value != identity[0]:
                            raise _Ineligible("explicit backend= 指向的不是唯一可选实现")
                        continue
                    if key == "kernel_id":
                        if identity is None or value != identity[1]:
                            raise _Ineligible("explicit kernel_id= 指向的不是唯一可选实现")
                        continue
                    raise _Ineligible("unexpected keyword %r" % (key,))
                if position < len(args):
                    raise _Ineligible("argument given both positionally and by keyword")
                values[position] = value
        for position, missing in enumerate(self.required):
            if missing and values[position] is inspect.Parameter.empty:
                raise _Ineligible("required argument missing")
            # Match the integer conversion performed by torch.ops before ACLNN validation.
            if isinstance(values[position], IntEnum):
                values[position] = int(values[position])
        return values, out


def _context_token(registry):
    return (registry, registry.revision, _env_values())


_ENV_NAMES = (
    "FLASHINFER_NPU_BACKEND",
    "FLASHINFER_NPU_DISPATCH_ORDER",
    "FLASHINFER_NPU_ALLOW_CUSTOM_KERNELS",
    "FLASHINFER_NPU_JIT_DISABLE",
    "FLASHINFER_NPU_DISABLE_DISPATCH_CACHE",
    "FLASHINFER_NPU_DISABLE_FASTPATH",
    "FLASHINFER_NPU_VALIDATE_VALUES",
    "FLASHINFER_NPU_FASTPATH_QUERY_FORMATS",
)


def _make_env_reader():
    data = getattr(os.environ, "_data", None)
    encode = getattr(os.environ, "encodekey", None)
    if isinstance(data, dict) and callable(encode):
        try:
            keys = tuple(encode(name) for name in _ENV_NAMES)
        except Exception:  # pragma: no cover - 非常规 environ 实现
            keys = None
        if keys is not None:
            get = data.get
            return lambda: tuple(get(key) for key in keys)
    names = _ENV_NAMES
    return lambda: tuple(os.environ.get(name) for name in names)


_env_values = _make_env_reader()


def _make_env_matcher(expected):
    data = getattr(os.environ, "_data", None)
    encode = getattr(os.environ, "encodekey", None)
    keys = None
    if isinstance(data, dict) and callable(encode):
        try:
            keys = tuple(encode(name) for name in _ENV_NAMES)
        except Exception:  # pragma: no cover - 非常规 environ 实现
            keys = None
    if keys is None:
        names = _ENV_NAMES
        get = os.environ.get
        return lambda: tuple(map(get, names)) == expected
    get = data.get
    return lambda: tuple(map(get, keys)) == expected


def _reason_with_policy(policy, detail):
    if policy == "auto":
        return detail
    return "%s（backend 已钉死为 %s）" % (detail, policy.value)


def _sole_implementation(registry, op, hardware):
    from ..runtime.schema import CompileMode
    from ..runtime.dispatch import _backend_policy
    from ..runtime import DispatchError

    if config.dispatch_cache_disabled():
        return None, "dispatch cache disabled (FLASHINFER_NPU_DISABLE_DISPATCH_CACHE=1)"
    try:
        policy = _backend_policy(None)
    except DispatchError:
        return None, "unrecognised FLASHINFER_NPU_BACKEND"
    allow_custom = config.allow_custom_kernels()
    jit_disabled = config.jit_disabled()
    soc_model = hardware.soc_model

    identity = None
    for stack in registry.stacks(op=op):
        for descriptor in stack.descriptors:
            if policy != "auto":
                if descriptor.backend != policy:
                    continue
            elif descriptor.backend == Backend.CUSTOM and not allow_custom:
                continue
            if descriptor.backend == Backend.REFERENCE and policy != Backend.REFERENCE:
                continue
            if descriptor.compile_mode == CompileMode.JIT and jit_disabled:
                continue
            if descriptor.unsupported_target_reasons(soc_model):
                continue
            if identity is not None:
                return None, _reason_with_policy(policy, "more than one viable implementation")
            identity = (descriptor.backend.value, descriptor.kernel_id)
    if identity is None:
        return None, _reason_with_policy(policy, "no viable implementation")
    return identity, ""


def plan_for(op):
    plan = _plans.get(op)
    if plan is None:
        from .catalog import definition

        operator = definition(op)
        if not operator.schema:
            plan = False
        else:
            plan = _Plan(operator)
        with _lock:
            _plans.setdefault(op, plan)
            plan = _plans[op]
    return plan or None


_get_registry = None
_current_hardware = None
_signatures = None
_is_compiling = None


def _format_query():
    global _signatures
    if _signatures is None:
        from ..runtime import signature as signatures

        _signatures = signatures
    return _signatures._batch_format_query


def _shape_key(plan, values, formats, device):
    key = []
    for position, is_tensor in enumerate(plan.tensor_flags):
        value = values[position]
        if is_tensor:
            key.append(None if value is None else (value.dtype, tuple(value.shape), value.is_contiguous()))
        else:
            key.append(value)
    return (tuple(key), formats, device)


def _guard(values, plan, torch):
    tensors = []
    for position, is_tensor in enumerate(plan.tensor_flags):
        if not is_tensor:
            continue
        value = values[position]
        if value is None:
            continue
        if type(value) is not torch.Tensor:
            raise _Ineligible("tensor subclass or non-Tensor argument")
        tensors.append(value)
    if not tensors:
        raise _Ineligible("no tensor arguments")
    device = tensors[0].device
    if device.type not in ("npu", "privateuseone"):
        raise _Ineligible("non-NPU device")
    for tensor in tensors:
        if tensor.device != device or tensor.layout is not torch.strided:
            raise _Ineligible("mixed devices or non-strided layout")
    if torch.overrides.has_torch_function(tensors) or torch.utils._python_dispatch.is_in_torch_dispatch_mode():
        raise _Ineligible("torch_function override or torch_dispatch mode active")
    if torch.npu.current_device() != device.index:
        raise _Ineligible("tensor device is not the current NPU device")
    return tensors, device


_PLAIN = 0
_FLAT_VIEW = 1
_FORMAT_CAST = 2


def _allocate(torch, torch_npu, out_specs):
    outputs = []
    for shape, dtype, device, mode, numel in out_specs:
        if mode == _PLAIN:
            outputs.append(torch.empty(shape, dtype=dtype, device=device))
        elif mode == _FLAT_VIEW:
            outputs.append(torch.empty(numel, dtype=dtype, device=device).view(shape))
        else:
            outputs.append(torch_npu.npu_format_cast(torch.empty(shape, dtype=dtype, device=device), 2))
    return outputs


def _adopt_outputs(out, specs, Tensor):
    count = len(specs)
    if count == 1 and type(out) is Tensor:
        given = (out,)
    elif (type(out) is tuple or type(out) is list) and len(out) == count:
        given = tuple(out)
    else:
        return None
    for tensor, spec in zip(given, specs):
        if type(tensor) is not Tensor:
            return None
        shape, dtype, device, _mode, _numel = spec
        if (
            tensor.dtype is not dtype
            or tensor.device != device
            or tuple(tensor.shape) != shape
            or not tensor.is_contiguous()
        ):
            return None
    return given


def _output_specs(torch, torch_npu, outputs, buffers):
    specs = []
    for spec in outputs:
        shape = tuple(spec.shape)
        dtype = getattr(torch, spec.dtype)
        numel = 1
        for extent in shape:
            numel *= extent
        plain = torch.empty(shape, dtype=dtype, device=spec.device)
        if int(torch_npu.get_npu_format(plain)) == 2:
            mode, buffer = _PLAIN, plain
        else:
            plain = None
            flat = torch.empty(numel, dtype=dtype, device=spec.device).view(shape)
            if int(torch_npu.get_npu_format(flat)) == 2:
                mode, buffer = _FLAT_VIEW, flat
            else:
                flat = None
                source = torch.empty(shape, dtype=dtype, device=spec.device)
                mode, buffer = _FORMAT_CAST, torch_npu.npu_format_cast(source, 2)
        specs.append((shape, dtype, spec.device, mode, numel))
        if buffers is not None:
            buffers.append(buffer)
    return tuple(specs)


_NOT_AN_ARGUMENT = object()
_REPEATED_ARGUMENT = object()


def _input_positions(values, inputs):
    identities = {}
    for position, value in enumerate(values):
        marker = id(value)
        if value is None:
            if marker not in identities:
                identities[marker] = position
            continue
        identities[marker] = None if marker in identities else position
    positions = []
    for tensor in inputs:
        position = identities.get(id(tensor), -1)
        if position == -1:
            return _NOT_AN_ARGUMENT
        if position is None:
            return _REPEATED_ARGUMENT
        positions.append(position)
    return tuple(positions)


_ND = 2
_BASE_FORMATS = frozenset((0, 1, 2, 30))


def _fold_base(codes):
    return tuple(_ND if code in _BASE_FORMATS else code for code in codes)


def _declares_only_nd(recipe):
    for parameter in recipe.tensor_parameters:
        if parameter.physical_layouts != ("ND",):
            return False
    return True


def _format_free(native, recipe, input_positions, inputs, values, tensor_flags):
    if native is None or recipe is None:
        return False
    if config.fastpath_query_formats_forced():
        return False
    if not _declares_only_nd(recipe):
        return False
    return _all_tensors_delivered(input_positions, inputs, values, tensor_flags)


def _adopt_format_free(plan, free):
    if plan.format_free is None:
        plan.format_free = free
    elif plan.format_free and not free:
        plan.format_free = False
        plan.hot = None


def _all_tensors_delivered(input_positions, inputs, values, tensor_flags):
    delivered = {position for position, tensor in zip(input_positions, inputs) if tensor is not None}
    required = {
        position for position, is_tensor in enumerate(tensor_flags) if is_tensor and values[position] is not None
    }
    return delivered == required


class _Template:
    __slots__ = (
        "native",
        "runner",
        "recipe",
        "adopt_out",
        "input_positions",
        "options",
        "inference",
        "out_meta",
        "descriptor",
        "hardware",
        "op",
        "dtypes",
        "layouts",
        "physical_layouts",
        "specializations",
    )

    def __init__(self, **fields):
        for name, value in fields.items():
            setattr(self, name, value)


def _needs_capture_probe(graph_capability, has_value_check):
    return graph_capability == GraphCapability.NOT_CAPTURABLE or has_value_check


def _template_key(plan, values, formats, device):
    key = []
    for position, is_tensor in enumerate(plan.tensor_flags):
        value = values[position]
        if is_tensor:
            key.append(None if value is None else (value.dtype, len(value.shape), value.is_contiguous()))
        else:
            key.append(value)
    return (tuple(key), formats, device)


def _signature_for(template, invocation):
    from ..runtime.signature import InputSignature

    shapes = tuple(() if tensor is None else tuple(tensor.shape) for tensor in invocation.inputs) + tuple(
        tuple(spec.shape) for spec in invocation.outputs
    )
    return InputSignature(
        op=template.op,
        dtypes=template.dtypes,
        shapes=shapes,
        layouts=template.layouts,
        physical_layouts=template.physical_layouts,
        specializations=template.specializations,
        inference=invocation.inference,
    )


def _reuse_template(plan, template, values, torch, arguments, formats):
    from . import runtime as oprt

    _tensors, invocation = oprt.metadata(plan.op, arguments, check_layouts=True, formats=formats)
    if invocation.inference != template.inference:
        return None
    if oprt._invocation_options(invocation) != template.options:
        return None
    outputs = invocation.outputs
    if len(outputs) != len(template.out_meta):
        return None
    input_positions = _input_positions(values, invocation.inputs)
    if input_positions != template.input_positions:
        return None
    out_specs = []
    for spec, (rank, dtype_name, device, mode) in zip(outputs, template.out_meta):
        shape = tuple(spec.shape)
        if len(shape) != rank or spec.dtype != dtype_name or spec.device != device:
            return None
        numel = 1
        for extent in shape:
            numel *= extent
        out_specs.append((shape, getattr(torch, dtype_name), device, mode, numel))
    descriptor = template.descriptor
    signature = _signature_for(template, invocation)
    if (
        descriptor.capability.unsupported_reasons(signature, template.hardware)
        or descriptor.unsupported_target_reasons(template.hardware.soc_model)
        or descriptor.admission_reasons(signature)
    ):
        return None
    recipe = template.recipe
    scalars = None if recipe is None else recipe.validate_attributes(invocation.attributes)
    free = _format_free(template.native, recipe, input_positions, invocation.inputs, values, plan.tensor_flags)
    with _lock:
        _adopt_format_free(plan, free)
    return _Entry(
        template.native,
        scalars,
        tuple(out_specs),
        input_positions,
        template.runner,
        dict(invocation.attributes),
        template.adopt_out,
    )


def _entry_for_new_shape(plan, values, key, formats, device, torch):
    template = plan.templates.get(_template_key(plan, values, formats, device))
    if template is None:
        return None
    arguments = dict(zip(plan.names, values))
    arguments.update(out=None, backend=None, kernel_id=None)
    entry = _reuse_template(plan, template, values, torch, arguments, None)
    if entry is None:
        return None
    _counters[3] += 1
    with _lock:
        _put_bounded(plan.entries, key, entry)
    return entry


def _build_entry(
    plan,
    values,
    key,
    torch,
    torch_npu,
    arguments,
    registry,
    template_key,
    out=None,
    formats=None,
):
    from .catalog import definition
    from . import runtime as oprt
    from ..runtime import current_hardware
    from ..runtime.dispatch import dispatch
    from ..runtime.runner import resolve_operator_runner, selected_runner, selection_options

    hardware = current_hardware()
    operator = definition(plan.op)
    request, _tensors, invocation = oprt.signature(plan.op, arguments, deferred=True, formats=formats)
    captured = []

    def request_once():
        signature = request()
        captured.append(signature)
        return signature

    input_positions = _input_positions(values, invocation.inputs)
    if input_positions is _NOT_AN_ARGUMENT:
        raise _Ineligible("infer returns tensors that are not call arguments", sticky=True)
    if input_positions is _REPEATED_ARGUMENT:
        raise _Ineligible("same tensor object occupies more than one argument slot")

    options = selection_options(oprt._invocation_options(invocation).items())
    facts = (invocation.outputs, invocation.inference, options) if options is not None else None
    kernel_id, runner = resolve_operator_runner(
        operator.op,
        (),
        arguments,
        request_once,
        hardware=hardware,
        facts=facts,
        backend=None,
        kernel_id=None,
        select=dispatch,
        formats=formats,
    )
    descriptor = registry.get(kernel_id)
    plan.needs_capture_probe = _needs_capture_probe(descriptor.graph_capability, plan.has_value_check)

    buffers = None if out is not None else []
    out_specs = _output_specs(torch, torch_npu, invocation.outputs, buffers)

    if out is None:
        outputs = buffers
    else:
        outputs = _adopt_outputs(out, out_specs, torch.Tensor)
        if outputs is None:
            raise _Ineligible("out= does not match the allocated output spec")
        outputs = list(outputs)
    runner(*(invocation.inputs + tuple(outputs)), **invocation.attributes)

    adapter = selected_runner(kernel_id, registry, prepare=True)
    native = getattr(adapter, "_native_runner", None)
    recipe = getattr(adapter, "recipe", None)
    if native is None or recipe is None:
        scalars = None
        adopt_out = False
    else:
        scalars = recipe.validate_attributes(invocation.attributes)
        adopt_out = not any(getattr(p, "alias_of", None) is not None for p in recipe.tensor_parameters)
    entry = _Entry(native, scalars, out_specs, input_positions, adapter, dict(invocation.attributes), adopt_out)

    free = _format_free(native, recipe, input_positions, invocation.inputs, values, plan.tensor_flags)
    skeleton = captured[0] if captured else request()
    template = _Template(
        native=native,
        runner=adapter,
        recipe=recipe,
        adopt_out=adopt_out,
        input_positions=input_positions,
        options=oprt._invocation_options(invocation),
        inference=invocation.inference,
        out_meta=tuple(
            (len(spec[0]), out_spec.dtype, out_spec.device, spec[3])
            for spec, out_spec in zip(out_specs, invocation.outputs)
        ),
        descriptor=descriptor,
        hardware=hardware,
        op=plan.op,
        dtypes=skeleton.dtypes,
        layouts=skeleton.layouts,
        physical_layouts=skeleton.physical_layouts,
        specializations=skeleton.specializations,
    )
    with _lock:
        _adopt_format_free(plan, free)
        _put_bounded(plan.entries, key, entry)
        _put_bounded(plan.templates, template_key, template)
    return entry, outputs


def _ensure_hot(plan, torch, torch_npu, context, query):
    if plan.hot is not None:
        return
    free = plan.format_free
    hot = _build_hot(plan, torch, torch_npu, context, query, free)
    with _lock:
        if plan.hot is None and plan.format_free is free:
            plan.hot = hot


def _restore_diagnostic(entry, tensors):
    validate = getattr(entry.runner, "_validate_storage", None)
    if validate is None:
        return
    try:
        validate(tensors)
    except ValueError:
        raise
    except Exception:  # pragma: no cover - 还原过程自身失败，保留原异常
        return


def _catlass_metadata(torch, torch_npu, tensors, device):
    """Read current Tensor slots in one call, or use the same key without a launcher."""
    from flashinfer.catlass_dsl import _launcher

    native = _launcher.tensor_ops()
    if native is not None:
        return native.tensor_metadata(tensors, device.index)

    metadata = []
    formats = {}
    for tensor in tensors:
        if tensor is None:
            metadata.append(None)
            continue
        if type(tensor) is not torch.Tensor or tensor.layout is not torch.strided or tensor.requires_grad:
            return None
        dev = tensor.device
        if dev == device:
            code = formats.get(id(tensor))
            if code is None:
                code = formats[id(tensor)] = torch_npu.get_npu_format(tensor)
        elif dev.type == "cpu":
            # A Host slot must never hit a device slot's entry. The contract
            # checks invocation.host_input_indices on each new key.
            code = None
        else:
            return None
        metadata.append((tensor.dtype, tensor.shape, tensor.stride(), code))
    return tuple(metadata)


def _catlass_allocator(torch, torch_npu, specs):
    """Prepare once after a successful launch, without retaining output tensors."""
    from flashinfer.catlass_dsl import _launcher

    native = _launcher.tensor_ops(probe=True)
    if native is not None:
        return native.output_allocator(specs)

    # An operator without a queued launch may warm up before another operator
    # loads the shared launcher. Upgrade its allocator on the next cache hit.
    allocate = None

    def allocate_outputs():
        nonlocal allocate
        if allocate is None:
            module = _launcher.tensor_ops()
            if module is None:
                return _allocate(torch, torch_npu, specs)
            allocate = module.output_allocator(specs)
        return allocate()

    return allocate_outputs


def _build_catlass_hot(plan, torch, torch_npu, context, hardware):
    """Cache exact, validated functional calls to a sole CATLASS implementation.

    No native package or ACLNN format adapter is required. Keep live tensors
    out of entries, including Host inputs. Only the declared tensor slots may
    be forwarded to the runner, in order, with absent trailing slots omitted.
    """
    from ..runtime import dispatch
    from ..runtime.runner import selected_runner, selection_options
    from .catalog import definition
    from .runtime import signature

    operator = definition(plan.op)
    registry, revision, env = context
    env_matches = _make_env_matcher(env)
    guard = operator.fastpath_guard
    validate = operator.validate_values
    declarations = operator.arguments
    types = {"int": int, "float": float, "bool": bool, "str": str, "Tensor": torch.Tensor}
    fields = tuple((types[kind.rstrip("?")], kind.endswith("?")) for kind, *_ in declarations)
    entries = plan.entries
    bind = plan.bind
    tracing = getattr(getattr(torch, "jit", None), "is_tracing", None)
    identity = plan.sole_identity
    current_device = torch.npu.current_device
    capturing = torch_npu.npu.is_current_stream_capturing
    in_dispatch_mode = torch.utils._python_dispatch.is_in_torch_dispatch_mode
    has_torch_function = torch.overrides.has_torch_function
    Tensor = torch.Tensor

    def hot(args, kwargs):
        if _is_compiling is not None and _is_compiling():
            return MISS
        if _get_registry() is not registry or registry._revision != revision or not env_matches():
            return _SLOW
        if kwargs.get("out") is not None or (tracing is not None and tracing()) or in_dispatch_mode():
            return MISS
        backend = kwargs.get("backend")
        kernel_id = kwargs.get("kernel_id")
        if (
            (backend is not None and type(backend) not in (str, Backend))
            or (kernel_id is not None and type(kernel_id) is not str)
            or (backend == "auto" and config.default_backend() != "auto")
        ):
            return MISS
        try:
            values, _ = bind(args, kwargs)
        except _Ineligible:
            return MISS

        # Exact schema types keep e.g. False, 0 and 0.0 from sharing an
        # entry. Let Torch handle conversions and report schema errors.
        tensors = []
        scalars = []
        for value, (expected, optional) in zip(values, fields):
            if type(value) is not expected and not (optional and value is None):
                return MISS
            if expected is Tensor:
                tensors.append(value)
            else:
                if type(value) is int and not -(1 << 63) <= value < (1 << 63):
                    return MISS
                scalars.append(value.hex() if type(value) is float else value)
        if not tensors or tensors[0] is None or has_torch_function(tensors):
            return MISS
        device = tensors[0].device
        if device.type not in ("npu", "privateuseone") or device.index != current_device() or capturing():
            return MISS
        metadata = _catlass_metadata(torch, torch_npu, tensors, device)
        if metadata is None:
            return MISS
        key = (device, metadata, tuple(scalars))
        entry = entries.get(key)
        # A scoped registry in another thread may have replaced the plan
        # while this call was querying metadata.
        if plan.hot is not hot:
            return MISS
        if guard is not None or validate is not None or entry is None:
            arguments = dict(zip(plan.names, values), out=None, backend=backend, kernel_id=kernel_id)
            if guard is not None and not guard(arguments):
                return MISS

        if entry is None:
            formats = {id(t): m[-1] for t, m in zip(tensors, metadata) if m is not None}
            request, _, invocation = signature(plan.op, arguments, formats=formats)
            inputs = invocation.inputs
            if (
                len(inputs) > len(tensors)
                or any(t is not arg for t, arg in zip(inputs, tensors))
                or any(t is not None for t in tensors[len(inputs) :])
                or selection_options(invocation.attributes.items()) is None
            ):
                return MISS
            decision = dispatch(request, hardware, backend=backend, kernel_id=kernel_id, registry=registry)
            if decision.kernel_id != identity[1]:
                return MISS
            runner = selected_runner(decision.kernel_id, registry)
            # Match execute(): contract and admission before value checks.
            if validate is not None:
                validate(arguments)
            outputs = []
            specs = _output_specs(torch, torch_npu, invocation.outputs, outputs)
            runner(*inputs, *outputs, **invocation.attributes)
            allocate = _catlass_allocator(torch, torch_npu, specs)
            with _lock:
                if plan.hot is hot:
                    _put_bounded(entries, key, (runner, len(inputs), invocation.attributes, allocate))
            _counters[1] += 1
        else:
            runner, count, attributes, allocate = entry
            if validate is not None:
                validate(arguments)
            outputs = allocate()
            runner(*tensors[:count], *outputs, **attributes)
            _counters[0] += 1
        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    return hot


def _build_hot(plan, torch, torch_npu, context, query, format_free):
    torch_module = torch
    Tensor = torch.Tensor
    strided = torch.strided
    empty = torch.empty
    has_torch_function = torch.overrides.has_torch_function
    in_dispatch_mode = torch.utils._python_dispatch.is_in_torch_dispatch_mode
    current_device = torch.npu.current_device
    format_cast = torch_npu.npu_format_cast
    capturing = torch_npu.npu.is_current_stream_capturing
    compiling = _is_compiling
    get_registry = _get_registry
    built_registry = context[0]
    built_revision = context[1]
    env_matches = _make_env_matcher(context[2])
    if format_free:

        def batch_formats(probe):
            return (_ND,) * len(probe)

    else:
        raw_formats, base = query[1], _BASE_FORMATS

        def batch_formats(probe):
            return tuple(_ND if code in base else code for code in raw_formats(probe))

    counters = _counters

    entries = plan.entries
    index = plan.index
    names = plan.names
    defaults = plan.defaults
    positions = tuple(enumerate(plan.tensor_flags))
    positional_count = plan.positional_count
    needs_capture_probe = plan.needs_capture_probe
    missing = inspect.Parameter.empty
    framework_defaults = _FRAMEWORK_DEFAULTS
    no_default = _NO_DEFAULT
    plain, flat_view = _PLAIN, _FLAT_VIEW
    adopt = _adopt_outputs
    identity = plan.sole_identity

    validate = None
    if plan.has_value_check and config.value_validation_enabled():
        from .catalog import definition

        validate = definition(plan.op).validate_values

    def hot(args, kwargs):
        if compiling is not None and compiling():
            return MISS
        if get_registry() is not built_registry or built_registry._revision != built_revision or not env_matches():
            return _SLOW
        given = len(args)
        if given > positional_count:
            return MISS
        values = list(args) + list(defaults[given:])
        out = None
        if kwargs:
            for key, value in kwargs.items():
                position = index.get(key)
                if position is None:
                    if value is framework_defaults.get(key, no_default) or (key == "backend" and value == "auto"):
                        continue
                    if key == "out":
                        out = value
                        continue
                    if key == "backend":
                        if value != identity[0]:
                            return _SLOW
                        continue
                    if key == "kernel_id":
                        if value != identity[1]:
                            return _SLOW
                        continue
                    return _SLOW
                if position < given:
                    return _SLOW
                values[position] = value

        tensors = []
        shape_key = []
        device = None
        for position, is_tensor in positions:
            value = values[position]
            if is_tensor:
                if value is None:
                    shape_key.append(None)
                    continue
                if type(value) is not Tensor:
                    return _SLOW
                if value.layout is not strided:
                    return _SLOW
                if device is None:
                    device = value.device
                    if device.type not in ("npu", "privateuseone"):
                        return _SLOW
                elif value.device != device:
                    return _SLOW
                tensors.append(value)
                shape_key.append((value.dtype, tuple(value.shape), value.is_contiguous()))
            else:
                if value is missing:
                    return _SLOW
                shape_key.append(value)
        if device is None:
            return _SLOW
        if has_torch_function(tensors) or in_dispatch_mode():
            return _SLOW
        if current_device() != device.index:
            return _SLOW
        if needs_capture_probe and capturing():
            return _SLOW
        if validate is not None:
            validate(dict(zip(names, values)))

        if out is None:
            probe = tensors
        elif type(out) is Tensor:
            probe = tensors + [out]
        elif type(out) is tuple or type(out) is list:
            for buffer in out:
                if type(buffer) is not Tensor:
                    return _SLOW
            probe = tensors + list(out)
        else:
            return _SLOW
        formats = tuple(batch_formats(probe))
        count = len(tensors)

        trimmed = formats[:count]
        cache_key = (tuple(shape_key), trimmed, device)
        entry = entries.get(cache_key)
        if entry is None:
            entry = _entry_for_new_shape(plan, values, cache_key, trimmed, device, torch_module)
            if entry is None:
                return _SLOW
        else:
            counters[0] += 1

        if out is None:
            outputs = []
            for shape, dtype, out_device, mode, numel in entry.out_specs:
                if mode == plain:
                    outputs.append(empty(shape, dtype=dtype, device=out_device))
                elif mode == flat_view:
                    outputs.append(empty(numel, dtype=dtype, device=out_device).view(shape))
                else:
                    outputs.append(format_cast(empty(shape, dtype=dtype, device=out_device), 2))
            outputs = tuple(outputs)
        else:
            if not entry.adopt_out:
                return _SLOW
            outputs = adopt(out, entry.out_specs, Tensor)
            if outputs is None:
                return _SLOW
            for fmt in formats[count:]:
                if fmt != 2:
                    return _SLOW
        inputs = tuple(values[position] for position in entry.input_positions)
        scalars = entry.scalars
        if scalars is None:
            entry.runner(*(inputs + outputs), **entry.attributes)
        elif scalars:
            try:
                entry.native(inputs + outputs, scalars)
            except RuntimeError:
                _restore_diagnostic(entry, inputs + outputs)
                raise
        else:
            try:
                entry.native(inputs + outputs)
            except RuntimeError:
                _restore_diagnostic(entry, inputs + outputs)
                raise
        return outputs[0] if len(outputs) == 1 else outputs

    return hot


def fast_call(op, args, kwargs):
    plan = _plans.get(op)
    if plan is not None and plan is not False:
        hot = plan.hot
        if hot is not None:
            result = hot(args, kwargs)
            if result is not _SLOW:
                return result
    if config.fastpath_disabled():
        return MISS
    plan = plan_for(op)
    if plan is None:
        _counters[2] += 1
        _note("operator has no schema/infer hook")
        return MISS
    torch = sys.modules.get("torch")
    torch_npu = sys.modules.get("torch_npu")
    if torch is None or torch_npu is None:
        return MISS
    global _get_registry, _current_hardware, _is_compiling
    if _get_registry is None:
        from ..runtime.registry import get_global_registry
        from ..runtime import current_hardware

        _get_registry = get_global_registry
        _current_hardware = current_hardware
        _is_compiling = getattr(torch.compiler, "is_compiling", None)
    # Dynamo cannot trace the scoped registry's ContextVar.get().
    if _is_compiling is not None and _is_compiling():
        return MISS
    registry = _get_registry()
    context = _context_token(registry)
    if plan.context != context:
        with _lock:
            plan.entries.clear()
            plan.templates.clear()
            plan.ineligible = None
            plan.query_retries = _QUERY_RETRIES
            plan.context = context
            plan.hot = None
            plan.format_free = None
            plan.needs_capture_probe = True
    if plan.ineligible == context:
        _counters[2] += 1
        _note(plan.ineligible_reason)
        return MISS
    try:
        hardware = _current_hardware()
        sole = (context, hardware.soc_model)
        if plan.sole != sole:
            identity, reason = _sole_implementation(registry, plan.op, hardware)
            if identity is None:
                raise _Ineligible(reason, sticky=True)
            plan.sole_identity = identity
            plan.sole = sole
        if plan.sole_identity[0] == Backend.CATLASS_DSL.value:
            hot = _build_catlass_hot(plan, torch, torch_npu, context, hardware)
            with _lock:
                if plan.context != context:
                    return MISS
                plan.hot = hot
            result = hot(args, kwargs)
            return MISS if result is _SLOW else result
        values, out = plan.bind(args, kwargs)
        tensors, device = _guard(values, plan, torch)
        query = _format_query()
        if query is None:
            plan.query_retries -= 1
            raise _Ineligible("ACLNN adapter not loaded yet", sticky=plan.query_retries <= 0)
        formats = _fold_base(query[1](tensors))

        if plan.needs_capture_probe and torch_npu.npu.is_current_stream_capturing():
            raise _Ineligible("stream capture active")

        if plan.has_value_check and config.value_validation_enabled():
            from .catalog import definition

            definition(plan.op).validate_values(dict(zip(plan.names, values)))

        key = _shape_key(plan, values, formats, device)
        entry = plan.entries.get(key)
        if entry is None:
            arguments = dict(zip(plan.names, values))
            arguments.update(out=None, backend=None, kernel_id=None)
            format_map = dict(zip(map(id, tensors), formats))
            template_key = _template_key(plan, values, formats, device)
            template = plan.templates.get(template_key)
            if template is not None:
                entry = _reuse_template(plan, template, values, torch, arguments, format_map)
                if entry is not None:
                    _counters[3] += 1
            if entry is not None:
                with _lock:
                    _put_bounded(plan.entries, key, entry)
            else:
                entry, outputs = _build_entry(
                    plan,
                    values,
                    key,
                    torch,
                    torch_npu,
                    arguments,
                    registry,
                    out=out,
                    formats=format_map,
                    template_key=template_key,
                )
                _counters[1] += 1
                _ensure_hot(plan, torch, torch_npu, context, query)
                return outputs[0] if len(outputs) == 1 else tuple(outputs)
        else:
            _counters[0] += 1
        if out is None:
            outputs = _allocate(torch, torch_npu, entry.out_specs)
        else:
            if not entry.adopt_out:
                raise _Ineligible("kernel declares aliasing outputs")
            outputs = _adopt_outputs(out, entry.out_specs, torch.Tensor)
            if outputs is None:
                raise _Ineligible("out= does not match the allocated output spec")
            if any(code not in _BASE_FORMATS for code in query[1](outputs)):
                raise _Ineligible("out= is not ND")
        inputs = tuple(values[position] for position in entry.input_positions)
        if entry.scalars is None:
            entry.runner(*(inputs + tuple(outputs)), **entry.attributes)
        else:
            payload = inputs + tuple(outputs)
            try:
                if entry.scalars:
                    entry.native(payload, entry.scalars)
                else:
                    entry.native(payload)
            except RuntimeError:
                _restore_diagnostic(entry, payload)
                raise
        _ensure_hot(plan, torch, torch_npu, context, query)
        return outputs[0] if len(outputs) == 1 else tuple(outputs)
    except _Ineligible as ineligible:
        reason = ineligible.reason
        if ineligible.sticky:
            with _lock:
                plan.ineligible_reason = reason
                plan.ineligible = context
                plan.hot = None
                plan.templates.clear()
                plan.format_free = None
                plan.needs_capture_probe = True
        _counters[2] += 1
        _note(reason)
        return MISS


def invalidate():
    with _lock:
        for plan in _plans.values():
            if plan:
                plan.entries.clear()
                plan.templates.clear()
                plan.context = None
                plan.hot = None
                plan.format_free = None
                plan.needs_capture_probe = True


__all__ = ["MISS", "fast_call", "invalidate", "plan_for", "reasons", "reset_stats", "stats"]
