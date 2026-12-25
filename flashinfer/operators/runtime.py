"""Common functional/out/fake execution for declaratively registered operators."""

from dataclasses import replace
from functools import lru_cache
from types import SimpleNamespace

from flashinfer.runtime import (
    GraphCapability,
    SchemaError,
    build_signature,
    current_hardware,
    dispatch,
    get_global_registry,
)
from flashinfer.runtime.runner import resolve_operator_runner, selection_options
from flashinfer.runtime.signature import _NPU_LAYOUTS, _physical_layouts
from .catalog import definition
from .definition import Invocation, torch_attribute


def allocate_output(specification):
    """Allocate a fresh public output with the declared row-major ND storage."""
    import torch

    output = torch.empty(specification.shape, dtype=getattr(torch, specification.dtype), device=specification.device)
    if output.device.type == torch._C._get_privateuse1_backend_name():
        import torch_npu

        # TorchNPU labels four-dimensional empty/empty_like tensors NCHW,
        # including empty_with_format(..., acl_format=2) on this runtime.
        # Only fresh framework outputs are converted; supplied out stays intact.
        output = torch_npu.npu_format_cast(output, 2)
    return output


def metadata(name, arguments, *, check_layouts=False, formats=None):
    operator = definition(name)
    if operator.infer is None:
        raise SchemaError("operator uses its existing domain frontend: " + operator.op)
    layouts = None
    if check_layouts:
        import torch

        npu_backend = torch._C._get_privateuse1_backend_name()
        layouts = {}
        pending = []
        for key, tensor in arguments.items():
            if isinstance(tensor, torch.Tensor):
                if tensor.device.type == npu_backend:
                    layouts[key] = None
                    pending.append((key, tensor))
                else:
                    layouts[key] = "ND" if tensor.is_contiguous() else "strided"
        if pending:
            from flashinfer.runtime.signature import batch_format_codes

            operands = tuple(tensor for _, tensor in pending)
            codes = None
            if formats is not None:
                codes = tuple(formats.get(id(tensor)) for tensor in operands)
                if any(code is None for code in codes):
                    codes = None
            if codes is None:
                codes = batch_format_codes(operands)
            if codes is None:
                import torch_npu

                codes = tuple(torch_npu.get_npu_format(tensor) for tensor in operands)
            for (key, _), code in zip(pending, codes):
                layouts[key] = _NPU_LAYOUTS.get(code, "unknown")
    invocation = operator.infer(arguments, layouts)
    if not isinstance(invocation, Invocation) or len(invocation.outputs) != len(operator.output_names):
        raise SchemaError("operator infer hook must return logical inputs and output metadata")
    import torch

    supplied = arguments.get("out")
    if supplied is not None:
        if len(invocation.outputs) == 1 and isinstance(supplied, torch.Tensor):
            supplied = (supplied,)
        if not isinstance(supplied, (tuple, list)) or len(supplied) != len(invocation.outputs):
            raise ValueError("out must supply every declared output Tensor")
        outputs = tuple(supplied)
    else:
        outputs = tuple(
            SimpleNamespace(
                shape=tuple(s.shape), dtype=getattr(torch, s.dtype), device=s.device, is_contiguous=lambda: True
            )
            for s in invocation.outputs
        )
    for output, expected in zip(outputs, invocation.outputs):
        if tuple(output.shape) != tuple(expected.shape) or str(output.dtype).removeprefix("torch.") != expected.dtype:
            raise ValueError("out shape/dtype differs from operator output metadata")
    tensors = invocation.inputs + outputs
    if check_layouts and supplied is not None:
        from flashinfer.jit.tensor_adapter import _reject_output_overlap

        parameters = tuple(
            SimpleNamespace(role="input" if i < len(invocation.inputs) else "output") for i in range(len(tensors))
        )
        _reject_output_overlap(parameters, tensors)
    device = next(t.device for t in tensors if t is not None)
    host_inputs = frozenset(invocation.host_input_indices)
    if any(type(i) is not int or not 0 <= i < len(invocation.inputs) for i in host_inputs):
        raise SchemaError("host input positions must refer to declared inputs")
    if any(
        t is not None and t.device != device and not (i in host_inputs and t.device.type == "cpu")
        for i, t in enumerate(tensors)
    ):
        raise ValueError("operator Tensors must share one device")
    return tensors, invocation


def signature(name, arguments, *, deferred=False, formats=None):
    operator = definition(name)
    tensors, invocation = metadata(name, arguments, check_layouts=True, formats=formats)

    def build():
        return _invocation_signature(operator, tensors, invocation, formats)

    return (build if deferred else build()), tensors, invocation


def _invocation_options(invocation):
    options = dict(invocation.specializations)
    options.update(("attribute." + key, value) for key, value in invocation.attributes.items())
    return options


def _invocation_signature(operator, tensors, invocation, formats=None):
    facts = _invocation_options(invocation)
    facts["tensor_contract"] = "supported"
    facts["tensor_contiguity"] = "".join("x" if t is None else "1" if t.is_contiguous() else "0" for t in tensors)
    output_count = len(invocation.outputs)
    split = len(tensors) - output_count
    inputs_physical = _physical_layouts(tensors[:split], formats)
    result = build_signature(
        operator.op,
        tensors,
        inference=invocation.inference,
        specializations=facts,
        physical_layouts=inputs_physical + ("ND",) * output_count,
        absent_dtype="none",
    )
    physical = result.physical_layouts
    if not any(inputs_physical) and not any(_physical_layouts(tensors[split:])):
        physical = ("ND",) * output_count
    if physical is result.physical_layouts:
        return result
    return replace(result, physical_layouts=physical)


def execute(name, arguments):
    import torch

    operator = definition(name)
    request, tensors, invocation = signature(name, arguments, deferred=True)
    # A prebuilt request already carries the semantic facts. For lazy construction,
    # include inferred outputs and semantic flags alongside the raw schema arguments.
    facts = ()
    if callable(request):
        options = selection_options(_invocation_options(invocation).items())
        facts = (invocation.outputs, invocation.inference, options) if options is not None else None
    kid, runner = resolve_operator_runner(
        operator.op,
        (),
        arguments,
        request,
        hardware=current_hardware(),
        facts=facts,
        backend=arguments.get("backend"),
        kernel_id=arguments.get("kernel_id"),
        select=dispatch,
    )
    if any(t is not None and t.device.type == torch._C._get_privateuse1_backend_name() for t in tensors):
        import torch_npu

        if (
            torch_npu.npu.is_current_stream_capturing()
            and get_global_registry().get(kid).graph_capability == GraphCapability.NOT_CAPTURABLE
        ):
            raise SchemaError(operator.name + " graph_capability=NOT_CAPTURABLE")
    if operator.validate_values is not None:
        operator.validate_values(arguments)
    outputs = tensors[-len(invocation.outputs) :]
    if arguments.get("out") is None:
        outputs = tuple(allocate_output(s) for s in invocation.outputs)
        tensors = invocation.inputs + outputs
    runner(*tensors, **invocation.attributes)
    return outputs[0] if len(outputs) == 1 else outputs


def fake(name, arguments):
    import torch

    _, invocation = metadata(name, arguments)
    if arguments.get("out") is not None:
        return None
    outputs = tuple(torch.empty(s.shape, dtype=getattr(torch, s.dtype), device=s.device) for s in invocation.outputs)
    return outputs[0] if len(outputs) == 1 else outputs


@lru_cache(maxsize=None)
def public_function(name):
    from .catalog import _record
    from .definition import schema_arguments, signature as python_signature

    record = _record(name)
    if not record["export"]:
        import importlib

        operator = definition(record["op"])
        if operator.public_entry is None:
            raise SchemaError("operator has no public function: " + operator.op)
        module, attribute = operator.public_entry.split(":", 1)
        return getattr(importlib.import_module(module), attribute)
    name = record["name"]
    # A model-owned operator registers under its model, so the facade reaches
    # neither its registration nor its declaration by the public Python name.
    op = record["op"]
    registered = torch_attribute(name, record["model"])
    # Building the facade reads only generated metadata. Authoring can repair
    # stale source digests; every execution still validates its installed hooks.
    public_signature = python_signature(
        schema_arguments(record["schema"])[0]
        + (("object", "out", None, True), ("str?", "backend", None, True), ("str?", "kernel_id", None, True))
    )
    output_names = tuple(record["output_names"])

    operator_identity = record["op"]
    hooks = []

    def call(*args, **kwargs):
        if not hooks:
            from flashinfer.aclnn._ops import ensure_registered
            from .fastpath import MISS, fast_call

            ensure_registered()
            hooks.append((MISS, fast_call))
        MISS, fast_call = hooks[0]

        result = fast_call(operator_identity, args, kwargs)
        if result is not MISS:
            return result

        import torch

        bound = public_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = dict(bound.arguments)
        out = arguments.pop("out")
        arguments["backend"] = getattr(arguments.get("backend"), "value", arguments.get("backend"))
        if out is None:
            if not any(isinstance(v, torch.Tensor) for v in arguments.values()):
                _, invocation = metadata(op, arguments, check_layouts=True)
                outputs = tuple(allocate_output(spec) for spec in invocation.outputs)
                getattr(torch.ops.flashinfer, registered + "_out")(**arguments, **dict(zip(output_names, outputs)))
                return outputs[0] if len(outputs) == 1 else outputs
            return getattr(torch.ops.flashinfer, registered)(**arguments)
        outputs = (out,) if len(output_names) == 1 and isinstance(out, torch.Tensor) else out
        if not isinstance(outputs, (tuple, list)) or len(outputs) != len(output_names):
            raise ValueError("out must supply every declared output Tensor")
        getattr(torch.ops.flashinfer, registered + "_out")(**arguments, **dict(zip(output_names, outputs)))
        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    call.__name__ = name
    call.__qualname__ = name
    call.__module__ = "flashinfer." + record["domain"]
    call.__doc__ = record["description"]
    call.__signature__ = public_signature
    return call


@lru_cache(maxsize=1)
def torch_declarations():
    from .catalog import entries
    from flashinfer.jit.torch_library import AscendCOp

    declarations = []
    for record in entries():
        operator = definition(record["op"])
        if not record["export"]:
            provider = operator.torch_declarations
            if provider is None:
                import importlib

                provider = getattr(importlib.import_module(record["module"]), "torch_declarations", None)
            if provider is not None:
                declarations.extend(provider())
            continue
        for out in (False, True):
            schema, binding = operator.torch_schema(out=out)

            def wrapper(implementation, name=operator.op, binding=binding, outputs=operator.output_names, out=out):
                def invoke(*args, **kwargs):
                    bound = binding.bind(*args, **kwargs)
                    bound.apply_defaults()
                    arguments = dict(bound.arguments)
                    if out:
                        arguments["out"] = tuple(arguments.pop(n) for n in outputs)
                    result = implementation(name, arguments)
                    return None if out else result

                return invoke

            declarations.append(
                AscendCOp(
                    operator.torch_name + ("_out" if out else ""),
                    schema,
                    wrapper(execute),
                    wrapper(fake),
                    tuple(operator.output_names) if out else (),
                )
            )
    return tuple(declarations)
