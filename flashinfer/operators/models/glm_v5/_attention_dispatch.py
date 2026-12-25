"""GLM paged attention: cache dispatch metadata, never tensors or launch buffers."""

from dataclasses import replace

from flashinfer import config
from flashinfer.runtime import Backend, current_hardware, dispatch, get_global_registry
from flashinfer.runtime.dispatch import admit_operator_profile, operator_runner_profiles, remember_operator_runner
from flashinfer.runtime.runner import selected_runner


def _torch_declaration(contract, out):
    """Keep the original model-qualified functional/out ABI and FakeTensor hooks."""
    from flashinfer.jit.torch_library import AscendCOp
    from flashinfer.operators.runtime import execute, fake

    schema, binding = contract.torch_schema(out=out)
    outputs = contract.output_names if out else ()

    def wrap(implementation):
        def invoke(*args, **kwargs):
            bound = binding.bind(*args, **kwargs)
            bound.apply_defaults()
            arguments = bound.arguments
            if out:
                arguments["out"] = tuple(arguments.pop(name) for name in outputs)
            result = implementation(contract.op, arguments)
            return None if out else result

        return invoke

    return AscendCOp(contract.torch_name + ("_out" if out else ""), schema, wrap(execute), wrap(fake), outputs)


def _empty(spec):
    import torch
    import torch_npu

    # Our 1D/3D outputs normally already have ND storage. Do not perform a
    # redundant format cast, or retain a previous call's writable buffers.
    tensor = torch.empty(spec.shape, dtype=getattr(torch, spec.dtype), device=spec.device)
    return tensor if torch_npu.get_npu_format(tensor) == 2 else torch_npu.npu_format_cast(tensor, 2)


class SparseAttention:
    """A typed eager entry backed by the same contract as the registered Torch ops."""

    def __init__(self, contract):
        self.contract = contract
        self.names = tuple(name for dtype, name, _, _ in contract.arguments if dtype.startswith("Tensor"))
        self.required = sum(dtype == "Tensor" for dtype, *_ in contract.arguments)
        self.torch_name = contract.torch_name.split("::")[1]

    def definition(self, entry):
        contract = self.contract
        entry.__module__ = "flashinfer." + contract.model
        entry.__doc__ = contract.description
        entry.__signature__ = contract.public_signature
        return replace(
            contract,
            schema="",
            public_entry=f"flashinfer.operators.models.{contract.model}.{contract.name}.operator:{entry.__name__}",
            torch_declarations=lambda: tuple(_torch_declaration(contract, out) for out in (False, True)),
        )

    def __call__(self, tensors, attrs, out, backend, kernel_id):
        import torch

        from flashinfer.aclnn._ops import ensure_registered

        ensure_registered()
        backend = getattr(backend, "value", backend)
        # Keep tracing, capture, tensor overrides, INT8 and supplied buffers on
        # the registered path (including output overlap and graph checks).
        if (
            out is None
            and not torch.compiler.is_compiling()
            and not torch.jit.is_tracing()
            and not config.fastpath_disabled()
            and (backend is None or type(backend) is str and backend in ("auto", "catlass_dsl"))
            and (kernel_id is None or type(kernel_id) is str)
            and type(attrs["softmax_scale"]) is float
            and type(attrs["return_softmax_lse"]) is bool
            and type(attrs.get("sparse_mode", 3)) is int
            and type(tensors[0]) is torch.Tensor
            and tensors[0].device.type == "npu"
            and not torch.utils._python_dispatch.is_in_torch_dispatch_mode()
            and not torch.overrides.has_torch_function(tensors)
            and not torch.npu.is_current_stream_capturing()
        ):
            result = self._eager(torch, tensors, attrs, backend, kernel_id)
            if result is not None:
                return result

        arguments = dict(zip(self.names, tensors), **attrs, backend=backend, kernel_id=kernel_id)
        if out is None:
            return getattr(torch.ops.flashinfer, self.torch_name)(**arguments)
        if not isinstance(out, (tuple, list)) or len(out) != len(self.contract.output_names):
            raise ValueError("out must supply every declared output Tensor")
        arguments.update(zip(self.contract.output_names, out))
        getattr(torch.ops.flashinfer, self.torch_name + "_out")(**arguments)
        return tuple(out)

    def _eager(self, torch, tensors, attrs, backend, kernel_id):
        import torch_npu

        device = tensors[0].device
        if torch.npu.current_device() != device.index:
            return None
        # Position, not identity, defines the ABI: ORI and CMP may alias at
        # warmup and come from independent tensors on the very next call.
        metadata = []
        for t in tensors:
            if t is None:
                if len(metadata) < self.required:
                    return None
                metadata.append(None)
            elif (
                type(t) is not torch.Tensor
                or t.device != device
                or t.layout != torch.strided
                or t.requires_grad
                or t.dtype == torch.int8
            ):
                return None
            else:
                metadata.append((t.dtype, t.shape, t.stride(), torch_npu.get_npu_format(t)))
        profile = (
            "glm_paged",
            device,
            tuple(metadata),
            attrs["softmax_scale"].hex(),
            attrs.get("sparse_mode"),
            attrs["return_softmax_lse"],
        )
        hardware = current_hardware()
        registry = get_global_registry()
        selector = (self.contract.op, backend, kernel_id)
        profiles = operator_runner_profiles(registry, selector, hardware)
        plan = profiles.get(profile) if profiles is not None else None
        if plan is None:
            from flashinfer.operators.runtime import signature

            arguments = dict(zip(self.names, tensors), **attrs, backend=backend, kernel_id=kernel_id)
            formats = {id(t): meta[-1] for t, meta in zip(tensors, metadata) if meta is not None}
            request, _, invocation = signature(self.contract.op, arguments, formats=formats)
            decision = dispatch(request, hardware, backend=backend, kernel_id=kernel_id, registry=registry)
            if decision.backend != Backend.CATLASS_DSL:
                return None
            profiles = admit_operator_profile(registry, selector, hardware, request, decision)
            runner = selected_runner(decision.kernel_id, registry, prepare=True)
            specs = invocation.outputs
        else:
            runner, specs = plan
        outputs = (_empty(specs[0]), _empty(specs[1]))
        # The normal Runner rechecks live query offsets and stream quotas and
        # binds current pointers, page pitches and scale on every invocation.
        runner(*tensors, *outputs, **attrs)
        if plan is None and profiles is not None:
            remember_operator_runner(profiles, profile, (runner, specs))
        return outputs
