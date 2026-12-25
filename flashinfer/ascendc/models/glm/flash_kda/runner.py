"""Map disabled final_state and host cu_seqlens metadata for native FiGlmFlashKda."""

from dataclasses import dataclass, replace

from flashinfer.jit.tensor_adapter import package_tensor_runner


NATIVE_ATTR_NAMES = (
    "scale",
    "lower_bound",
    "epsilon",
    "state_v_first",
    "output_final_state",
)


def admission(recipe, signature):
    from flashinfer.ascendc._runtime import native_admission

    attrs = dict(signature.specializations)
    enabled = attrs.get("attribute.output_final_state") == "True"
    # Public OperatorDefinition tensor order:
    #   [0..9: q..checkpoint_offsets, 10: checkpoint_output, 11: attn_out, 12: final_state]
    # Native ACLNN tensor order:
    #   [0..9: q..checkpoint_offsets, 10: attn_out, 11: final_state, 12: checkpoint_output]
    if len(signature.shapes) != 13 or len(signature.dtypes) != 13:
        return ("unexpected glm.flash_kda tensor arity",)
    ckpt_shape = signature.shapes[10]
    ckpt_dtype = signature.dtypes[10]
    ckpt_enabled = ckpt_dtype != "none" and ckpt_shape != ()
    final_shape = signature.shapes[12]
    if not enabled:
        if final_shape != (0,):
            return ("disabled final_state output must have shape (0,)",)
        final_shape = (1,)
    native_shapes = signature.shapes[:10] + (signature.shapes[11], final_shape, ckpt_shape if ckpt_enabled else (1,))
    native_dtypes = signature.dtypes[:10] + (
        signature.dtypes[11],
        signature.dtypes[12],
        ckpt_dtype if ckpt_enabled else "float32",
    )
    signature = replace(signature, shapes=native_shapes, dtypes=native_dtypes)
    reasons = native_admission(recipe, signature)
    if reasons:
        return reasons
    try:
        values = {}
        for parameter in recipe.attributes:
            if parameter.name == "cu_seqlens_host":
                values[parameter.name] = (0,)
                continue
            if parameter.name == "output_checkpoint_state":
                values[parameter.name] = ckpt_enabled
                continue
            value = attrs["attribute." + parameter.name]
            values[parameter.name] = (
                value == "True"
                if parameter.dtype == "bool"
                else int(value)
                if parameter.dtype == "int64"
                else float(value)
                if parameter.dtype == "float64"
                else value
            )
        recipe.validate_attributes(values)
    except (KeyError, ValueError, TypeError) as error:
        return (str(error),)
    return ()


@dataclass(frozen=True)
class FlashKdaRunner:
    native: object

    def __call__(
        self,
        q,
        k,
        v,
        g,
        beta,
        a_log,
        dt_bias,
        initial_state,
        cu_seqlens,
        checkpoint_offsets,
        checkpoint_output,
        attn_out,
        final_state,
        **attributes,
    ):
        if not attributes["output_final_state"]:
            # The native kernel never writes final_state when disabled.
            # Supplied public out tensors stay empty and preserve their identity.
            final_state = final_state.new_empty((1,))
        output_checkpoint_state = checkpoint_output is not None
        ckpt_out_buf = checkpoint_output if output_checkpoint_state else final_state.new_empty((1,))
        cu_seqlens_host = (0,) if cu_seqlens is None else tuple(int(x) for x in cu_seqlens.cpu().tolist())
        native_attrs = {name: attributes[name] for name in NATIVE_ATTR_NAMES}
        return self.native(
            q,
            k,
            v,
            g,
            beta,
            a_log,
            dt_bias,
            initial_state,
            cu_seqlens,
            checkpoint_offsets,
            attn_out,
            final_state,
            ckpt_out_buf,
            cu_seqlens_host=cu_seqlens_host,
            output_checkpoint_state=output_checkpoint_state,
            **native_attrs,
        )


def make_runner(module, spec, recipe):
    return FlashKdaRunner(package_tensor_runner(module, recipe, spec=spec))
