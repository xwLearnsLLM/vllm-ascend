"""Preserve the FLA public views and real cache descriptors for the native ABI."""

from dataclasses import dataclass

from flashinfer.jit.tensor_adapter import package_tensor_runner


@dataclass(frozen=True)
class GlmKdaPdVerifyRunner:
    native: object

    def __call__(self, *tensors, lower_bound=-5.0, norm_eps=1e-6):
        (
            qkv,
            g1,
            beta,
            g2,
            conv_weights,
            history,
            a_log,
            bias,
            gamma,
            checkpoint,
            starts,
            pages,
            accepted,
            correction,
            key_gate,
            decay,
            normalized_key,
            output,
        ) = tensors
        # Pass all six caches directly without contiguous() or 1D flattening so
        # real shapes, strides, storage_offset, and in-place aliases are preserved.
        return self.native(
            qkv,
            g1.squeeze(0),
            beta.squeeze(0),
            g2,
            conv_weights,
            history,
            a_log,
            bias,
            gamma.float(),
            checkpoint,
            starts,
            pages.contiguous(),
            accepted,
            correction,
            key_gate,
            decay,
            normalized_key,
            output,
            lower_bound=lower_bound,
            norm_eps=norm_eps,
        )


def make_runner(module, spec, recipe):
    return GlmKdaPdVerifyRunner(package_tensor_runner(module, recipe, spec=spec))
