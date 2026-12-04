"""attention single providers regression coverage."""

import inspect

from flashinfer.prefill import single_prefill_with_kv_cache
from flashinfer.runtime import SchemaError
from tests.support.attention_provider import ProviderRuntimeTestCase, package_attention

from flashinfer.decode import single_decode_with_kv_cache
from flashinfer.runtime import DispatchError


class FakeNpuTensor:
    def __init__(self, name, shape, *, dtype="bfloat16", device="npu:0"):
        self.name = name
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device

    def __str__(self):
        return self.name


def prefill_inputs():
    return (
        FakeNpuTensor("q", (2, 8, 128)),
        FakeNpuTensor("k", (3, 2, 128)),
        FakeNpuTensor("v", (3, 2, 128)),
    )


class PublicSinglePrefillProviderRuntimeTests(ProviderRuntimeTestCase):
    """The functional single-prefill API owns an ephemeral provider runtime."""

    def test_public_call_plans_selects_and_executes_without_provider_handles(self):
        q, k, v = prefill_inputs()

        output = single_prefill_with_kv_cache(q, k, v)
        output_with_lse = single_prefill_with_kv_cache(q, k, v, return_lse=True)

        self.assertEqual(output, "package-output:q")
        self.assertEqual(
            output_with_lse,
            ("package-output:q", "package-lse:0.25"),
        )
        self.assertFalse(package_attention.calls[0][5])
        self.assertTrue(package_attention.calls[1][5])
        self.assertEqual(self.components["loader"].resolve_calls, 2)
        self.assertEqual(self.components["authority"].calls, 2)

    def test_unbound_semantics_fail_before_package_resolution(self):
        q, k, v = prefill_inputs()

        with self.assertRaisesRegex(NotImplementedError, "per-head scale"):
            single_prefill_with_kv_cache(q, k, v, scale_q="scale")
        with self.assertRaisesRegex(NotImplementedError, "custom-mask"):
            single_prefill_with_kv_cache(q, k, v, custom_mask="mask")
        with self.assertRaisesRegex(NotImplementedError, "KV scale"):
            single_prefill_with_kv_cache(q, k, v, k_scale="scale")
        with self.assertRaisesRegex(NotImplementedError, "NVFP4"):
            single_prefill_with_kv_cache(q, k, v, kv_cache_sf="scale")
        self.assertEqual(self.components["loader"].resolve_calls, 0)
        self.assertEqual(package_attention.calls, [])

    def test_tensor_contract_fails_before_provider_resolution(self):
        q, k, _ = prefill_inputs()
        wrong_value = FakeNpuTensor("v", (4, 2, 128))

        with self.assertRaisesRegex(SchemaError, "sequence lengths"):
            single_prefill_with_kv_cache(q, k, wrong_value)
        self.assertEqual(self.components["loader"].resolve_calls, 0)

    def test_public_signature_exposes_no_runtime_or_plan_handle(self):
        parameters = inspect.signature(single_prefill_with_kv_cache).parameters
        self.assertNotIn("provider", parameters)
        self.assertNotIn("runtime", parameters)
        self.assertNotIn("plan_handle", parameters)


def decode_inputs():
    return (
        FakeNpuTensor("q", (8, 128)),
        FakeNpuTensor("k", (3, 2, 128)),
        FakeNpuTensor("v", (3, 2, 128)),
    )


class PublicSingleDecodeProviderRuntimeTests(ProviderRuntimeTestCase):
    """NPU tensors select an ephemeral single-decode provider runtime."""

    def test_public_call_plans_selects_and_executes_without_provider_handles(self):
        q, k, v = decode_inputs()

        output = single_decode_with_kv_cache(q, k, v)
        output_with_lse = single_decode_with_kv_cache(q, k, v, return_lse=True)

        self.assertEqual(output, "package-output:q")
        self.assertEqual(
            output_with_lse,
            ("package-output:q", "package-lse:0.25"),
        )
        self.assertFalse(package_attention.calls[0][5])
        self.assertTrue(package_attention.calls[1][5])
        self.assertEqual(self.components["loader"].resolve_calls, 2)
        self.assertEqual(self.components["authority"].calls, 2)

    def test_unbound_semantics_fail_before_package_resolution(self):
        q, k, v = decode_inputs()

        with self.assertRaisesRegex(NotImplementedError, "matrix-core"):
            single_decode_with_kv_cache(q, k, v, use_tensor_cores=True)
        with self.assertRaisesRegex(NotImplementedError, "Q/K/V scale"):
            single_decode_with_kv_cache(q, k, v, q_scale="scale")
        self.assertEqual(self.components["loader"].resolve_calls, 0)
        self.assertEqual(package_attention.calls, [])

    def test_tensor_contract_fails_before_provider_resolution(self):
        q, k, v = decode_inputs()
        wrong_q = FakeNpuTensor("q", (8, 64))
        cpu_inputs = (
            FakeNpuTensor("q", (8, 128), device="cpu"),
            FakeNpuTensor("k", (3, 2, 128), device="cpu"),
            FakeNpuTensor("v", (3, 2, 128), device="cpu"),
        )

        with self.assertRaisesRegex(SchemaError, "head dimensions"):
            single_decode_with_kv_cache(wrong_q, k, v)
        with self.assertRaisesRegex(DispatchError, "npu"):
            single_decode_with_kv_cache(*cpu_inputs)
        self.assertEqual(self.components["loader"].resolve_calls, 0)

    def test_public_signature_exposes_no_runtime_or_plan_handle(self):
        parameters = inspect.signature(single_decode_with_kv_cache).parameters
        self.assertNotIn("provider", parameters)
        self.assertNotIn("runtime", parameters)
        self.assertNotIn("plan_handle", parameters)
