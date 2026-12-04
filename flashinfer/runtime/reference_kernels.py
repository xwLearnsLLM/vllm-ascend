"""Compatibility exports; definitions and runners live in per-operator packages."""

from flashinfer.reference._shared import (  # noqa: F401  # Compatibility re-exports.
    Any,
    Backend,
    CapabilitySpec,
    CompileMode,
    KernelDescriptor,
    Tuple,
    _moe_expert_compute,
    _reference_rope_core,
    _repeat_kv,
    _require_torch,
    _route_topk,
)
from flashinfer.reference.attention.decode.runner import _decode_ref  # noqa: F401  # Compatibility re-exports.
from flashinfer.reference.attention.prefill.runner import _prefill_ragged_ref  # noqa: F401  # Compatibility re-exports.
from flashinfer.reference.cascade.merge_state.runner import reference_merge_state  # noqa: F401  # Compatibility re-exports.
from flashinfer.reference.decode.cudnn_batch_decode_with_kv_cache.runner import (  # noqa: F401  # Compatibility re-exports.
    reference_cudnn_batch_decode,
)
from flashinfer.reference.fused_moe.cutlass_fused_moe.runner import (  # noqa: F401  # Compatibility re-exports.
    reference_cutlass_fused_moe,
)
from flashinfer.reference.fused_moe.trtllm_fp8_block_scale_moe.runner import (  # noqa: F401  # Compatibility re-exports.
    reference_trtllm_fp8_block_scale_moe,
)
from flashinfer.reference.fused_moe.trtllm_fp8_per_tensor_scale_moe.runner import (  # noqa: F401  # Compatibility re-exports.
    reference_trtllm_fp8_per_tensor_scale_moe,
)
from flashinfer.reference.gemm.bmm_bf16.runner import reference_bmm_bf16  # noqa: F401  # Compatibility re-exports.
from flashinfer.reference.gemm.bmm_fp8.runner import reference_bmm_fp8  # noqa: F401  # Compatibility re-exports.
from flashinfer.reference.gemm.gemm_fp8_nt_groupwise.runner import (  # noqa: F401  # Compatibility re-exports.
    reference_gemm_fp8_nt_groupwise,
)
from flashinfer.reference.gemm.mm_bf16.runner import reference_mm_bf16  # noqa: F401  # Compatibility re-exports.
from flashinfer.reference.gemm.segment_gemm.runner import reference_segment_gemm  # noqa: F401  # Compatibility re-exports.
from flashinfer.reference.norm.fused_add_rmsnorm.runner import (  # noqa: F401  # Compatibility re-exports.
    reference_fused_add_rmsnorm,
)
from flashinfer.reference.norm.gemma_fused_add_rmsnorm.runner import (  # noqa: F401  # Compatibility re-exports.
    reference_gemma_fused_add_rmsnorm,
)
from flashinfer.reference.norm.gemma_rmsnorm.runner import reference_gemma_rmsnorm  # noqa: F401  # Compatibility re-exports.
from flashinfer.reference.norm.layernorm.runner import reference_layernorm  # noqa: F401  # Compatibility re-exports.
from flashinfer.reference.norm.rmsnorm.runner import reference_rmsnorm  # noqa: F401  # Compatibility re-exports.
from flashinfer.reference.rope.apply_rope_inplace.runner import (  # noqa: F401  # Compatibility re-exports.
    reference_apply_rope_pos_ids_inplace,
)
from flashinfer.reference.rope.apply_rope_pos_ids.runner import (  # noqa: F401  # Compatibility re-exports.
    reference_apply_rope_pos_ids,
)
from flashinfer.reference.rope.apply_rope_with_cos_sin_cache.runner import (  # noqa: F401  # Compatibility re-exports.
    reference_apply_rope_with_cos_sin_cache,
)
from flashinfer.reference.rope.apply_rope_with_cos_sin_cache_inplace.runner import (  # noqa: F401  # Compatibility re-exports.
    reference_apply_rope_with_cos_sin_cache_inplace,
)


def builtin_descriptors():
    from flashinfer.operators.implementation import implementation_descriptors

    return implementation_descriptors(backend='reference', origin='flashinfer.runtime.reference_kernels')
