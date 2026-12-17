"""FlashInfer-style inference primitives for Ascend NPU.

对外 API 门面、输入/硬件签名、registry、dispatcher 与 JIT cache key 构成框架
骨架；kernel 产物由 CANN 适配和 Ascend C / Triton / CATLASS DSL 后端提供。
文档导航见 docs/README.md。
"""

from .version import __version__
from .activation import silu_and_mul, gelu_and_mul, gelu_tanh_and_mul
from .attention import BatchAttention
from .attention.catlass_prefill import single_prefill_with_kv_cache_catlass
from .decode import (
    BatchDecodeWithPagedKVCacheWrapper,
    CUDAGraphBatchDecodeWithPagedKVCacheWrapper,
    cudnn_batch_decode_with_kv_cache,
    single_decode_with_kv_cache,
    single_decode_with_kv_cache_with_jit_module,
)
from .cascade import merge_state, merge_states
from .page import append_paged_kv_cache
from .gemm import SegmentGEMMWrapper, bmm_bf16, bmm_fp8, mm_bf16, gemm_fp8_nt_groupwise, matmul, matmul_bias_silu
from .fused_moe import (
    RoutingMethodType,
    fp8_block_scale_moe,
    fp8_per_tensor_scale_moe,
    fused_moe,
    reorder_rows_for_gated_act_gemm,
)
from .jit import build_cache_key, toolchain_fingerprint
from .norm import (
    fused_add_rmsnorm,
    gemma_fused_add_rmsnorm,
    gemma_rmsnorm,
    layernorm,
    rmsnorm,
)
from .rope import (
    apply_rope,
    apply_rope_inplace,
    apply_rope_pos_ids,
    apply_rope_pos_ids_inplace,
    apply_rope_with_cos_sin_cache,
    apply_rope_with_cos_sin_cache_inplace,
)
from .prefill import (
    single_prefill_with_kv_cache,
    single_prefill_with_kv_cache_with_jit_module,
    BatchPrefillWithPagedKVCacheWrapper,
    BatchPrefillWithRaggedKVCacheWrapper,
)
from .sampling import (
    sampling_from_probs,
    sampling_from_logits,
    top_p_sampling_from_probs,
    top_k_sampling_from_probs,
    top_k_top_p_sampling_from_probs,
    min_p_sampling_from_probs,
    top_p_renorm_probs,
    top_k_renorm_probs,
    top_k_mask_logits,
    chain_speculative_sampling,
)
from .runtime import (
    Backend,
    CapabilitySpec,
    CompileMode,
    DispatchDecision,
    DispatchError,
    HardwareSignature,
    InputSignature,
    KernelDescriptor,
    KernelRegistry,
    Plan,
    build_signature,
    clear_dispatch_cache,
    current_hardware,
    dispatch,
    explain_dispatch,
    get_global_registry,
    register_custom_kernel,
    register_external_kernel,
)

__all__ = [
    "__version__",
    "BatchAttention",
    "silu_and_mul",
    "gelu_and_mul",
    "gelu_tanh_and_mul",
    # 对外 API（对标 flashinfer）
    "single_prefill_with_kv_cache",
    "single_prefill_with_kv_cache_catlass",
    "single_prefill_with_kv_cache_with_jit_module",
    "single_decode_with_kv_cache_with_jit_module",
    "sampling_from_probs",
    "sampling_from_logits",
    "top_p_sampling_from_probs",
    "top_k_sampling_from_probs",
    "top_k_top_p_sampling_from_probs",
    "min_p_sampling_from_probs",
    "top_p_renorm_probs",
    "top_k_renorm_probs",
    "top_k_mask_logits",
    "chain_speculative_sampling",
    "single_decode_with_kv_cache",
    "cudnn_batch_decode_with_kv_cache",
    "SegmentGEMMWrapper",
    "bmm_bf16",
    "matmul_bias_silu",
    "matmul",
    "bmm_fp8",
    "mm_bf16",
    "gemm_fp8_nt_groupwise",
    "RoutingMethodType",
    "reorder_rows_for_gated_act_gemm",
    "fused_moe",
    "fp8_per_tensor_scale_moe",
    "fp8_block_scale_moe",
    "merge_state",
    "merge_states",
    "append_paged_kv_cache",
    "BatchDecodeWithPagedKVCacheWrapper",
    "CUDAGraphBatchDecodeWithPagedKVCacheWrapper",
    "BatchPrefillWithPagedKVCacheWrapper",
    "BatchPrefillWithRaggedKVCacheWrapper",
    "rmsnorm",
    "fused_add_rmsnorm",
    "gemma_rmsnorm",
    "gemma_fused_add_rmsnorm",
    "layernorm",
    "apply_rope",
    "apply_rope_inplace",
    "apply_rope_pos_ids",
    "apply_rope_pos_ids_inplace",
    "apply_rope_with_cos_sin_cache",
    "apply_rope_with_cos_sin_cache_inplace",
    # runtime 契约
    "Backend",
    "CapabilitySpec",
    "CompileMode",
    "DispatchDecision",
    "DispatchError",
    "HardwareSignature",
    "InputSignature",
    "KernelDescriptor",
    "KernelRegistry",
    "Plan",
    # 调度与注册
    "build_signature",
    "clear_dispatch_cache",
    "current_hardware",
    "dispatch",
    "explain_dispatch",
    "get_global_registry",
    "register_custom_kernel",
    "register_external_kernel",
    # JIT
    "build_cache_key",
    "toolchain_fingerprint",
]


from .operators.catalog import install_exports as _install_operator_exports
from .models import install as _install_model_namespaces
from .jit.vendors import publish_bundled_vendors as _publish_bundled_vendors

_install_operator_exports(globals())
# Model-owned operators land in flashinfer.<model>, not in the flat namespace.
__all__ += list(_install_model_namespaces(globals()))

# Importing this package does not initialise the NPU device, so the bundled
# vendors are still in place when ASCEND_CUSTOM_OPP_PATH is read.
_publish_bundled_vendors()
