# Copyright (c) 2023-2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Upstream reference: flashinfer-ai/flashinfer at 2895577720741ddfedff118202c89584996b8875
# Source: flashinfer/decode.py
# Adapted for the Ascend backend; see THIRD_PARTY_NOTICES.md.

"""decode 对外 API 门面（对标 flashinfer 顶层模块，§2.3、§3.1）。

一次性接口（``single_decode_with_kv_cache``）与 plan/run 两段式 wrapper
（``BatchDecodeWithPagedKVCacheWrapper``）共用同一条
"构建签名 → dispatch → 拉起"主链路。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Optional, Tuple, Union

from .runtime import (
    Backend,
    current_hardware,
)
from .runtime.runner import run_operator
from .attention.single_decode_graph import SingleDecodeWithKVCacheWrapper  # noqa: F401  # Compatibility re-exports.

from .attention.public_batch import PublicBatchWrapper
from .attention.schema import AttentionMode
from functools import partialmethod
from flashinfer.operators.catalog import install_exports as _install_operator_exports

if TYPE_CHECKING:
    import torch

_OP_DECODE = "attention.decode"


def single_decode_with_kv_cache_with_jit_module(
    jit_module,
    q,
    k,
    v,
    *args,
    kv_layout="NHD",
    window_left=-1,
    return_lse=False,
):
    from ._single_attention import run_single_jit
    from .attention.schema import AttentionMode

    return run_single_jit(
        AttentionMode.SINGLE_DECODE,
        jit_module,
        q,
        k,
        v,
        args,
        kv_layout=kv_layout,
        window_left=window_left,
        return_lse=return_lse,
    )


def single_decode_with_kv_cache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_layout: str = "NHD",
    pos_encoding_mode: str = "NONE",
    use_tensor_cores: bool = False,
    q_scale: Optional[float] = None,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    window_left: int = -1,
    logits_soft_cap: Optional[float] = None,
    sm_scale: Optional[float] = None,
    rope_scale: Optional[float] = None,
    rope_theta: Optional[float] = None,
    return_lse: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Decode one request: q [heads, dim], K/V [tokens, kv_heads, dim]."""
    from ._single_attention import single_attention
    from .attention.schema import AttentionMode

    return single_attention(
        AttentionMode.SINGLE_DECODE,
        q,
        k,
        v,
        kv_layout=kv_layout,
        pos_encoding_mode=pos_encoding_mode,
        use_tensor_cores=use_tensor_cores,
        scale_q=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        window_left=window_left,
        logits_soft_cap=logits_soft_cap,
        sm_scale=sm_scale,
        rope_scale=rope_scale,
        rope_theta=rope_theta,
        return_lse=return_lse,
    )


class BatchDecodeWithPagedKVCacheWrapper(PublicBatchWrapper):
    """Paged decode with caller-owned graph metadata when use_cuda_graph=True.

    plan() runs outside capture and copies into the fixed buffers. Its first
    successful graph plan freezes the execution choices; the caller owns
    aclgraph capture/replay. Set use_max_workspace=True to query FIA's maximum
    in plan() and use the caller's fixed byte workspace in run(). It defaults
    to False to preserve existing memory use; tiling updates remain separate.
    """

    def __init__(
        self,
        float_workspace_buffer: torch.Tensor,
        kv_layout: str = "NHD",
        use_cuda_graph: bool = False,
        use_tensor_cores: bool = False,
        paged_kv_indptr_buffer: Optional[torch.Tensor] = None,
        paged_kv_indices_buffer: Optional[torch.Tensor] = None,
        paged_kv_last_page_len_buffer: Optional[torch.Tensor] = None,
        backend: str = "auto",
        jit_args: Optional[List[Any]] = None,
        *,
        use_max_workspace: bool = False,
    ) -> None:
        self._init_facade(AttentionMode.BATCH_DECODE_PAGED, locals())

    def plan(
        self,
        indptr: torch.Tensor,
        indices: torch.Tensor,
        last_page_len: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        *deprecated_positional_args: Any,
        **kwargs: Any,
    ) -> None:
        self._plan_decode(locals())

    def run(
        self,
        q: torch.Tensor,
        paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        *args,
        q_scale: Optional[float] = None,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: bool = False,
        enable_pdl: Optional[bool] = None,
        window_left: Optional[int] = None,
        sinks: Optional[torch.Tensor] = None,
        q_len_per_req: Optional[int] = None,
        skip_softmax_threshold_scale_factor: Optional[float] = None,
        kv_cache_sf: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        return self._run_facade(q, paged_kv_cache, locals())

    def forward(
        self,
        q: torch.Tensor,
        paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        pos_encoding_mode: str = "NONE",
        q_scale: Optional[float] = None,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        window_left: int = -1,
        logits_soft_cap: Optional[float] = None,
        sm_scale: Optional[float] = None,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
    ) -> torch.Tensor:
        return self._deprecated_forward(q, paged_kv_cache, locals())

    def workspace_size(
        self,
        indptr: torch.Tensor,
        indices: torch.Tensor,
        last_page_len: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        pos_encoding_mode: str = "NONE",
        window_left: int = -1,
        logits_soft_cap: Optional[float] = None,
        q_data_type: Optional[Union[str, torch.dtype]] = "float16",
        kv_data_type: Optional[Union[str, torch.dtype]] = None,
        o_data_type: Optional[Union[str, torch.dtype]] = None,
        data_type: Optional[Union[str, torch.dtype]] = None,
        sm_scale: Optional[float] = None,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
        block_tables: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
        fixed_split_size: Optional[int] = None,
        disable_split_kv: bool = False,
        q_len_per_req: int = 1,
    ) -> Tuple[int, int]:
        return self._workspace_query(locals())

    run_return_lse = partialmethod(run, return_lse=True)
    begin_forward = plan

    @property
    def use_tensor_cores(self):
        return self._use_tensor_cores

    @property
    def use_matrix_cores(self):
        return self._use_tensor_cores

    def end_forward(self):
        return None


class CUDAGraphBatchDecodeWithPagedKVCacheWrapper(BatchDecodeWithPagedKVCacheWrapper):
    """Paged decode with required caller-owned graph metadata buffers.

    plan() runs outside capture; the caller owns aclgraph capture/replay.
    Validation, frozen plan choices and execution are inherited unchanged.
    Upstream warns of lower CUDA efficiency from fixed kernel dispatch;
    this performance comparison has not been measured on NPU.
    use_max_workspace=False is the same keyword-only NPU extension as on
    BatchDecodeWithPagedKVCacheWrapper.
    """

    def __init__(
        self,
        workspace_buffer: torch.Tensor,
        indptr_buffer: torch.Tensor,
        indices_buffer: torch.Tensor,
        last_page_len_buffer: torch.Tensor,
        kv_layout: str = "NHD",
        use_tensor_cores: bool = False,
        *,
        use_max_workspace: bool = False,
    ) -> None:
        super().__init__(
            workspace_buffer,
            kv_layout,
            use_cuda_graph=True,
            use_tensor_cores=use_tensor_cores,
            paged_kv_indptr_buffer=indptr_buffer,
            paged_kv_indices_buffer=indices_buffer,
            paged_kv_last_page_len_buffer=last_page_len_buffer,
            use_max_workspace=use_max_workspace,
        )


_OP_CUDNN_DECODE = "decode.cudnn_batch_decode_with_kv_cache"


def cudnn_batch_decode_with_kv_cache(
    q,
    k_cache,
    v_cache,
    scale: float,
    workspace_buffer,
    *,
    max_sequence_kv: int,
    actual_seq_lens_kv=None,
    block_tables=None,
    is_cuda_graph_compatible: bool = False,
    batch_offsets_q=None,
    batch_offsets_o=None,
    batch_offsets_k=None,
    batch_offsets_v=None,
    out=None,
    backend: Union[str, Backend, None] = None,
    kernel_id: Optional[str] = None,
):
    """批量 paged KV decode attention（对标 flashinfer.decode 同名接口）。

    参数名、默认值与语义对齐上游；仅 causal；支持 GQA（H_qo 为 H_kv
    整数倍）。返回 (batch_size, num_heads_qo, head_dim)。

    与上游的显式差异（parity 清单标记 compatible）：
    - ``workspace_buffer`` 兼容保留，当前 CANN FIA 适配器自行管理 workspace；
    - ``is_cuda_graph_compatible`` 兼容保留；此无状态入口未绑定固定图资源，
      该标志不提供可捕获保证。NPU 的 aclgraph 捕获／重放由调用方管理，
      plan 期的固定 buffer 与冻结检查见批量 wrapper；
    - ``actual_seq_lens_kv`` / ``block_tables`` 上游默认 ``None`` 但 kernel
      实际必需，本地显式校验非空；
    - ``batch_offsets_*``（上游 CUDA Graph 变长批偏移）暂不支持，非空时
      显式报错而非静默忽略。
    """
    # 本入口未绑定 workspace／图资源；兼容参数不能作为 aclgraph 可捕获保证。
    del workspace_buffer, is_cuda_graph_compatible
    if any(x is not None for x in (batch_offsets_q, batch_offsets_o, batch_offsets_k, batch_offsets_v)):
        raise NotImplementedError("batch_offsets_* 暂不支持（上游 CUDA Graph 专属）")
    if actual_seq_lens_kv is None or block_tables is None:
        raise ValueError("actual_seq_lens_kv 与 block_tables 不能为空")

    import torch  # 延迟导入：模块本身不依赖 torch（§14.1 host 单测）

    if out is None:
        out = torch.empty(
            q.shape[0],
            q.shape[1],
            v_cache.shape[-1],
            device=q.device,
            dtype=q.dtype,
        )
    run_operator(
        _OP_CUDNN_DECODE,
        (q, k_cache, v_cache, actual_seq_lens_kv, block_tables),
        (
            q,
            k_cache,
            v_cache,
            float(scale),
            int(max_sequence_kv),
            actual_seq_lens_kv,
            block_tables,
            out,
        ),
        specializations={'scale': float(scale), 'max_sequence_kv': int(max_sequence_kv)},
        backend=backend,
        kernel_id=kernel_id,
        hardware=current_hardware(),
    )
    return out


# Definitions and implementation choices are collected by the framework.
_install_operator_exports(globals(), domain='decode')
