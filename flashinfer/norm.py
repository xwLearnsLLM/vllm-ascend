# Copyright (c) 2024 by FlashInfer team.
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
# Source: flashinfer/norm/__init__.py
# Adapted for the Ascend backend; see THIRD_PARTY_NOTICES.md.

"""norm 对外 API 门面（对标 flashinfer.norm，§2.3、§3.1）。

函数名、参数名、默认值与语义对齐上游（flashinfer-ai/flashinfer
flashinfer/norm.py）。门面只做三件事：构建输入签名 → 委托 dispatcher
选择 kernel → 拉起执行。一行 kernel 代码都没有（§2.3）。

与上游的显式差异（§3.1 规则 2，parity 清单标记 compatible）：
``enable_pdl`` 是 NVIDIA Programmatic Dependent Launch 专属参数，
NPU 无对应机制——为保持 drop-in 签名兼容予以接受并忽略，不影响语义。
"""

from __future__ import annotations

from typing import Optional, Union

from .runtime import Backend, current_hardware
from .runtime.runner import run_operator
from .runtime.registry import get_global_registry as get_global_registry

from flashinfer.operators.catalog import install_exports as _install_operator_exports

_OP_RMSNORM = "norm.rmsnorm"
_OP_FUSED_ADD_RMSNORM = "norm.fused_add_rmsnorm"
_OP_GEMMA_RMSNORM = "norm.gemma_rmsnorm"
_OP_GEMMA_FUSED_ADD_RMSNORM = "norm.gemma_fused_add_rmsnorm"
_OP_LAYERNORM = "norm.layernorm"

# Set only by utils.enable_torch_library(), before tracing/capture.
_torch_library_ops = None


def rmsnorm(
    input,
    weight,
    eps: float = 1e-6,
    out=None,
    enable_pdl: Optional[bool] = None,
    *,
    backend: Union[str, Backend, None] = None,
    kernel_id: Optional[str] = None,
):
    """按最后一维计算 RMS 归一化，再乘以 weight。

    input 的最后一维长度须与一维 weight 一致；eps 加入均方值后再开方。
    省略 out 时创建输出；提供 out 时写入该张量，并返回同一个输出对象。
    实际支持的维度、dtype 和设备范围由所选 kernel 的准入规则决定。

    enable_pdl 保留为上游兼容参数，在 Ascend 路径忽略。
    backend 和 kernel_id 可覆盖默认实现选择；未指定时使用当前硬件调度。
    """
    del enable_pdl  # 上游在非 CUDA 设备上同样关闭 PDL，语义兼容
    import torch  # 延迟导入：模块本身不依赖 torch（§14.1 host 单测）

    if out is None:
        out = torch.empty_like(input)
    if _torch_library_ops is not None:
        _torch_library_ops.rmsnorm(
            out,
            input,
            weight,
            float(eps),
            backend.value if isinstance(backend, Backend) else backend,
            kernel_id,
        )
    else:
        _rmsnorm_impl(out, input, weight, float(eps), backend, kernel_id)
    return out


def _rmsnorm_impl(out, input, weight, eps, backend, kernel_id):
    """Original eager dispatch, also used inside the opaque registered op."""
    run_operator(
        _OP_RMSNORM,
        (input, weight),
        (out, input, weight, float(eps)),
        specializations={"eps": float(eps)},
        backend=backend,
        kernel_id=kernel_id,
        hardware=current_hardware(),
    )


def fused_add_rmsnorm(
    input,
    residual,
    weight,
    eps: float = 1e-6,
    enable_pdl: Optional[bool] = None,
    *,
    backend: Union[str, Backend, None] = None,
    kernel_id: Optional[str] = None,
) -> None:
    """先累加残差，再将归一化结果写回 input。

    residual 原地更新为原 input 与原 residual 的和；input 原地更新为
    该和沿最后一维的 RMS 归一化值乘以 weight。eps 位于均方值的开方内部。
    两个输入均会被修改，本函数返回 None；weight 是最后一维对应的一维权重。
    具体维度、dtype 和设备限制由所选 kernel 校验。

    enable_pdl 在 Ascend 路径忽略，仅用于兼容上游调用。
    backend 和 kernel_id 用于显式选择执行实现。
    """
    del enable_pdl  # 上游在非 CUDA 设备上同样关闭 PDL，语义兼容
    if _torch_library_ops is not None:
        _torch_library_ops.fused_add_rmsnorm(
            input,
            residual,
            weight,
            float(eps),
            backend.value if isinstance(backend, Backend) else backend,
            kernel_id,
        )
    else:
        _fused_add_rmsnorm_impl(input, residual, weight, eps, backend, kernel_id)


def _fused_add_rmsnorm_impl(input, residual, weight, eps, backend, kernel_id):
    """Original eager dispatch; input and residual are both mutated by the runner."""
    run_operator(
        _OP_FUSED_ADD_RMSNORM,
        (input, residual, weight),
        (input, residual, weight, float(eps)),
        specializations={"eps": float(eps)},
        backend=backend,
        kernel_id=kernel_id,
        hardware=current_hardware(),
    )


def gemma_rmsnorm(
    input,
    weight,
    eps: float = 1e-6,
    out=None,
    enable_pdl: Optional[bool] = None,
    *,
    backend: Union[str, Backend, None] = None,
    kernel_id: Optional[str] = None,
):
    """Gemma RMSNorm：``out = (input / RMS(input)) * (weight + 1)``。

    对标上游 ``flashinfer.norm.gemma_rmsnorm``——与 ``rmsnorm`` 的唯一
    差异是缩放因子为 ``weight + 1``（Gemma 约定）。``enable_pdl`` 为
    NVIDIA PDL 专属参数，NPU 无对应机制，接受并忽略。
    """
    del enable_pdl  # 上游在非 CUDA 设备上同样关闭 PDL，语义兼容
    import torch

    if out is None:
        out = torch.empty_like(input)
    run_operator(
        _OP_GEMMA_RMSNORM,
        (input, weight),
        (out, input, weight, float(eps)),
        specializations={"eps": float(eps)},
        backend=backend,
        kernel_id=kernel_id,
        hardware=current_hardware(),
    )
    return out


def gemma_fused_add_rmsnorm(
    input,
    residual,
    weight,
    eps: float = 1e-6,
    enable_pdl: Optional[bool] = None,
    *,
    backend: Union[str, Backend, None] = None,
    kernel_id: Optional[str] = None,
) -> None:
    """Gemma 融合加残差 RMSNorm（原地语义，无返回值），对标上游同名接口。

    Step 1: ``residual[i] += input[i]``（写回 ``residual``）
    Step 2: ``input[i] = (residual[i] / RMS(residual)) * (weight + 1)``
    （写回 ``input``）

    CANN 无该算子（``npu_add_rms_norm`` 缩放因子为 ``gamma`` 而非
    ``gamma + 1``），默认走 Triton 自定义 kernel。
    """
    del enable_pdl  # 上游在非 CUDA 设备上同样关闭 PDL，语义兼容
    run_operator(
        _OP_GEMMA_FUSED_ADD_RMSNORM,
        (input, residual, weight),
        (input, residual, weight, float(eps)),
        specializations={"eps": float(eps)},
        backend=backend,
        kernel_id=kernel_id,
        hardware=current_hardware(),
    )


def layernorm(
    input,
    gemma,
    beta,
    eps: float = 1e-6,
    *,
    backend: Union[str, Backend, None] = None,
    kernel_id: Optional[str] = None,
):
    """LayerNorm：``out = (input - E[input]) / sqrt(Var[input] + eps) * gemma + beta``。

    对标上游 ``flashinfer.norm.layernorm``（v0.6.0 起；参数名 gemma/beta
    与上游保持一致，即通常的 gamma/beta）。返回形状与 ``input`` 相同、
    dtype 与 ``input`` 相同的新张量。
    """
    import torch

    out = torch.empty_like(input)
    run_operator(
        _OP_LAYERNORM,
        (input, gemma, beta),
        (out, input, gemma, beta, float(eps)),
        specializations={"eps": float(eps)},
        backend=backend,
        kernel_id=kernel_id,
        hardware=current_hardware(),
    )
    return out


# Definitions and implementation choices are collected by the framework.
_install_operator_exports(globals(), domain='norm')
