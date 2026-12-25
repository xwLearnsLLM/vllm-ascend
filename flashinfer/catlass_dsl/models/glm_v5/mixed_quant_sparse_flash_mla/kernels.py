"""QSMLA: resolve the ORI window and sparse CMP slots inside the mixed pipeline."""

import torch
from catlass import tla

from flashinfer.catlass_dsl.models.glm_v5._paged_kv import with_page_stride

from ..quant_sparse_flash_attention import qsfa_phys64 as base
from ..quant_sparse_flash_attention.qsfa_launch import launch_args
from ..quant_sparse_flash_attention.qsfa_online_pipeline import online_attention
from ..quant_sparse_flash_attention.qsfa_page_translation import CONTROL_WORDS, TOPK, PagedRows

_cache = {}
_SCALARS = (tla.Float32,) + (tla.Int32,) * 8 + (tla.Int64, tla.Int64)


@tla.kernel
def csa_attention_kernel(
    q: tla.Tensor,
    ori: tla.Tensor,
    cmp: tla.Tensor,
    ot: tla.Tensor,
    ct: tla.Tensor,
    idx: tla.Tensor,
    ol: tla.Tensor,
    cl: tla.Tensor,
    cu: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    control: tla.Tensor,
    scale: tla.Float32,
    rows: tla.Int32,
    batch: tla.Int32,
    span: tla.Int32,
    ow: tla.Int32,
    cw: tla.Int32,
    opages: tla.Int32,
    cpages: tla.Int32,
    slots: tla.Int32,
    ori_pitch: tla.Int64,
    cmp_pitch: tla.Int64,
    want_lse: tla.Constexpr[bool],
):
    ori = with_page_stride(ori, ori_pitch)
    cmp = with_page_stride(cmp, cmp_pitch)
    pages = PagedRows(idx, ct, cl, cu, batch, span, cw, cpages, slots, ot, ol, ow, opages)
    online_attention(q, ori, cmp, pages, control, None, out, lse, scale, rows, True, True, False, False, want_lse)


def attend(q, ori, cmp, ot, ct, idx, ol, cl, cu, span, out, stats, scale, *, cube_cores):
    slots = min(TOPK, ct.shape[1] * base.KV_BLOCK)
    control = idx.new_empty((len(q), CONTROL_WORDS))
    lse = stats if stats is not None else base._dummy(q.device, torch.float32)
    tensors = (q, ori, cmp, ot, ct, idx, ol, cl, cu, out, lse, control)
    scalars = (
        scale,
        len(q),
        len(ot),
        span,
        ot.shape[1],
        ct.shape[1],
        len(ori),
        len(cmp),
        slots,
        ori.stride(0),
        cmp.stride(0),
    )
    launch, args = launch_args(
        _cache,
        csa_attention_kernel,
        tensors,
        scalars,
        (stats is not None,),
        base.NPU_ARCH,
        scalar_types=_SCALARS,
    )
    launch(*args, block_num=min(len(q), cube_cores))
