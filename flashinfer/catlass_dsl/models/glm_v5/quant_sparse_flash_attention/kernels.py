"""QSFA: logical sparse indices to attention outputs in one mixed launch."""

import torch
from catlass import tla

from flashinfer.catlass_dsl.models.glm_v5._paged_kv import with_page_stride

from . import qsfa_phys64 as base
from .qsfa_launch import launch_args
from .qsfa_online_pipeline import online_attention
from .qsfa_page_translation import CONTROL_WORDS, TOPK, PagedRows

_cache = {}
_SCALARS = (tla.Float32,) + (tla.Int32,) * 5 + (tla.Int64,)


@tla.kernel
def online_attention_kernel(
    q: tla.Tensor,
    kv: tla.Tensor,
    indices: tla.Tensor,
    table: tla.Tensor,
    lengths: tla.Tensor,
    cu: tla.Tensor,
    topk: tla.Tensor,
    sinks: tla.Tensor,
    out: tla.Tensor,
    lse: tla.Tensor,
    control: tla.Tensor,
    scale: tla.Float32,
    rows: tla.Int32,
    batch: tla.Int32,
    span: tla.Int32,
    width: tla.Int32,
    num_pages: tla.Int32,
    pitch: tla.Int64,
    causal: tla.Constexpr[bool],
    has_topk: tla.Constexpr[bool],
    has_sinks: tla.Constexpr[bool],
    want_lse: tla.Constexpr[bool],
):
    kv = with_page_stride(kv, pitch)
    pages = PagedRows(indices, table, lengths, cu, batch, span, width, num_pages, TOPK, topk=topk)
    online_attention(
        q, kv, kv, pages, control, sinks, out, lse, scale, rows, False, causal, has_topk, has_sinks, want_lse
    )


def attend(q, kv, indices, table, lengths, cu, span, topk, sinks, out, stats, scale, *, causal, cube_cores):
    if len(q) == 0:
        return
    sink = sinks if sinks is not None else base._dummy(q.device, torch.float32)
    lse = stats if stats is not None else sink
    control = indices.new_empty((len(q), CONTROL_WORDS))
    tensors = (q, kv, indices, table, lengths, cu, topk if topk is not None else lengths, sink, out, lse, control)
    scalars = (scale, len(q), len(table), span, table.shape[1], len(kv), kv.stride(0))
    options = (causal, topk is not None, sinks is not None, stats is not None)
    launch, args = launch_args(
        _cache,
        online_attention_kernel,
        tensors,
        scalars,
        options,
        base.NPU_ARCH,
        scalar_types=_SCALARS,
    )
    launch(*args, block_num=min(len(q), cube_cores))
