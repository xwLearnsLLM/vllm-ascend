"""Build the CSA task table and launch the attention kernel."""

from flashinfer import config
from flashinfer.operators.models.glm_v5.sparse_flash_mla_csa.operator import SEQ_LEN


def run(
    q,
    ori_kv,
    cmp_kv,
    cmp_sparse_indices,
    cmp_topk_length,
    q_rope,
    ori_kv_rope,
    cmp_kv_rope,
    sinks,
    *tail,
    softmax_scale,
    return_softmax_lse,
):
    import torch

    *boundaries, out, lse = tail
    if config.jit_disabled():
        raise RuntimeError("CATLASS DSL requires JIT (FLASHINFER_NPU_JIT_DISABLE=1)")
    try:
        from ._csa import run_rope_csa
    except ModuleNotFoundError as error:
        if error.name != "catlass":
            raise
        raise RuntimeError("Sparse Flash MLA CSA requires the ascend-catlass-dsl runtime") from error

    with torch.npu.device(q.device):
        ropes = (q_rope, ori_kv_rope, cmp_kv_rope)
        if q.ndim == 4:
            q, ori_kv, cmp_kv, cmp_sparse_indices, out = (
                t.flatten(0, 1) for t in (q, ori_kv, cmp_kv, cmp_sparse_indices, out)
            )
            ropes = tuple(t.flatten(0, 1) for t in ropes)
        if not boundaries:
            offsets = torch.arange(0, q.shape[0] + SEQ_LEN, SEQ_LEN, dtype=torch.int32, device=q.device)
            boundaries = (offsets,) * 3
        run_rope_csa(
            q,
            ori_kv,
            cmp_kv,
            ropes,
            cmp_sparse_indices,
            boundaries,
            cmp_topk_length,
            sinks,
            softmax_scale,
            out,
            lse if return_softmax_lse else None,
        )
