"""Arch22 Ascend C admission and ACLNN runner for GLM V5 signed INT8 QSMLA."""

from dataclasses import replace

from flashinfer.ascendc._runtime import native_admission
from flashinfer.jit.tensor_adapter import package_tensor_runner
from flashinfer.operators.models.glm_v5.mixed_quant_sparse_flash_mla.operator import INT8_HEAD_COUNTS


def admission(recipe, signature):
    if len(signature.shapes) != 11 or len(signature.dtypes) != 11:
        return ("arch22 QSMLA requires its complete 11-tensor public signature",)
    if signature.dtypes[1] != "int8" or signature.dtypes[2] != "int8":
        return ("arch22 QSMLA supports signed int8 ori_kv and cmp_kv only",)
    q_shape = signature.shapes[0]
    if len(q_shape) != 3 or q_shape[1] not in INT8_HEAD_COUNTS or q_shape[2] != 576:
        return ("arch22 QSMLA requires query [T, N1, 576] with N1 in {4, 8, 16, 64}",)

    shapes = list(signature.shapes)
    dtypes = list(signature.dtypes)
    layouts = list(signature.physical_layouts)
    contiguity = dict(signature.specializations).get("tensor_contiguity", "")
    # Reject any non-contiguous present tensor (42eb0f387 requires contiguous pages).
    for idx, flag in enumerate(contiguity):
        if flag == "0" and idx < len(dtypes) and dtypes[idx] != "none":
            return ("arch22 QSMLA requires contiguous tensors",)

    # Omitted cu_seqlens_q is materialized in runner.py as contiguous int32 [B+1].
    if dtypes[8] == "none":
        batch = shapes[3][0]
        shapes[8] = (batch + 1,)
        dtypes[8] = "int32"
        if len(layouts) > 8:
            layouts[8] = "ND"

    # Disabled softmax_lse has logical shape (0,); ACLNN expects a [1] placeholder.
    want_lse = dict(signature.specializations).get("attribute.return_softmax_lse") == "True"
    if not want_lse:
        if shapes[10] != (0,):
            return ("disabled softmax_lse must have shape (0,)",)
        shapes[10] = (1,)

    adapted = replace(
        signature,
        shapes=tuple(shapes),
        dtypes=tuple(dtypes),
        physical_layouts=tuple(layouts),
        specializations=tuple((k, v) for k, v in signature.specializations if k != "tensor_contiguity"),
    )
    return native_admission(recipe, adapted)


def make_runner(module, spec, recipe):
    native = package_tensor_runner(module, recipe, spec=spec)

    def run(
        query,
        ori_kv,
        cmp_kv,
        ori_block_table,
        cmp_block_table,
        cmp_sparse_indices,
        ori_lengths,
        cmp_lengths,
        cu_seqlens_q,
        attention_out,
        softmax_lse,
        *,
        return_softmax_lse,
        softmax_scale,
    ):
        import torch

        if cu_seqlens_q is None:
            batch = ori_block_table.shape[0]
            span = query.shape[0] // batch
            cu_seqlens_q = torch.arange(
                0,
                (batch + 1) * span,
                span,
                dtype=torch.int32,
                device=query.device,
            )
        lse_buf = softmax_lse if return_softmax_lse else softmax_lse.new_empty((1,))
        native(
            query,
            ori_kv,
            cmp_kv,
            ori_block_table,
            cmp_block_table,
            cmp_sparse_indices,
            ori_lengths,
            cmp_lengths,
            cu_seqlens_q,
            attention_out,
            lse_buf,
            return_softmax_lse=return_softmax_lse,
            softmax_scale=softmax_scale,
        )
        return attention_out, softmax_lse

    return run
