"""Packed Kimi MLA with TND query ends and padded sparse indices."""

import math

from flashinfer.operators.definition import OperatorDefinition

OP = "kimi_v3_1.kv_quant_sparse_flash_attention"
OPERATOR = OperatorDefinition(
    name="kv_quant_sparse_flash_attention",
    domain="kimi_v3_1",
    model="kimi_v3_1",
    op=OP,
    public_entry="flashinfer.operators.models.kimi_v3_1.kv_quant_sparse_flash_attention.operator:kv_quant_sparse_flash_attention",
    tensor_shapes=(("T", "H", "Q"), ("P", "S", "N", "D"), ("T", "N", "K"), ("B", "W"), ("B",), ("B",)),
    description="BF16/FP16 TND queries and packed FP8 KV; attention and FP32 LSE. Eager only.",
)


def _validate(q, kv, indices, table, lengths, query_ends, scale, sparse_mode):
    import torch

    if q.ndim != 3 or q.shape[0] < 1 or q.shape[1] not in (6, 12, 96) or q.shape[2] != 576:
        raise ValueError("expected q[T,6|12|96,576], T must be positive")
    t = q.shape[0]
    if (
        q.dtype not in (torch.bfloat16, torch.float16)
        or kv.dtype != torch.float8_e4m3fn
        or kv.ndim != 4
        or tuple(kv.shape[1:]) != (128, 1, 656)
    ):
        raise ValueError("expected BF16/FP16 Q and float8_e4m3fn KV[P,128,1,656]")
    if (
        not 1 <= kv.shape[0] <= 524288
        or table.ndim != 2
        or not 1 <= table.shape[0] <= 64
        or not 8 <= table.shape[1] <= 8192
    ):
        raise ValueError("invalid physical pool or page table")
    b = table.shape[0]
    if tuple(indices.shape) != (t, 1, 2048) or tuple(lengths.shape) != (b,) or tuple(query_ends.shape) != (b,):
        raise ValueError("expected sparse_indices[T,1,2048], actual_seq_lengths_kv[B], actual_seq_lengths_query[B]")
    metadata = indices, table, lengths, query_ends
    if any(x.dtype != torch.int32 for x in metadata):
        raise ValueError("sparse metadata must be int32")
    if any(x.device != q.device or not x.is_contiguous() for x in (q, kv, *metadata)):
        raise ValueError("all tensors must be contiguous and on the same device")
    if q.device.type in ("npu", "privateuseone"):
        import torch_npu

        if any(int(torch_npu.get_npu_format(x)) not in (0, 2) for x in (q, kv, *metadata)):
            raise ValueError("all NPU tensors must use flat ND/NCHW storage format")
    if (
        type(sparse_mode) is not int
        or sparse_mode not in (0, 3)
        or type(scale) not in (float, int)
        or not math.isfinite(scale)
        or abs(scale) > 3.4028234663852886e38
    ):
        raise ValueError("expected sparse_mode 0 or 3 and finite FP32 scale_value")


def _validate_out(out, inputs):
    import torch

    if not isinstance(out, tuple) or len(out) != 2:
        raise ValueError("out must be a tuple of two tensors")
    q = inputs[0]
    t, h, _ = q.shape
    storage = {x.untyped_storage().data_ptr() for x in inputs}
    for dst, shape, dtype in zip(out, ((t, h, 512), (1, t, h)), (q.dtype, torch.float32), strict=True):
        if (
            not isinstance(dst, torch.Tensor)
            or dst.shape != shape
            or dst.dtype != dtype
            or dst.device != q.device
            or not dst.is_contiguous()
            or dst.requires_grad
        ):
            raise ValueError("out requires contiguous, non-grad tensors matching output shapes, dtypes and device")
        ptr = dst.untyped_storage().data_ptr()
        if ptr in storage:
            raise ValueError("out tensors must use separate storage from each other and the inputs")
        storage.add(ptr)


def kv_quant_sparse_flash_attention(
    query,
    key,
    value,
    sparse_indices,
    scale_value,
    *,
    block_table,
    actual_seq_lengths_query,
    actual_seq_lengths_kv,
    layout_query="TND",
    layout_kv="PA_BSND",
    sparse_mode=3,
    out=None,
    backend=None,
    kernel_id=None,
):
    """Compute paged MLA attention and return attention_out and FP32 softmax_lse.

    LSE uses natural logarithms and has shape (1, T, H). Empty rows return
    zero attention and positive infinity for LSE, matching FlashMLA decode.

    Pass the same packed tensor for key and value. Query lengths are cumulative
    ends without a leading zero. KV lengths are per sequence. Each index row
    contains unique visible positions followed by -1 padding. The caller owns
    these value constraints. Mode 3 applies right-aligned causal masking.
    """
    from flashinfer.runtime.runner import run_operator

    if key is not value:
        raise ValueError("key and value must be the same tensor")
    if layout_query != "TND" or layout_kv != "PA_BSND":
        raise ValueError("expected layout_query=TND and layout_kv=PA_BSND")
    tensors = query, key, sparse_indices, block_table, actual_seq_lengths_kv, actual_seq_lengths_query
    _validate(*tensors, scale_value, sparse_mode)
    if backend not in (None, "catlass_dsl"):
        raise ValueError("backend must be None or catlass_dsl")
    if out is not None:
        _validate_out(out, tensors)
    result = run_operator(
        OP,
        tensors,
        (*tensors, float(scale_value), sparse_mode == 3),
        backend=backend,
        kernel_id=kernel_id,
        specializations={"tensor_contract": "supported"},
    )
    if out is not None:
        for dst, src in zip(out, result, strict=True):
            dst.copy_(src)
        result = out
    return result
