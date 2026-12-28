"""Model-owned contract for deepseek_v4_1.mixed_quant_sparse_flash_mla.

The operator consumes paged quantized KV records. The original (windowed) branch
accepts the 528-byte FP8 group32 records of DeepSeek V4.1; the compressed
branch accepts 288-byte FP4 group16 records and may be omitted, which selects
SWA. With compressed KV, ``cmp_sparse_indices`` is required and selects CSA.
Both block tables address token pages of any size. Sinks are optional FP32 per
head. Queries are TND or BSND with 1..128 heads and an arbitrary token count,
which covers Prefill, Decode and Draft.
"""

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

OP = "deepseek_v4_1.mixed_quant_sparse_flash_mla"

TENSOR_SHAPES = (
    ("Tokens", "Heads", "D"),
    ("OriPages", "Page", "KvHeads", "OriRecordBytes"),
    ("CmpPages", "Page", "KvHeads", "CmpRecordBytes"),
)

MASK_MODES = (0, 3, 4, 5)
ORI_RECORD_BYTES = (528,)
CMP_RECORD_BYTES = (288,)
MAX_HEADS = 128

INPUT_NAMES = (
    "q",
    "ori_kv",
    "cmp_kv",
    "cmp_sparse_indices",
    "ori_block_table",
    "cmp_block_table",
    "cu_seqlens_q",
    "cu_seqlens_ori_kv",
    "cu_seqlens_cmp_kv",
    "seqused_q",
    "seqused_ori_kv",
    "seqused_cmp_kv",
    "cmp_topk_length",
    "sinks",
    "ori_topk_length",
)

ATTRIBUTE_NAMES = (
    "cmp_ratio",
    "ori_mask_mode",
    "cmp_mask_mode",
    "ori_win_left",
    "ori_win_right",
    "layout_q",
    "layout_kv",
    "softmax_scale",
    "return_softmax_lse",
)


def _is_paged_kv_contiguous(kv, layout_kv):
    if layout_kv != "PA_BBND":
        return kv.is_contiguous()
    if len(kv.shape) != 4:
        return False
    s = kv.shape
    st = kv.stride()
    return (
        (s[3] <= 1 or st[3] == 1)
        and (s[2] <= 1 or st[2] == s[3])
        and (s[1] <= 1 or st[1] == s[2] * s[3])
        and (s[0] <= 1 or st[0] >= s[1] * s[2] * s[3])
    )


def _dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def _contract(
    q,
    ori_kv,
    cmp_kv,
    cmp_sparse_indices,
    ori_block_table,
    cmp_block_table,
    cu_seqlens_q,
    cu_seqlens_ori_kv,
    cu_seqlens_cmp_kv,
    seqused_q,
    seqused_ori_kv,
    seqused_cmp_kv,
    cmp_topk_length,
    sinks,
    *,
    cmp_ratio,
    ori_mask_mode,
    cmp_mask_mode,
    ori_win_left,
    ori_win_right,
    layout_q,
    layout_kv,
    softmax_scale,
):
    """Validate the public contract before any output allocation."""
    if len(q.shape) not in (3, 4) or int(q.shape[-1]) != 512:
        return "mixed-quant sparse MLA requires q [T, N1, 512] or [B, S1, N1, 512]"
    heads = int(q.shape[1] if len(q.shape) == 3 else q.shape[2])
    if not 1 <= heads <= MAX_HEADS:
        return "mixed-quant sparse MLA requires 1..%d query heads" % MAX_HEADS
    if _dtype(q) not in ("bfloat16", "float16"):
        return "mixed-quant sparse MLA requires bfloat16 or float16 queries"
    if cmp_kv is not None and cmp_sparse_indices is None:
        return "cmp_kv requires cmp_sparse_indices (HCA route is not supported)"
    if layout_q not in ("TND", "BSND"):
        return "mixed-quant sparse MLA requires TND or BSND queries"
    if layout_kv not in ("TND", "BSND", "PA_BBND"):
        return "mixed-quant sparse MLA requires TND, BSND or PA_BBND KV"
    if layout_kv != "PA_BBND" and layout_q != layout_kv:
        return "non-paged query and KV layouts must match"
    kv_ndim = 3 if layout_kv == "TND" else 4
    if ori_kv is None:
        return "mixed-quant sparse MLA requires original KV records"
    if len(ori_kv.shape) != kv_ndim or int(ori_kv.shape[-2]) != 1 or int(ori_kv.shape[-1]) not in ORI_RECORD_BYTES:
        if kv_ndim == 3:
            return "TND original KV requires 528-byte records [rows, 1, 528]"
        return "original KV requires paged 528-byte records [pages, page, 1, 528]"
    if _dtype(ori_kv) != "uint8" or int(ori_kv.shape[1]) < 1:
        return "original KV requires uint8 records on token pages"
    if cmp_kv is not None:
        if len(cmp_kv.shape) != kv_ndim or int(cmp_kv.shape[-2]) != 1 or int(cmp_kv.shape[-1]) not in CMP_RECORD_BYTES:
            if kv_ndim == 3:
                return "TND compressed KV requires 288-byte records [rows, 1, 288]"
            return "compressed KV requires paged 288-byte records [pages, page, 1, 288]"
        if _dtype(cmp_kv) != "uint8" or int(cmp_kv.shape[1]) < 1:
            return "compressed KV requires uint8 records on token pages"
    else:
        if cmp_sparse_indices is not None:
            return "compressed sparse indices require compressed KV"
        if cmp_mask_mode != 0:
            return "cmp_mask_mode must be 0 without compressed KV"
    if layout_q == "TND":
        if len(q.shape) != 3:
            return "TND query layout requires q [T1, N1, 512]"
        if cu_seqlens_q is None and seqused_q is None:
            return "TND queries require cu_seqlens_q or seqused_q"
        batch = int(cu_seqlens_q.numel()) - 1 if cu_seqlens_q is not None else int(seqused_q.numel())
        total_rows = int(q.shape[0])
    else:
        if len(q.shape) != 4:
            return "BSND query layout requires q [B, S1, N1, 512]"
        batch = int(q.shape[0])
        total_rows = batch * int(q.shape[1])
    if cmp_sparse_indices is not None:
        if _dtype(cmp_sparse_indices) != "int32" or len(cmp_sparse_indices.shape) != 2:
            return "compressed sparse indices require int32 [T, topk]"
        if int(cmp_sparse_indices.shape[0]) != total_rows:
            return "compressed sparse indices require one row per query token"
        if int(cmp_sparse_indices.shape[1]) < 1:
            return "compressed sparse indices require topk >= 1"
    if cmp_topk_length is not None:
        if _dtype(cmp_topk_length) != "int32" or int(cmp_topk_length.numel()) != total_rows:
            return "cmp_topk_length requires int32 with one length per query token"
    if sinks is not None:
        if _dtype(sinks) != "float32" or tuple(sinks.shape) != (heads,):
            return "sinks require float32 [%d]" % heads
    if layout_kv == "PA_BBND":
        if ori_block_table is None:
            return "paged KV requires an original block table"
        if _dtype(ori_block_table) != "int32" or len(ori_block_table.shape) != 2:
            return "block tables require int32 [batch, pages]"
        if int(ori_block_table.shape[0]) != batch:
            return "original block table batch mismatch"
        if cmp_kv is not None:
            if cmp_block_table is None:
                return "paged KV requires a compressed block table"
            if _dtype(cmp_block_table) != "int32" or len(cmp_block_table.shape) != 2:
                return "block tables require int32 [batch, pages]"
            if int(cmp_block_table.shape[0]) != batch:
                return "compressed block table batch mismatch"
        if seqused_ori_kv is None:
            return "paged KV requires seqused_ori_kv"
        if cmp_kv is not None and seqused_cmp_kv is None:
            return "paged KV requires seqused_cmp_kv"
    elif layout_kv == "BSND":
        if int(ori_kv.shape[0]) != batch:
            return "original KV batch mismatch"
        if cmp_kv is not None and int(cmp_kv.shape[0]) != batch:
            return "compressed KV batch mismatch"
    else:
        if cu_seqlens_ori_kv is None and seqused_ori_kv is None:
            return "TND original KV requires cu_seqlens_ori_kv or seqused_ori_kv"
        if cmp_kv is not None and cu_seqlens_cmp_kv is None and seqused_cmp_kv is None:
            return "TND compressed KV requires cu_seqlens_cmp_kv or seqused_cmp_kv"
    for name, tensor, length in (
        ("cu_seqlens_q", cu_seqlens_q, batch + 1),
        ("cu_seqlens_ori_kv", cu_seqlens_ori_kv, batch + 1),
        ("cu_seqlens_cmp_kv", cu_seqlens_cmp_kv, batch + 1),
        ("seqused_q", seqused_q, batch),
        ("seqused_ori_kv", seqused_ori_kv, batch),
        ("seqused_cmp_kv", seqused_cmp_kv, batch),
    ):
        if tensor is None:
            continue
        if _dtype(tensor) != "int32" or tuple(tensor.shape) != (length,):
            return name + " requires int32 [%d] metadata" % length
    if int(cmp_ratio) not in (1, 2):
        return "cmp_ratio must be 1 or 2"
    if ori_mask_mode not in MASK_MODES or cmp_mask_mode not in (0, 3):
        return "unsupported original/compressed mask mode"
    # 压缩侧 causal(3) 同时适用于全量/causal 原始侧(3)与滑窗原始侧(4)：稀疏 topk
    # 已决定参与列，kernel 的批量记录路径对两者等价。
    if cmp_mask_mode == 3 and ori_mask_mode not in (3, 4, 5):
        return "cmp_mask_mode=3 requires ori_mask_mode=3, 4 or 5"
    if ori_mask_mode == 4 and (ori_win_left < 0 or ori_win_right < 0):
        return "ori_mask_mode=4 requires non-negative window bounds"
    if ori_mask_mode == 5 and ori_win_left < 0:
        return "ori_mask_mode=5 requires non-negative ori_win_left"
    scale = softmax_scale
    if scale is not None and not scale > 0:
        return "softmax_scale must be positive"
    for name, tensor in (
        ("q", q),
        ("cmp_sparse_indices", cmp_sparse_indices),
        ("ori_block_table", ori_block_table),
        ("cmp_block_table", cmp_block_table),
        ("cu_seqlens_q", cu_seqlens_q),
        ("cu_seqlens_ori_kv", cu_seqlens_ori_kv),
        ("cu_seqlens_cmp_kv", cu_seqlens_cmp_kv),
        ("seqused_q", seqused_q),
        ("seqused_ori_kv", seqused_ori_kv),
        ("seqused_cmp_kv", seqused_cmp_kv),
        ("cmp_topk_length", cmp_topk_length),
        ("sinks", sinks),
    ):
        if tensor is not None and hasattr(tensor, "is_contiguous") and not tensor.is_contiguous():
            return f"{name} must be contiguous"
    for name, kv in (("ori_kv", ori_kv), ("cmp_kv", cmp_kv)):
        if kv is not None and hasattr(kv, "is_contiguous") and hasattr(kv, "stride"):
            if not _is_paged_kv_contiguous(kv, layout_kv):
                if layout_kv == "PA_BBND":
                    return f"{name} PA_BBND records must be contiguous on dims 1..3 with stride(0) >= page * bytes"
                return f"{name} must be contiguous"
    return "supported"


def _query_rows(q, layout_q):
    """有效 query 行数：TND 为 T，BSND 为 B*S1。"""
    if str(layout_q) == "TND":
        return int(q.shape[0])
    return int(q.shape[0]) * int(q.shape[1])


def _flatten_query_indices(indices, total_rows):
    """BSND 的稀疏索引常按 [B,S1,1,topk] 给出；统一压成 [B*S1, topk]。"""
    if indices is None or indices.dim() <= 2:
        return indices
    return indices.reshape(total_rows, int(indices.shape[-1]))


def metadata_reason(
    q,
    ori_kv,
    cmp_kv,
    cmp_sparse_indices,
    ori_block_table,
    cmp_block_table,
    cu_seqlens_q,
    cu_seqlens_ori_kv,
    cu_seqlens_cmp_kv,
    seqused_q,
    seqused_ori_kv,
    seqused_cmp_kv,
    cmp_topk_length,
    sinks,
    *,
    cmp_ratio=1,
    ori_mask_mode=0,
    cmp_mask_mode=0,
    ori_win_left=-1,
    ori_win_right=-1,
    layout_q="TND",
    layout_kv="PA_BBND",
    softmax_scale=None,
    backend="auto",
    kernel_id=None,
):
    """Public metadata-only contract used by the facade and the fake kernel."""
    return _contract(
        q,
        ori_kv,
        cmp_kv,
        cmp_sparse_indices,
        ori_block_table,
        cmp_block_table,
        cu_seqlens_q,
        cu_seqlens_ori_kv,
        cu_seqlens_cmp_kv,
        seqused_q,
        seqused_ori_kv,
        seqused_cmp_kv,
        cmp_topk_length,
        sinks,
        cmp_ratio=int(cmp_ratio),
        ori_mask_mode=int(ori_mask_mode),
        cmp_mask_mode=int(cmp_mask_mode),
        ori_win_left=int(ori_win_left),
        ori_win_right=int(ori_win_right),
        layout_q=str(layout_q),
        layout_kv=str(layout_kv),
        softmax_scale=None if softmax_scale is None else float(softmax_scale),
    )


def infer(arguments, layouts):
    inputs = tuple(arguments[name] for name in INPUT_NAMES[:-1]) + (arguments.get("ori_topk_length"),)
    attrs = {name: arguments[name] for name in ATTRIBUTE_NAMES}
    q = inputs[0]
    total_rows = _query_rows(q, attrs["layout_q"])
    cmp_sparse_indices = _flatten_query_indices(inputs[3], total_rows)
    # A replayed request can drop part of its sliding window without
    # changing its absolute KV positions or the captured query shape.
    limit = inputs[14]
    if limit is not None:
        if (
            attrs["layout_q"] != "TND"
            or attrs["layout_kv"] != "PA_BBND"
            or int(attrs["ori_mask_mode"]) != 4
            or int(attrs["ori_win_right"]) != 0
            or not 0 <= int(attrs["ori_win_left"]) < 128
            or int(q.shape[1]) != 64
        ):
            raise ValueError("ori_topk_length requires 64-head TND/PA_BBND causal SWA with a window of up to 128")
        if (
            _dtype(limit) != "int32"
            or tuple(limit.shape) != (total_rows, 1)
            or limit.device != q.device
            or not limit.is_contiguous()
        ):
            raise ValueError("ori_topk_length requires contiguous int32 [T, 1] on the query device")
    reason = metadata_reason(
        inputs[0],
        inputs[1],
        inputs[2],
        cmp_sparse_indices,
        inputs[4],
        inputs[5],
        inputs[6],
        inputs[7],
        inputs[8],
        inputs[9],
        inputs[10],
        inputs[11],
        inputs[12],
        inputs[13],
        cmp_ratio=attrs["cmp_ratio"],
        ori_mask_mode=attrs["ori_mask_mode"],
        cmp_mask_mode=attrs["cmp_mask_mode"],
        ori_win_left=attrs["ori_win_left"],
        ori_win_right=attrs["ori_win_right"],
        layout_q=attrs["layout_q"],
        layout_kv=attrs["layout_kv"],
        softmax_scale=None if attrs["softmax_scale"] in (None, 0.0) else float(attrs["softmax_scale"]),
    )
    if reason != "supported":
        raise ValueError(reason)
    heads = int(q.shape[1] if len(q.shape) == 3 else q.shape[2])
    lse_shape = (total_rows, heads) if attrs["return_softmax_lse"] else (0,)
    if attrs["return_softmax_lse"]:
        # 复用 lse 输出缓冲的扩展约定：调用方通过 out=(out, lse_stats) 预分配
        # [2, total_rows, heads] 时，[0] 写 max_logits、[1] 写 lse（与 FlashMLA
        # prefill 返回顺序一致）；未提供扩展缓冲时维持 [total_rows, heads]。
        supplied = arguments.get("out")
        if isinstance(supplied, (tuple, list)) and len(supplied) == 2:
            lse_shape_out = tuple(int(d) for d in supplied[1].shape)
            if lse_shape_out == (2, total_rows, heads):
                lse_shape = lse_shape_out
            elif lse_shape_out != (total_rows, heads):
                raise ValueError(
                    "lse output requires shape [%d, %d] or [2, %d, %d] (max_logits, lse)"
                    % (total_rows, heads, total_rows, heads)
                )
    return Invocation(
        inputs=inputs,
        attributes=attrs,
        outputs=(
            OutputSpec(shape=tuple(int(d) for d in q.shape), dtype=_dtype(q), device=q.device),
            OutputSpec(shape=lse_shape, dtype="float32", device=q.device),
        ),
        inference=InferenceSpec(),
    )


def validate_values(arguments):
    """Shape, dtype and route constraints are validated in infer."""
    return None


OPERATOR = OperatorDefinition(
    name="mixed_quant_sparse_flash_mla",
    domain="deepseek_v4_1",
    model="deepseek_v4_1",
    op=OP,
    schema=(
        "(Tensor q, Tensor ori_kv, Tensor? cmp_kv=None, "
        "Tensor? cmp_sparse_indices=None, "
        "Tensor? ori_block_table=None, Tensor? cmp_block_table=None, "
        "Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_ori_kv=None, "
        "Tensor? cu_seqlens_cmp_kv=None, Tensor? seqused_q=None, "
        "Tensor? seqused_ori_kv=None, Tensor? seqused_cmp_kv=None, "
        "Tensor? cmp_topk_length=None, Tensor? sinks=None, Tensor? ori_topk_length=None, "
        "*, int cmp_ratio=1, int ori_mask_mode=0, "
        "int cmp_mask_mode=0, int ori_win_left=-1, int ori_win_right=-1, "
        'str layout_q="TND", str layout_kv="PA_BBND", float softmax_scale=0.0, '
        "bool return_softmax_lse=False) -> (Tensor, Tensor)"
    ),
    output_names=("out", "lse"),
    infer=infer,
    validate_values=validate_values,
    tensor_shapes=TENSOR_SHAPES,
    description=(
        "DeepSeek V4.1 mixed-quantized sparse MLA with paged 528B FP8 original KV "
        "and optional 288B FP4 compressed KV. Returns (out, lse); lse is empty (0,) "
        "unless return_softmax_lse=True. With a caller-preallocated [2, T, H] lse "
        "buffer via out=(out, lse_stats), [0] receives max_logits and [1] receives "
        "lse (prefill statistics extension)."
    ),
)
