"""Backend-independent declaration for deepseek_v4_1.quant_lightning_indexer.

This operator is deliberately hand-entered: ``q`` is a ``(q_data, q_sf)``
pair and the API has two cooperating callables (metadata builder + operator),
which a single functional Torch schema cannot express.  Therefore there is no
generated ``schema``/``torch_declarations`` bridge: ``torch.ops``, ``meta``
dispatch and ``torch.compile`` are not supported; call through
``flashinfer.deepseek_v4_1``.  The normative contract is the docs page
``docs/operators/models/deepseek_v4_1/quant_lightning_indexer.md``.
"""

from flashinfer.operators.definition import OperatorDefinition

OP = "deepseek_v4_1.quant_lightning_indexer"
OUTPUT_NAMES = ("indices", "values", "candidates", "compact_lens")

PUBLIC_ENTRY = "flashinfer.operators.models.deepseek_v4_1.quant_lightning_indexer.entry:quant_lightning_indexer"

OPERATOR = OperatorDefinition(
    name="quant_lightning_indexer",
    domain="deepseek_v4_1",
    model="deepseek_v4_1",
    op=OP,
    schema="",
    output_names=OUTPUT_NAMES,
    public_entry=PUBLIC_ENTRY,
    description=(
        "QLI (Quant Lightning Indexer): dense decode MXFP4 indexer over "
        "paged KV. q=(q_data int8 [T,1,32,64], q_sf int16 [T,1,32,2]) packs 32 "
        "query heads of width 128 (two E2M1 nibbles per byte, low nibble first; "
        "four E8M0 scale bytes per head); kv_cache uint8 [P,page_kv,1,68] is "
        "page-major fused key/scale storage (64 data bytes + 4 scale bytes per "
        "token, page_kv in {64,128}, padded stride(0) allowed); weights bfloat16 "
        "[T,32]; context_lens/indices int32 [T], block_table int32 "
        "[T,kvlen//page_kv]; kvlen a multiple of 16384; topk in {512,2048}; metadata comes from "
        "quant_lightning_indexer_metadata. Each contiguous equal-indices run is "
        "one request: context_lens lies in [0,kvlen] and no row exceeds the "
        "run's last row (the request KV bound); out-of-range entries are "
        "undefined behavior. Returns indices int32 [T,topk] (selected logical "
        "token ids, ascending, -1 fill), values bfloat16 [T,topk] (aligned "
        "logits, -inf fill, None when return_value=False), candidates int32 "
        "[T,2048] (selected 8-token block ids, ascending, -1 fill) and "
        "compact_lens int32 [T]. See the docs page for the normative contract."
    ),
)
