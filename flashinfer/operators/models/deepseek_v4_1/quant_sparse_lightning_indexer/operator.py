# ---------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# ---------------------------------------------------------------------------

"""DeepSeek V4.1 quantized sparse lightning indexer."""

from flashinfer.operators import OperatorDefinition

# Export the metadata helper alongside the registered Decode function.
# The model and domain names also determine the namespace used by catalog discovery.
OPERATOR = OperatorDefinition(
    name="quant_sparse_lightning_indexer",
    domain="deepseek_v4_1",
    model="deepseek_v4_1",
    op="deepseek_v4_1.quant_sparse_lightning_indexer",
    public_entry="flashinfer.operators.models.deepseek_v4_1.quant_sparse_lightning_indexer:quant_sparse_lightning_indexer",
    output_names=("indices", "values", "logits"),
    description=("MXFP4 sparse lightning indexer with paged Decode snapshots, BF16 scores and restored token indices."),
)
