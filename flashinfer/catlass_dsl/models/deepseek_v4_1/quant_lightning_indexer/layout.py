"""QLI tensor layout constants and the public shape contract.

Shapes follow the QLI contract in
``docs/operators/models/deepseek_v4_1/quant_lightning_indexer.md``.  ``T``
(query rows), ``P`` (physical KV pages), ``page_kv`` (64 or 128) and ``kvlen``
are run-time values.
"""

ROWS_PER_REQUEST = 12
ALIGNED_RUN_ROWS = 6
QUERY_GROUPS = 32
LOGICAL_HEAD_DIM = 128
PACKED_HEAD_DIM = LOGICAL_HEAD_DIM // 2
# Tile constant of the dense scoring kernel: 4*TILE_PAGE_SIZE = 512 KV columns
# per tile in that kernel.  It is unrelated to the run-time page size
# ``page_kv`` (64 or 128); do not use it as a page-size validation bound.
TILE_PAGE_SIZE = 128
TOPK = 512
TOPK_RANGE = (512, 2048)
CANDIDATE_BLOCK_SIZE = 8
CANDIDATE_CAPACITY = 2048
PAGE_KV_VALUES = (64, 128)
KVLEN_ALIGNMENT = 16384
