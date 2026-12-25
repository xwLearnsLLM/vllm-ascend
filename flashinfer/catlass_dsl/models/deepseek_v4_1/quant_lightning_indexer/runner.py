"""Runner for quant_lightning_indexer: adapts the QLI contract to the framework."""

from threading import Lock


class QuantLightningIndexerRunner:
    """Adapt both QLI entry points to the framework runner contract.

    The DSL metadata builder owns its locked warm-launch cache; this runner
    keeps a per-instance compile/validation gate only so the first call in a
    process cannot race the DSL stage import, and exposes a strict positional
    signature for each entry point (unknown keyword arguments are rejected).
    """

    def __init__(self, descriptor):
        self._descriptor = descriptor
        self._lock = Lock()

    def metadata(self, context_lens, block_table, indices, page_kv, qk_dtype, kvlen):
        import torch

        from .quant_lightning_indexer import quant_lightning_indexer_metadata

        with self._lock, torch.npu.device(context_lens.device):
            return quant_lightning_indexer_metadata(context_lens, block_table, indices, page_kv, qk_dtype, kvlen)

    def __call__(self, q, kv_cache, weights, metadata, *, topk=512, return_value=False):
        import torch

        from .quant_lightning_indexer import quant_lightning_indexer

        with self._lock, torch.npu.device(kv_cache.device):
            return quant_lightning_indexer(q, kv_cache, weights, metadata, topk=topk, return_value=return_value)
