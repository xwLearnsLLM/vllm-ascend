"""Public QLI entry points with dispatcher routing and support admission.

``flashinfer.deepseek_v4_1.quant_lightning_indexer`` and
``quant_lightning_indexer_metadata`` are hand-written facades over the CATLASS
DSL implementation.  They keep the DSL functions' argument lists unchanged
while exposing the framework-standard ``backend`` and ``kernel_id`` selectors
and checking the declared capability/admission rules.  The normative contract
is ``docs/operators/models/deepseek_v4_1/quant_lightning_indexer.md``.
"""

from flashinfer.catlass_dsl.models.deepseek_v4_1.quant_lightning_indexer.validation import (
    validate_metadata_args,
    validate_operator_args,
)

__all__ = ["quant_lightning_indexer", "quant_lightning_indexer_metadata"]

OP = "deepseek_v4_1.quant_lightning_indexer"


def _dtype_name(dtype):
    return str(dtype).removeprefix("torch.")


def _backend_name(backend):
    return getattr(backend, "value", backend)


def _metadata(context_lens, block_table, indices, page_kv, qk_dtype, kvlen, *, backend=None, kernel_id=None):
    """Validate and dispatch the metadata stage through its registered runner."""
    from flashinfer.runtime import build_signature, current_hardware, dispatch
    from flashinfer.runtime.runner import selected_runner

    validate_metadata_args(context_lens, block_table, indices, page_kv, qk_dtype, kvlen)
    specializations = {
        "stage": "metadata",
        "page_kv": str(page_kv),
        "qk_dtype": _dtype_name(qk_dtype),
    }
    tensors = (context_lens, block_table, indices)
    signature = build_signature(OP, tensors, specializations=specializations)
    decision = dispatch(signature, current_hardware(), backend=_backend_name(backend), kernel_id=kernel_id)
    runner = selected_runner(decision.kernel_id)
    return runner.metadata(context_lens, block_table, indices, page_kv, qk_dtype, kvlen)


def quant_lightning_indexer_metadata(
    context_lens, block_table, indices, page_kv, qk_dtype, kvlen, *, backend=None, kernel_id=None
):
    """Build QLI metadata (device schedule + input references) per the contract.

    ``context_lens [T]``, ``block_table [T, kvlen // page_kv]`` and
    ``indices [T]`` follow the contract: every ``context_lens`` entry lies in
    ``[0, kvlen]`` and in each maximal contiguous equal-id request run no row
    exceeds the last row (so the last row is the request's KV upper bound and
    maximum; earlier rows may be non-monotone), then runs are packed separately
    with padding at the run end.  Out-of-range entries or a row exceeding its
    run's last row are out-of-contract and have undefined behavior.  Rows of
    one request run must list the same pages, and every page-table entry
    accessed by the visible range must be a valid physical page in ``[0, P)``;
    out-of-contract entries have undefined behavior.  Host validation does not
    read tensor contents.

    Metadata caches by input object identity and parameters while re-issuing
    the device pack kernel on each call, so in-place ``context_lens`` updates
    are observed by calling the builder again with the same objects.  The
    returned metadata reuses internal buffers: do not use an earlier metadata
    result after rebuilding metadata for the same inputs, and do not share one
    metadata object across concurrent streams.  ``backend`` and ``kernel_id``
    select the implementation through the framework dispatcher.
    """
    return _metadata(
        context_lens,
        block_table,
        indices,
        page_kv,
        qk_dtype,
        kvlen,
        backend=backend,
        kernel_id=kernel_id,
    )


def quant_lightning_indexer(
    q, kv_cache, weights, metadata, *, topk=512, return_value=False, backend=None, kernel_id=None
):
    """Run QLI and return ``(indices, values, candidates, compact_lens)``.

    Each maximal contiguous equal-id request run has ``context_lens`` entries
    in ``[0, kvlen]`` with no row exceeding the last row, so its last row is
    the request's KV upper bound and maximum (earlier rows may be non-monotone)
    and every row's visible length is its own ``context_lens`` entry.  Runs are
    packed separately with padding at the run end, even when ``T`` or a run
    length is not a multiple of twelve.  ``indices`` and ``values`` are
    ``[T, topk]`` (``values`` is ``None`` when ``return_value=False``),
    ``candidates`` is ``[T, 2048]`` and ``compact_lens`` is ``[T]``.
    ``indices``, ``candidates`` and ``compact_lens`` are exact; ``values``
    allows a 0.05 atol/rtol due to bfloat16 accumulation order.  ``backend``
    and ``kernel_id`` select the implementation through the framework
    dispatcher.
    """
    from flashinfer.runtime import build_signature, current_hardware, dispatch
    from flashinfer.runtime.runner import run_selected

    _, _, view = validate_operator_args(q, kv_cache, weights, metadata, topk=topk, return_value=return_value)
    specializations = {
        "stage": "operator",
        "page_kv": str(view.page_kv),
        "qk_dtype": _dtype_name(view.qk_dtype),
        "topk": str(topk),
        "return_value": str(return_value),
    }
    q_data, q_sf = q
    tensors = (q_data, q_sf, kv_cache, weights, metadata)
    signature = build_signature(OP, tensors, specializations=specializations)
    decision = dispatch(signature, current_hardware(), backend=_backend_name(backend), kernel_id=kernel_id)
    return run_selected(
        decision.kernel_id,
        q,
        kv_cache,
        weights,
        metadata,
        topk=topk,
        return_value=return_value,
    )
