"""Public glm_v5 entry for hisparse_pre_qlih."""

__all__ = ["hisparse_pre_qlih"]


def hisparse_pre_qlih(
    starts,
    requests,
    lengths,
    states,
    source,
    resident,
    hot,
    tables,
    valid,
    ends,
    tags,
    inverse,
    slots,
    empty,
    meta,
    page_stride,
    kv_block_size=128,
    resident_hot_block_null_value=0,
    projection_state=None,
):
    """Prepare demand-fill tables, physical tags, inverse page mappings and empty slots in place.

    Caller-owned buffers tables, valid, ends, tags, inverse, slots, empty, meta and optional projection_state are mutated.
    See docs/operators/models/glm_v5/hisparse_pre_qlih.md for shapes and lifetimes.
    """
    import torch

    from flashinfer.aclnn._ops import ensure_registered

    if any(
        type(x) is not int
        for x in (
            page_stride,
            kv_block_size,
            resident_hot_block_null_value,
        )
    ):
        raise ValueError("Scalar parameters must be integers")
    ensure_registered()
    args = (
        starts,
        requests,
        lengths,
        states,
        source,
        resident,
        hot,
        tables,
        valid,
        ends,
        tags,
        inverse,
        slots,
        empty,
        meta,
        page_stride,
        kv_block_size,
        resident_hot_block_null_value,
    )
    if projection_state is None:
        return torch.ops.flashinfer.hisparse_pre_qlih_out(*args)
    return torch.ops.flashinfer.hisparse_pre_qlih(*args, projection_state)
