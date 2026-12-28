"""Public glm_v5 entry for hisparse_post_qlih."""

__all__ = ["hisparse_post_qlih"]


def hisparse_post_qlih(
    meta,
    scores,
    src,
    dst,
    counts,
    source,
    inverse,
    tags,
    empty,
    reserve,
    group_size,
    kv_block_size=128,
):
    """Commit demand-fill copies to physical tags and evict cold slots using pooled scores.

    Caller-owned buffers tags, empty are mutated.
    See docs/operators/models/glm_v5/hisparse_post_qlih.md for shapes and lifetimes.
    """
    import torch

    from flashinfer.aclnn._ops import ensure_registered

    if any(
        type(x) is not int
        for x in (
            reserve,
            group_size,
            kv_block_size,
        )
    ):
        raise ValueError("Scalar parameters must be integers")
    ensure_registered()
    torch.ops.flashinfer.hisparse_post_qlih(
        meta,
        scores,
        src,
        dst,
        counts,
        source,
        inverse,
        tags,
        empty,
        reserve,
        group_size,
        kv_block_size,
    )
