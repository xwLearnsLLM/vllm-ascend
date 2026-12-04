"""Compatibility exports and domain implementation collection."""

from .matmul.runner import TritonMatmulRunner  # noqa: F401  # Compatibility re-exports.


def gemm_descriptors():
    from flashinfer.operators.implementation import implementation_descriptors

    return implementation_descriptors(backend="triton", domain='gemm')
