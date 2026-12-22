# DeepSeek BF16 GEMM host tiling

The dense BF16 host selector in `jit_kernels/` uses the matrix dimensions,
layout, output type and available Cube cores to choose a tile configuration.
The AOT entry reads that configuration at launch. The two fixed projections
use separate device targets for their output types and dimensions.

See the [operator license](../LICENSE).
