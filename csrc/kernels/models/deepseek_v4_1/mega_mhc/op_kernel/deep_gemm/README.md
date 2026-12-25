# Kernel headers of DeepGEMM-Ascend

The headers in this directory are the mHC kernel of
[DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend) (`deep_gemm/include/deep_gemm/`),
at revision `fd5d22d`, adapted for 28, 32 and 36 Cube cores. DeepGEMM-Ascend is
distributed under the MIT License; its license text is in `LICENSE` next to this file.

Only the headers that the mHC kernel includes are kept:

| File | Content |
| --- | --- |
| `mega_mhc.hpp` | the kernel |
| `mega_mhc_epilogue.hpp`, `simd/mega_mhc.hpp`, `simd/mega_mhc_epilogue.hpp` | its Norm/Quant and Mix epilogues |
| `layout/mega_mhc.hpp` | block sizes, core geometries, argument structures, workspace layout |
| `mega_mhc_plan.hpp` | the host plan: core geometry and block sizes for a token count; `tools/gen_mega_mhc_deep_gemm_variants.cpp` reads it to generate the variant table of the operator |
| `ascend.hpp`, `ascend/*.hpp`, `common.hpp` | device primitives and shared definitions |

The optional JIT MXFP4 E2M1 quantization and packing follow
[DeepGEMM-Ascend PR #56 at d1ad82c](https://github.com/deepseek-ai/DeepGEMM-Ascend/commit/d1ad82ca23d65d186fa86329306b9a1b4672f474).
The local block and row paths both quantize normalized BF16 rows in UB. FP4 uses one block
slot and shares the existing Y and scale synchronization IDs with FP8.

Local changes to the upstream headers:

- The core count is a template argument of the kernel. A small structure derives the number of
  K splits and the Cube cores per split from it, so that one source builds for 28, 32 and 36
  Cube cores; the plan chooses two lanes per split for small batches on 28 and 32 cores.
- On 28 cores, four splits of seven lanes cover 129 to 224 tokens in one wave.
- On 36 cores, four splits of nine lanes support projection double buffering and block
  prefetch for Norm/Quant on H5120. Wave five keeps a row-wise drain for partial blocks.
- 32 cores also use four splits of eight lanes for the hidden sizes whose H tiles are not a multiple of
  eight, at the token counts from 768 to 2304 where this shortens the main loop.
- Square sums are stored in groups of 16 rows, the new residual of the final chunks can be left
  in the L2 cache, and the workspace layout takes the number of K splits.
- `mega_mhc.hpp` takes its arguments from the operator entry when it is built with
  `DG_AOT_KERNEL`; the DeepGEMM launcher builds it without that macro.
- The final Norm/Quant works on whole 16-row blocks and issues the loads of a block ahead, instead
  of normalizing the rows one by one; the Mix epilogue issues the loads of its inputs before
  Norm/Quant runs. The results are the same, the end of the kernel is shorter.
- The kernel starts its work earlier: the L1 buffer of the residual is not cleared when all M blocks
  are full, the L1 buffer of X is not cleared when all M blocks are full and every row of it is
  written (M blocks of 32 rows), the Vector sub-blocks issue their first loads of X before they
  build the coefficient matrices, and the Norm/Quant weight is loaded when the kernel starts. With
  M blocks of 16 rows half of the buffer of X is never written, and the Post MAD multiplies those
  rows by zero: a NaN or Inf left there by an earlier kernel would make every output NaN, so the
  buffer of X is cleared in that case. Upstream clears both buffers at the start of every kernel.
