# mHC kernel compiled at run time

`bridge.cpp` is the host bridge that Python loads (see `shape_jit.py` next to the Ascend C
implementation). It takes the plan of the DeepGEMM launcher for the shape of a call from the
plan header of the kernel, compiles the kernel of that shape with the bisheng compiler of CANN
and launches it the way DeepGEMM launches it. The same operator directory also supplies the
sources of the operator package under `op_kernel/`.

Source licenses and pins are recorded here.

| Source | Revision | Ported material |
| --- | --- | --- |
| DeepGEMM-Ascend | `fd5d22d` | The kernel and its plan under `../op_kernel/deep_gemm/`; see the README and the license there. |
| DeepJIT | `18fe520b0473fc45d32d2f0e86923da707de19ab` | The header-only Ascend backend and its runtime dependencies under `vendor/deep-jit/`. See the [license](vendor/deep-jit/LICENSE). |

The copy of DeepJIT is the Ascend part of that revision without its CUDA backend and its Python
API, with these local changes: the cache directory can be given in the configuration, the
arguments passed to the compiler shell are quoted, stack traces are symbolized only when the
elfutils development headers are present, a kernel that another thread has compiled in the
meantime is taken from the cache, and the include directory of CANN is also looked up under
`x86_64-linux` for hosts with that architecture. The files are formatted with the clang-format of the repository.

The first call needs the bisheng compiler and `ld.lld` of CANN (`ASCEND_HOME_PATH`) and a host
compiler with `std::format` (`FLASHINFER_MHC_CXX`, the system `c++`, or the compiler under
`tools/hcc` of CANN). When one of them is missing, the operator uses its package instead.
