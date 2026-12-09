"""C++ standard for the host adapters that compile against Torch headers.

Torch 2.13 moved its public headers to C++20 (``requires`` clauses in
``ATen/core/TensorBase.h``), so a hardcoded ``-std=c++17`` is an upper bound on
the Torch version this repository can be built against, not a lower one. Torch
exposes the standard it needs through no public API, so ask the compiler
instead: a newer standard still compiles the older Torch headers, which leaves
a floor on the compiler and no ceiling on Torch.
"""

import functools
import subprocess

# Newest first. A Torch release that needs a newer standard adds an entry here;
# it never adds a version check that would cap Torch.
STANDARDS = ("c++20", "c++17")


@functools.lru_cache(maxsize=None)
def cxx_standard(compiler):
    """Return the newest standard in ``STANDARDS`` that ``compiler`` accepts."""
    for standard in STANDARDS:
        probe = subprocess.run(
            [compiler, "-std=" + standard, "-x", "c++", "-E", "-"],
            input=b"",
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if probe.returncode == 0:
            return standard
    raise RuntimeError(
        "%s accepts none of %s; building the Torch host adapters needs C++17 or newer"
        % (compiler, ", ".join(STANDARDS))
    )


__all__ = ["STANDARDS", "cxx_standard"]
