// Host-side SoC switch for the imported QLIH sources. The OpDef code generation
// and the host compile both receive FI_COMPUTE_UNIT from the package target
// (ascend910_93 for Ascend910C, ascend950 for Ascend950), the same idiom as
// attention/mla_qkv_prolog/include/flashinfer_ascend/arch22/mla_qkv_prolog_latent_tiling.h.
// QLIH_ARCH22 is 1 on Ascend910C (arch22) and 0 on Ascend950 (arch35).
#pragma once

#define QLIH_ARCH22_ascend910_93 1
#define QLIH_ARCH22_ascend950 0
#define QLIH_JOIN_IMPL(a, b) a##b
#define QLIH_JOIN(a, b) QLIH_JOIN_IMPL(a, b)
#ifndef FI_COMPUTE_UNIT
#error "FI_COMPUTE_UNIT must be defined by the flashinfer-ascend package target"
#endif
#define QLIH_ARCH22 QLIH_JOIN(QLIH_ARCH22_, FI_COMPUTE_UNIT)
