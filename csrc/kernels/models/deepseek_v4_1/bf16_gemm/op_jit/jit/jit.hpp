#pragma once

namespace flashinfer::deepseek {

struct Runtime {
    // The source revision fixes this value for its GEMM instantiations.
    static constexpr int get_mk_alignment_for_contiguous_layout()
    {
        return 256;
    }
};

}  // namespace flashinfer::deepseek
