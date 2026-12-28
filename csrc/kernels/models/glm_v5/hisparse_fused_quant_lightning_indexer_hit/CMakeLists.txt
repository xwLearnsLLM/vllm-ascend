# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Ported from nanovllm-DSA-offload ops_lih_hisparse at 38deab2a
# (Ascend910C arch22 + Ascend950 arch35).

function(flashinfer_configure_host target)
  target_compile_options(${target} PRIVATE -Wno-deprecated-declarations)
endfunction()

# Both mixed AI Core kernels use explicit synchronization (vllm-ascend
# op_host/CMakeLists.txt); the A5 entry calls vector functions, which needs the
# relocatable kernel binary.
function(flashinfer_configure_kernel target)
  flashinfer_kernel_compile_options(${target}
    --cce-auto-sync=off -Wno-deprecated-declarations
    -mllvm -cce-vf-remove-membar=false
    -mllvm -cce-aicore-hoist-movemask=false
    --op_relocatable_kernel_binary=true)
endfunction()
