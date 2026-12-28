# Options used by the HiSparse fused scatter-copy-quant sparse flash attention kernels (arch22 and arch35).
function(flashinfer_configure_host target)
  target_compile_options(${target} PRIVATE -Wno-deprecated-declarations)
endfunction()

function(flashinfer_configure_kernel target)
  flashinfer_kernel_compile_options(${target} --cce-auto-sync=off -Wno-deprecated-declarations)
endfunction()
