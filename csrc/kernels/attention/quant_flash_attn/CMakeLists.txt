function(flashinfer_configure_kernel target)
  flashinfer_kernel_compile_options(${target}
    --cce-auto-sync=off
    -Wno-deprecated-declarations)
  if(NOT "FLASHINFER_QFA_ARCH22" IN_LIST FI_DEFINITIONS)
    flashinfer_kernel_compile_options(${target} -DENABLE_CV_COMM_VIA_SSBUF=true)
  endif()
endfunction()
