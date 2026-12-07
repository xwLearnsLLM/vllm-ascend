function(flashinfer_configure_kernel target)
  flashinfer_kernel_compile_options(${target} --cce-auto-sync=off -Wno-deprecated-declarations)
endfunction()
