set(bf16_root "${CMAKE_CURRENT_LIST_DIR}")
set(bf16_shared_headers "${FI_INPUT_ROOT}/csrc/kernels/models/deepseek_v4_1/gemm_common/op_kernel/arch35")
list(APPEND FI_INCLUDES "${bf16_shared_headers}")

function(bf16_object n k out direct output)
  set(vectors 2)
  set(path mixed)
  if(direct)
    set(vectors 0)
    set(path direct)
  endif()
  set(entry "bf16_gemm_${n}_${k}_${path}")
  set(base "${CMAKE_CURRENT_BINARY_DIR}/${entry}")
  set(source "${bf16_root}/op_kernel/native.cpp")
  set(cann "${ASCEND_CANN_PACKAGE_PATH}")
  add_custom_command(OUTPUT "${base}.o"
    COMMAND "${cann}/bin/bisheng" -O2 --npu-arch=dav-3510 --cce-aicore-only
      -mllvm -enable-hiipu-vf-loop-unroll -mllvm -cce-aicore-dcpreload-args=false
      --cce-disable-vf-stack-reserved-ubuf -std=c++20
      "-I${bf16_root}/op_kernel/arch35" "-I${bf16_shared_headers}" "-I${cann}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc/include/adv_api"
      -x asc "-DFI_BF16_ENTRY=${entry}" "-DFI_BF16_VECTORS=${vectors}"
      "-DFI_BF16_N=${n}" "-DFI_BF16_K=${k}" "-DFI_BF16_DIRECT=${direct}" "-DFI_BF16_OUT=${out}"
      "${source}" -o "${base}.rel.o"
    COMMAND "${cann}/bin/ld.lld" -m aicorelinux -Ttext 0 --no-mmap-output-file
      "${base}.rel.o" -o "${base}.o"
    DEPENDS "${source}" ${bf16_headers}
    BYPRODUCTS "${base}.rel.o"
    VERBATIM)
  set(${output} "${base}.o" PARENT_SCOPE)
endfunction()

function(flashinfer_configure_kernel target)
  file(GLOB_RECURSE bf16_headers "${bf16_root}/op_kernel/arch35/*.hpp" "${bf16_shared_headers}/*.hpp")
  bf16_object(1024 5120 float false c2_mixed)
  bf16_object(1024 5120 float true c2_direct)
  bf16_object(129280 5120 bfloat16_t false head_mixed)
  bf16_object(129280 5120 bfloat16_t true head_direct)
  set(objects "${c2_mixed}" "${c2_direct}" "${head_mixed}" "${head_direct}")
  add_custom_target(bf16_objects ALL DEPENDS ${objects})
  add_library(bf16_launch SHARED "${bf16_root}/op_host/direct.cpp")
  target_compile_features(bf16_launch PRIVATE cxx_std_20)
  target_include_directories(bf16_launch PRIVATE "${bf16_root}/op_kernel/arch35" "${bf16_shared_headers}" "${bf16_root}/op_jit"
    "${ASCEND_CANN_PACKAGE_PATH}/include")
  target_link_libraries(bf16_launch PRIVATE "${ASCEND_CANN_PACKAGE_PATH}/lib64/libascendcl.so")
  npu_op_package_add(${FI_PACKAGE_VENDOR} FILES ${objects} "$<TARGET_FILE:bf16_launch>" PACKAGE_PATH bf16_direct)

  flashinfer_kernel_compile_options(${target}
    -std=c++20
    --cce-auto-sync=off
    --cce-disable-vf-stack-reserved-ubuf
    -mllvm -enable-hiipu-vf-loop-unroll
    -mllvm -cce-aicore-dcpreload-args=false
    -Wno-deprecated-declarations)
endfunction()
