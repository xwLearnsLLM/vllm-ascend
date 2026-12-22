set(fp8_root "${CMAKE_CURRENT_LIST_DIR}")
set(fp8_shared_headers "${FI_INPUT_ROOT}/csrc/kernels/models/deepseek_v4_1/gemm_common/op_kernel/arch35")
list(APPEND FI_INCLUDES "${fp8_shared_headers}")

function(fp8_object precision operand n k out direct output)
  set(vectors 2)
  set(path mixed)
  if(direct)
    set(vectors 0)
    set(path direct)
  endif()
  set(entry "${precision}_gemm_${n}_${k}_${path}")
  set(base "${CMAKE_CURRENT_BINARY_DIR}/${entry}")
  set(source "${fp8_root}/op_kernel/native.cpp")
  set(cann "${ASCEND_CANN_PACKAGE_PATH}")
  add_custom_command(OUTPUT "${base}.o"
    COMMAND "${cann}/bin/bisheng" -O2 --npu-arch=dav-3510 --cce-aicore-only
      -std=c++20 -mllvm -enable-hiipu-vf-loop-unroll -mllvm -cce-aicore-dcpreload-args=false
      --cce-disable-vf-stack-reserved-ubuf "-I${fp8_root}/op_kernel/arch35" "-I${fp8_shared_headers}"
      "-I${cann}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc/include/adv_api"
      -x asc "-DFI_FP8_ENTRY=${entry}" "-DFI_FP8_VECTORS=${vectors}"
      "-DFI_FP8_N=${n}" "-DFI_FP8_K=${k}" "-DFI_FP8_DIRECT=${direct}" "-DFI_FP8_OUT=${out}"
      "-DFI_FP8_OPERAND=${operand}" "${source}" -o "${base}.rel.o"
    COMMAND "${cann}/bin/ld.lld" -m aicorelinux -Ttext 0 --no-mmap-output-file "${base}.rel.o" -o "${base}.o"
    DEPENDS "${source}" ${fp8_headers}
    BYPRODUCTS "${base}.rel.o"
    VERBATIM)
  set(${output} "${base}.o" PARENT_SCOPE)
endfunction()

function(flashinfer_configure_kernel target)
  file(GLOB_RECURSE fp8_headers "${fp8_root}/op_kernel/arch35/*.hpp" "${fp8_shared_headers}/*.hpp")
  fp8_object(fp8 float8_e4m3_t 1792 5120 bfloat16_t false mixed)
  fp8_object(fp8 float8_e4m3_t 1792 5120 bfloat16_t true direct)
  fp8_object(fp4 float4_e2m1x2_t 1792 5120 bfloat16_t false fp4_mixed)
  fp8_object(fp4 float4_e2m1x2_t 1792 5120 bfloat16_t true fp4_direct)
  set(objects "${mixed}" "${direct}" "${fp4_mixed}" "${fp4_direct}")
  add_custom_target(fp8_objects ALL DEPENDS ${objects})
  add_library(fp8_launch SHARED "${fp8_root}/op_host/direct.cpp")
  target_include_directories(fp8_launch PRIVATE "${fp8_root}/op_kernel/arch35" "${fp8_shared_headers}" "${ASCEND_CANN_PACKAGE_PATH}/include")
  target_compile_options(fp8_launch PRIVATE -O2)
  target_link_libraries(fp8_launch PRIVATE "${ASCEND_CANN_PACKAGE_PATH}/lib64/libascendcl.so")
  npu_op_package_add(${FI_PACKAGE_VENDOR} FILES ${objects} "$<TARGET_FILE:fp8_launch>" PACKAGE_PATH fp8_direct)

  flashinfer_kernel_compile_options(${target}
    -std=c++20
    --cce-auto-sync=off
    --cce-disable-vf-stack-reserved-ubuf
    -mllvm -enable-hiipu-vf-loop-unroll
    -mllvm -cce-aicore-dcpreload-args=false
    "-I${ASCEND_CANN_PACKAGE_PATH}/asc/include"
    "-I${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc/include/adv_api")
endfunction()
