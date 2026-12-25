# Author-owned options; this file and local .cmake includes are hashed by the framework.

# The kernel needs the C interface of CANN 9.3. That build adds a link named liboptiling.so next to
# the tiling library, and the build output of the framework may not contain links. The link is
# therefore replaced by a copy of the library right after it has been created. The target that
# creates the link exists only with CANN 9.3 and is created at the end of the configuration, so
# the replacement is attached then.
function(flashinfer_replace_tiling_link)
  if(TARGET optiling_compat)
    # The commands run in the directory of the target, where the link and the library are built;
    # the link points to the location the library gets in the package
    add_custom_command(TARGET optiling_compat POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy libcust_opmaster_rt2.0.so liboptiling.so.copy
      COMMAND ${CMAKE_COMMAND} -E remove liboptiling.so
      COMMAND ${CMAKE_COMMAND} -E rename liboptiling.so.copy liboptiling.so
      COMMENT "Replacing the link liboptiling.so by a copy of the tiling library")
  endif()
endfunction()

function(flashinfer_configure_host target)
  target_compile_options(${target} PRIVATE -Wno-deprecated-declarations)
  if(NOT tiling_link_replacement_queued)
    set(tiling_link_replacement_queued ON PARENT_SCOPE)
    cmake_language(DEFER CALL flashinfer_replace_tiling_link)
  endif()
endfunction()

set(mhc_root "${CMAKE_CURRENT_LIST_DIR}")

# Append one device image to the package. Layout and store mode are compile-time constants.
function(mhc_fp4_image cores lane h row tokens fp8)
  set(entry "mhc_fp4_${cores}_${lane}_${h}_${row}")
  set(specialization)
  if(ARGC GREATER 6 AND ARGV6 MATCHES "^opt36(_graph)?$")
    string(APPEND entry "_opt36")
    list(APPEND specialization "-DFI_MHC_OPT36=1")
  endif()
  if(tokens)
    string(APPEND entry "_t${tokens}")
    list(APPEND specialization "-DFI_MHC_T=${tokens}")
  endif()
  if(ARGC GREATER 6 AND ARGV6 MATCHES "^(opt36_)?graph$")
    string(APPEND entry "_graph")
    list(APPEND specialization "-DDG_MHC_GRAPH_ARGS=1")
  endif()
  if(NOT fp8)
    string(APPEND entry "_no_fp8")
    list(APPEND specialization "-DFI_MHC_NO_FP8=1")
  endif()
  set(base "${CMAKE_CURRENT_BINARY_DIR}/${entry}")
  set(source "${mhc_root}/op_kernel/fp4_direct.cpp")
  add_custom_command(OUTPUT "${base}.o"
    COMMAND "${cann}/bin/bisheng" -O3 --npu-arch=dav-3510 --cce-aicore-only
      --cce-auto-sync=off -std=c++20 -mllvm -enable-hiipu-vf-loop-unroll
      -mllvm -cce-aicore-dcpreload-args=false --cce-disable-vf-stack-reserved-ubuf
      "-I${mhc_root}/op_kernel" "-I${cann}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc/include/adv_api"
      -x asc "-DFI_MHC_ENTRY=${entry}" "-DFI_MHC_CORES=${cores}" "-DFI_MHC_LANES=${lane}"
      "-DFI_MHC_H=${h}" "-DFI_MHC_ROW=${row}" ${specialization} "${source}" -o "${base}.rel.o"
    COMMAND "${cann}/bin/ld.lld" -m aicorelinux -Ttext 0 --no-mmap-output-file
      "${base}.rel.o" -o "${base}.o"
    DEPENDS "${source}" ${headers}
    BYPRODUCTS "${base}.rel.o" VERBATIM)
  set(objects ${objects} "${base}.o" PARENT_SCOPE)
endfunction()

function(mhc_fp4_images)
  set(cann "${ASCEND_CANN_PACKAGE_PATH}")
  file(GLOB_RECURSE headers "${mhc_root}/op_kernel/deep_gemm/*.hpp")
  set(objects "")
  foreach(cores 28 32 36)
    if(cores EQUAL 28)
      set(lanes 2 4 7)
    elseif(cores EQUAL 32)
      set(lanes 2 4 8)
    else()
      set(lanes 9)
    endif()
    foreach(lane IN LISTS lanes)
      foreach(h RANGE 2048 7168 512)
        math(EXPR remainder "${h} % 1024")
        if(lane EQUAL 8 AND remainder EQUAL 0)
          continue()
        endif()
        # Zero keeps the general image. T=16 and T=32 share one full M16 wave.
        set(plans 0)
        if(cores EQUAL 28 AND h EQUAL 5120)
          if(lane EQUAL 2)
            list(APPEND plans 1 32 64)
          elseif(lane EQUAL 7)
            list(APPEND plans 192)
          else()
            list(APPEND plans 128 256 384 512)
          endif()
        endif()
        # 32-core full waves share an image when their tiling agrees. The
        # 2048 plan also covers longer aligned streams with eight resident stages.
        if(cores EQUAL 32)
          if(h EQUAL 5120 AND lane EQUAL 2)
            list(APPEND plans 1 16 32 64 96)
          elseif(h EQUAL 5120 AND lane EQUAL 4)
            list(APPEND plans 128 192 256 384 512 1024 2048)
          elseif(h EQUAL 4608 AND lane EQUAL 8)
            list(APPEND plans 1024 1536 1792 2048)
          elseif(h EQUAL 7168 AND lane EQUAL 4)
            list(APPEND plans 1024)
          endif()
        endif()
        foreach(row 0 1)
          # The opt-in images coexist with the original generic 36-core entry.
          if(cores EQUAL 36 AND h EQUAL 5120)
            foreach(t 0 1 16 32 64 96 128 192 224 256 288 384 512 576 768 864 1024 1152)
              mhc_fp4_image(36 9 5120 ${row} ${t} 1 opt36)
              if(t AND t LESS_EQUAL 64)
                mhc_fp4_image(36 9 5120 ${row} ${t} 1 opt36_graph)
              endif()
            endforeach()
          elseif(cores EQUAL 36 AND h EQUAL 4608)
            mhc_fp4_image(36 9 4608 ${row} 0 1 opt36)
            mhc_fp4_image(36 9 4608 ${row} 1024 1 opt36)
          endif()
          # T=224 fills the same four-split wave as T=192. Specialize only the FP8 path.
          if(cores EQUAL 28 AND h EQUAL 5120 AND lane EQUAL 7)
            mhc_fp4_image(${cores} ${lane} ${h} ${row} 224 1)
          endif()
          foreach(tokens IN LISTS plans)
            mhc_fp4_image(${cores} ${lane} ${h} ${row} ${tokens} 1)
            if(cores EQUAL 32 AND h EQUAL 5120 AND lane EQUAL 2 AND tokens AND tokens LESS_EQUAL 64)
              mhc_fp4_image(${cores} ${lane} ${h} ${row} ${tokens} 1 graph)
            endif()
            if(cores EQUAL 28 AND h EQUAL 5120)
              mhc_fp4_image(${cores} ${lane} ${h} ${row} ${tokens} 0)
            endif()
          endforeach()
        endforeach()
      endforeach()
    endforeach()
  endforeach()
  add_custom_target(mhc_fp4_objects ALL DEPENDS ${objects})
  add_library(mhc_fp4_launch SHARED "${mhc_root}/op_host/fp4_direct.cpp")
  target_include_directories(mhc_fp4_launch PRIVATE "${mhc_root}/op_kernel" "${cann}/include")
  target_compile_features(mhc_fp4_launch PRIVATE cxx_std_17)
  target_link_libraries(mhc_fp4_launch PRIVATE "${cann}/lib64/libascendcl.so")
  npu_op_package_add(${FI_PACKAGE_VENDOR} FILES ${objects} "$<TARGET_FILE:mhc_fp4_launch>" PACKAGE_PATH mhc_fp4)
endfunction()

function(flashinfer_configure_kernel target)
  mhc_fp4_images()
  # The kernel of DeepGEMM orders its pipelines itself with explicit notifications, so the
  # compiler must not insert synchronization. The other options are the ones of the DeepGEMM
  # build of the kernel.
  flashinfer_kernel_compile_options(${target} -O3 --cce-auto-sync=off -std=c++20
    -mllvm -enable-hiipu-vf-loop-unroll -mllvm -cce-aicore-dcpreload-args=false
    --cce-disable-vf-stack-reserved-ubuf -Wno-deprecated-declarations)
endfunction()
