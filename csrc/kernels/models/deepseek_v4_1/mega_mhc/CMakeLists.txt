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

function(flashinfer_configure_kernel target)
  # The kernel of DeepGEMM orders its pipelines itself with explicit notifications, so the
  # compiler must not insert synchronization. The other options are the ones of the DeepGEMM
  # build of the kernel.
  flashinfer_kernel_compile_options(${target} -O3 --cce-auto-sync=off -std=c++20
    -mllvm -enable-hiipu-vf-loop-unroll -mllvm -cce-aicore-dcpreload-args=false
    --cce-disable-vf-stack-reserved-ubuf -Wno-deprecated-declarations)
endfunction()
