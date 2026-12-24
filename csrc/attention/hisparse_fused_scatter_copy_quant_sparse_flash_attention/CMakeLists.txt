# SPDX-License-Identifier: Apache-2.0
# The standalone ACLNN tree also scans every attention subdirectory.
if(NOT TARGET vllm_ascend_C)
  return()
endif()

# Build the dav-3510 kernel together with the plugin. No separate op package.
find_program(HISPARSE_BISHENG NAMES bisheng HINTS "${ASCEND_HOME_PATH}/compiler/ccec_compiler/bin" REQUIRED)
set(src "${CMAKE_CURRENT_SOURCE_DIR}")
set(obj "${CMAKE_CURRENT_BINARY_DIR}/copy_sfa.o")
set(lib "${CMAKE_CURRENT_BINARY_DIR}/libhisparse_copy_sfa.so")
file(GLOB headers CONFIGURE_DEPENDS "${src}/*.h" "${src}/pipeline/*.h")
add_custom_command(
  OUTPUT "${lib}"
  BYPRODUCTS "${obj}"
  COMMAND "${HISPARSE_BISHENG}" -fPIC --npu-arch=dav-3510 -O3 -std=c++17 -x asc
          -c "${src}/kernel.asc" -o "${obj}"
  COMMAND "${HISPARSE_BISHENG}" -shared -fPIC --npu-arch=dav-3510 -o "${lib}" "${obj}"
          -lm "-Wl,-soname,libhisparse_copy_sfa.so" "-Wl,--version-script=${src}/exports.map"
  DEPENDS "${src}/kernel.asc" "${src}/exports.map" ${headers}
  VERBATIM)
add_custom_target(hisparse_copy_sfa_kernel DEPENDS "${lib}")
add_library(hisparse_copy_sfa SHARED IMPORTED)
set_target_properties(hisparse_copy_sfa PROPERTIES IMPORTED_LOCATION "${lib}")
add_dependencies(vllm_ascend_C hisparse_copy_sfa_kernel)
target_sources(vllm_ascend_C PRIVATE "${src}/torch_adapter.cpp")
target_link_libraries(vllm_ascend_C PRIVATE hisparse_copy_sfa)
set_property(TARGET vllm_ascend_C APPEND PROPERTY INSTALL_RPATH "$ORIGIN")
install(FILES "${lib}" DESTINATION "${VLLM_ASCEND_INSTALL_PATH}")
