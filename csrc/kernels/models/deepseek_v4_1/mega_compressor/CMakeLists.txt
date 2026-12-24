cmake_minimum_required(VERSION 3.16)
set(mega_compressor_api "${CMAKE_CURRENT_LIST_DIR}/op_host/op_api/aclnn_mega_compressor.cpp")

if(FI_RECIPE_FILE)
  # Only the OpDef and tiling source belongs in AI Core code generation.
  list(REMOVE_ITEM FI_HOST_SOURCES "${mega_compressor_api}")
  function(flashinfer_configure_host target)
    if(NOT target STREQUAL "cust_opapi" OR NOT FI_PACKAGE_OP_TYPE STREQUAL "FiMegaCompressor")
      return()
    endif()
    # Keep the generated ABI header and typed adapter. The handwritten entry
    # preserves the backing storage extent of strided cache views.
    set_source_files_properties("${ASCEND_AUTOGEN_PATH}/aclnn_fi_mega_compressor.cpp"
                                PROPERTIES HEADER_FILE_ONLY TRUE)
    target_sources(${target} PRIVATE "${mega_compressor_api}")
    target_include_directories(${target} PRIVATE "${ASCEND_CANN_PACKAGE_PATH}/include/aclnn")
    target_compile_definitions(${target} PRIVATE FUNC_VISIBILITY)
    target_link_libraries(${target} PRIVATE opapi nnopbase)
  endfunction()
  return()
endif()

project(flashinfer_mega_compressor LANGUAGES CXX)
include(GNUInstallDirs)

# The host wrapper submits FiMegaCompressor from the matching AOT package.
set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN toolkit root")
find_path(CANN_INCLUDE_DIR aclnn/aclnn_base.h HINTS "${ASCEND_HOME_PATH}/include"
          NO_DEFAULT_PATH)
find_library(CANN_NNOPBASE nnopbase HINTS "${ASCEND_HOME_PATH}/lib64" NO_DEFAULT_PATH)
find_library(CANN_OPAPI opapi HINTS "${ASCEND_HOME_PATH}/lib64" NO_DEFAULT_PATH)
if(NOT CANN_INCLUDE_DIR OR NOT CANN_NNOPBASE OR NOT CANN_OPAPI)
  message(FATAL_ERROR "Source the CANN toolkit environment before building MegaCompressor")
endif()

add_library(flashinfer_mega_compressor SHARED "${mega_compressor_api}")
target_compile_features(flashinfer_mega_compressor PRIVATE cxx_std_17)
target_compile_definitions(flashinfer_mega_compressor PRIVATE _GLIBCXX_USE_CXX11_ABI=0 FUNC_VISIBILITY)
target_compile_options(flashinfer_mega_compressor PRIVATE -fvisibility=hidden)
target_include_directories(flashinfer_mega_compressor PRIVATE
                           "${CANN_INCLUDE_DIR}" "${CANN_INCLUDE_DIR}/aclnn")
target_link_libraries(flashinfer_mega_compressor PRIVATE "${CANN_NNOPBASE}" "${CANN_OPAPI}")
target_link_options(flashinfer_mega_compressor PRIVATE -Wl,-z,defs)
install(TARGETS flashinfer_mega_compressor LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(FILES op_host/op_api/aclnn_mega_compressor.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/flashinfer")
