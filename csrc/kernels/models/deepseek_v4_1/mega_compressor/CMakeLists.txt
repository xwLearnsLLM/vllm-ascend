cmake_minimum_required(VERSION 3.16)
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

add_library(flashinfer_mega_compressor SHARED aclnn_mega_compressor.cpp)
target_compile_features(flashinfer_mega_compressor PRIVATE cxx_std_17)
target_compile_definitions(flashinfer_mega_compressor PRIVATE _GLIBCXX_USE_CXX11_ABI=0 FUNC_VISIBILITY)
target_compile_options(flashinfer_mega_compressor PRIVATE -fvisibility=hidden)
target_include_directories(flashinfer_mega_compressor PRIVATE
                           "${CANN_INCLUDE_DIR}" "${CANN_INCLUDE_DIR}/aclnn")
target_link_libraries(flashinfer_mega_compressor PRIVATE "${CANN_NNOPBASE}" "${CANN_OPAPI}")
target_link_options(flashinfer_mega_compressor PRIVATE -Wl,-z,defs)
install(TARGETS flashinfer_mega_compressor LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(FILES aclnn_mega_compressor.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/flashinfer")
