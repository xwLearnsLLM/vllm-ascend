# SPDX-License-Identifier: Apache-2.0
if (BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG AND NOT BUILD_OPS_RTY_KERNEL)
    if (NOT (UT_TEST_ALL OR OP_KERNEL_AICPU_UT))
        set(CMAKE_CXX_COMPILER ${ASCEND_DIR}/toolkit/toolchain/hcc/bin/aarch64-target-linux-gnu-g++)
    endif()
    add_aicpu_cust_kernel_modules(hisparse_prepare_plan
        "${CMAKE_CURRENT_SOURCE_DIR}/hisparse_prepare_plan_aicpu.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/hisparse_prepare_plan_aicpu.json")
    if (NOT (UT_TEST_ALL OR OP_KERNEL_AICPU_UT))
        # The helper also sets the cross compiler as a launcher. Here it is
        # already the actual compiler, so do not pass its executable as input.
        set_property(TARGET hisparse_prepare_plan_obj PROPERTY CXX_COMPILER_LAUNCHER "")
        # In a multi-SoC package the shared AICPU kernel accepts either
        # history width. Keep the NEON fill exclusive to A3-only builds.
        if ("ascend910_93" IN_LIST hisparse_socs)
            target_compile_definitions(hisparse_prepare_plan_obj PRIVATE VLLM_HISPARSE_PREPARE_A3=1)
        endif()
        if (hisparse_socs STREQUAL "ascend910_93")
            target_compile_definitions(hisparse_prepare_plan_obj PRIVATE VLLM_HISPARSE_PREPARE_NEON=1)
        endif()
    endif()
endif()
