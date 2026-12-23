# SPDX-License-Identifier: Apache-2.0
if (NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()
add_op_to_compiled_list()
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE hisparse_quant_lightning_indexer_hit_def.cpp)
endif()
add_ops_compile_options(
        OP_NAME HisparseQuantLightningIndexerHit
        OPTIONS -I${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel --cce-auto-sync=off
                -Wno-deprecated-declarations
                -Werror
                -mllvm -cce-vf-remove-membar=false
                -mllvm -cce-aicore-hoist-movemask=false
                --op_relocatable_kernel_binary=true
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE hisparse_quant_lightning_indexer_hit ACLNNTYPE aclnn)
endif()
