# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Licensed under the CANN Open Software License Agreement Version 2.0.
if(BUILD_OPEN_PROJECT)
    set(moe_gating_top_k_with_expert_skipping_depends moe/moe_gating_top_k_hash CACHE INTERNAL
        "Shared A3 routing kernel sources")
    target_sources(op_host_aclnn PRIVATE moe_gating_top_k_with_expert_skipping_def.cpp)
    add_ops_compile_options(
        OP_NAME MoeGatingTopKWithExpertSkipping
        OPTIONS --cce-auto-sync=off
                -Wno-deprecated-declarations
                -mllvm -cce-aicore-hoist-movemask=false
                --op_relocatable_kernel_binary=true
    )
endif()

if(NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE moe_gating_top_k_with_expert_skipping ACLNNTYPE aclnn)
endif()
