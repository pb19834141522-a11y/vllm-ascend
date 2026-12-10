/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#if __has_include("../../moe_gating_top_k_hash/op_kernel/moe_gating_top_k_hash_without_group.h")
#include "../../moe_gating_top_k_hash/op_kernel/moe_gating_top_k_hash_without_group.h"
#else
#include "../moe_gating_top_k_hash/moe_gating_top_k_hash_without_group.h"
#endif
#include "expert_skip_output.h"

using namespace AscendC;
using namespace MoeGatingTopKHash;

#define TILING_KEY_NO_HASH 1
#define TILING_KEY_I32_I64 3
#define TILING_KEY_I32_I32 4
#define TILING_KEY_I64_I64 5
#define TILING_KEY_I64_I32 6

namespace {
template <typename InputId, typename ExpertId>
__aicore__ inline void RunUngroupedGating(GM_ADDR x, GM_ADDR activeRows, GM_ADDR bias, GM_ADDR inputIds,
                                         GM_ADDR tid2eid, GM_ADDR biasVl, GM_ADDR y, GM_ADDR expertIdx,
                                         const MoeGatingTopKWithExpertSkippingTilingData *tilingData)
{
    TPipe pipe;
    MoeGatingTopKHashWithoutGroup<float, InputId, ExpertId, MoeGatingTopKWithExpertSkippingTilingData,
                                ExpertSkipOutput> op;
    op.Init(x, bias, inputIds, tid2eid, biasVl, nullptr, y, expertIdx, nullptr, nullptr, tilingData, &pipe, activeRows);
    op.Process();
}
} // namespace

extern "C" __global__ __aicore__ void moe_gating_top_k_with_expert_skipping(
    GM_ADDR x, GM_ADDR activeRows, GM_ADDR bias, GM_ADDR inputIds, GM_ADDR tid2eid, GM_ADDR biasVl, GM_ADDR y,
    GM_ADDR expertIdx, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (g_coreType == AIC) {
        return;
    }
    static_cast<void>(workspace);
    GET_TILING_DATA_WITH_STRUCT(MoeGatingTopKWithExpertSkippingTilingData, tilingData, tiling);
    if (TILING_KEY_IS(TILING_KEY_NO_HASH) || TILING_KEY_IS(TILING_KEY_I32_I32)) {
        RunUngroupedGating<int32_t, int32_t>(x, activeRows, bias, inputIds, tid2eid, biasVl, y, expertIdx, &tilingData);
    } else if (TILING_KEY_IS(TILING_KEY_I32_I64)) {
        RunUngroupedGating<int32_t, int64_t>(x, activeRows, bias, inputIds, tid2eid, biasVl, y, expertIdx, &tilingData);
    } else if (TILING_KEY_IS(TILING_KEY_I64_I64)) {
        RunUngroupedGating<int64_t, int64_t>(x, activeRows, bias, inputIds, tid2eid, biasVl, y, expertIdx, &tilingData);
    } else if (TILING_KEY_IS(TILING_KEY_I64_I32)) {
        RunUngroupedGating<int64_t, int32_t>(x, activeRows, bias, inputIds, tid2eid, biasVl, y, expertIdx, &tilingData);
    }
}
