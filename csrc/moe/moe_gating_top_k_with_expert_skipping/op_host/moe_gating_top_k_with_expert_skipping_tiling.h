/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

#ifndef MOE_GATING_TOP_K_WITH_EXPERT_SKIPPING_TILING_H
#define MOE_GATING_TOP_K_WITH_EXPERT_SKIPPING_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MoeGatingTopKWithExpertSkippingTilingData)
TILING_DATA_FIELD_DEF(int64_t, needCoreNum);
TILING_DATA_FIELD_DEF(int64_t, perCoreRowCount);
TILING_DATA_FIELD_DEF(int64_t, lastCoreRowCount);
TILING_DATA_FIELD_DEF(int64_t, expertCount);
TILING_DATA_FIELD_DEF(int64_t, k);
TILING_DATA_FIELD_DEF(int64_t, addBias);
TILING_DATA_FIELD_DEF(int64_t, hashFlag);
TILING_DATA_FIELD_DEF(int64_t, normType);
TILING_DATA_FIELD_DEF(int64_t, expertSkipPaddingId);
TILING_DATA_FIELD_DEF(float, routedScalingFactor);
TILING_DATA_FIELD_DEF(float, eps);
TILING_DATA_FIELD_DEF(float, expertSkipMassThreshold);
TILING_DATA_FIELD_DEF(int64_t, addBiasVl);
TILING_DATA_FIELD_DEF(int64_t, imageSentinelLo);
TILING_DATA_FIELD_DEF(int64_t, imageSentinelCount);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MoeGatingTopKWithExpertSkipping, MoeGatingTopKWithExpertSkippingTilingData)
} // namespace optiling

#endif // MOE_GATING_TOP_K_WITH_EXPERT_SKIPPING_TILING_H
