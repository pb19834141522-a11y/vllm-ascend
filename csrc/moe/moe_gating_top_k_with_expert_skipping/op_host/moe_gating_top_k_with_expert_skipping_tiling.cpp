/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

#include "moe_gating_top_k_with_expert_skipping_tiling.h"

#include <cmath>
#include <limits>

#include "exe_graph/runtime/tiling_context.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
constexpr int X = 0;
constexpr int ACTIVE_ROWS = 1;
constexpr int BIAS = 2;
constexpr int INPUT_IDS = 3;
constexpr int HASH_TABLE = 4;
constexpr int VISION_BIAS = 5;
constexpr int K = 0;
constexpr int THRESHOLD = 1;
constexpr int PADDING_ID = 2;
constexpr int NORM_TYPE = 3;
constexpr int ROUTED_SCALING_FACTOR = 4;
constexpr int EPS = 5;
constexpr int IMAGE_SENTINEL_LO = 6;
constexpr int IMAGE_SENTINEL_COUNT = 7;
constexpr int64_t MAX_EXPERTS = 2048;
constexpr int64_t NORM_SIGMOID = 1;
constexpr int64_t NORM_SQRTSOFTPLUS = 2;

uint64_t HashTilingKey(ge::DataType idsType, ge::DataType tableType)
{
    if (idsType == ge::DT_INT32 && tableType == ge::DT_INT64) {
        return 3;
    }
    if (idsType == ge::DT_INT32 && tableType == ge::DT_INT32) {
        return 4;
    }
    if (idsType == ge::DT_INT64 && tableType == ge::DT_INT64) {
        return 5;
    }
    if (idsType == ge::DT_INT64 && tableType == ge::DT_INT32) {
        return 6;
    }
    return 0;
}

ge::graphStatus Tiling(gert::TilingContext *context)
{
    const auto *x = context->GetInputShape(X);
    const auto *mask = context->GetInputShape(ACTIVE_ROWS);
    const auto *attrs = context->GetAttrs();
    auto *platformInfo = context->GetPlatformInfo();
    if (x == nullptr || mask == nullptr || attrs == nullptr || platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto &xShape = x->GetStorageShape();
    const auto &maskShape = mask->GetStorageShape();
    if (xShape.GetDimNum() != 2 || maskShape.GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }

    const int64_t rows = xShape.GetDim(0);
    const int64_t expertCount = xShape.GetDim(1);
    const auto *k = attrs->GetInt(K);
    const auto *threshold = attrs->GetFloat(THRESHOLD);
    const auto *paddingId = attrs->GetInt(PADDING_ID);
    const auto *normType = attrs->GetInt(NORM_TYPE);
    const auto *scaling = attrs->GetFloat(ROUTED_SCALING_FACTOR);
    const auto *eps = attrs->GetFloat(EPS);
    const auto *sentinelLo = attrs->GetInt(IMAGE_SENTINEL_LO);
    const auto *sentinelCount = attrs->GetInt(IMAGE_SENTINEL_COUNT);
    if (k == nullptr || threshold == nullptr || paddingId == nullptr || normType == nullptr ||
        scaling == nullptr || eps == nullptr || sentinelLo == nullptr || sentinelCount == nullptr ||
        rows <= 0 || maskShape.GetDim(0) != rows ||
        expertCount < *k || expertCount > MAX_EXPERTS || !std::isfinite(*threshold) || *threshold < 0.0f ||
        (*paddingId != -1 && *paddingId != expertCount) || !std::isfinite(*scaling) || *scaling <= 0.0f ||
        !std::isfinite(*eps) || *eps <= 0.0f ||
        !((*normType == NORM_SQRTSOFTPLUS && *k == 6) || (*normType == NORM_SIGMOID && *k == 8))) {
        return ge::GRAPH_FAILED;
    }

    const auto *bias = context->GetOptionalInputShape(BIAS);
    const auto *ids = context->GetOptionalInputShape(INPUT_IDS);
    const auto *table = context->GetOptionalInputShape(HASH_TABLE);
    const auto *visionBias = context->GetOptionalInputShape(VISION_BIAS);
    const auto validBias = [expertCount](const gert::StorageShape *shape) {
        return shape == nullptr || (shape->GetStorageShape().GetDimNum() == 1 &&
                                    shape->GetStorageShape().GetDim(0) == expertCount);
    };
    if (!validBias(bias) || !validBias(visionBias) ||
        ((ids != nullptr) != (table != nullptr || visionBias != nullptr))) {
        return ge::GRAPH_FAILED;
    }
    uint64_t key = 1;
    if (ids != nullptr) {
        const auto &idsShape = ids->GetStorageShape();
        if (*normType != NORM_SQRTSOFTPLUS || idsShape.GetDimNum() != 1 || idsShape.GetDim(0) != rows) {
            return ge::GRAPH_FAILED;
        }
        const auto *idsDesc = context->GetOptionalInputDesc(INPUT_IDS);
        if (idsDesc == nullptr) {
            return ge::GRAPH_FAILED;
        }
        const auto idsType = idsDesc->GetDataType();
        const int64_t maxId = idsType == ge::DT_INT32 ?
            std::numeric_limits<int32_t>::max() : std::numeric_limits<int64_t>::max();
        if (visionBias != nullptr &&
            (*sentinelLo < 0 || *sentinelCount <= 0 || *sentinelLo > maxId - *sentinelCount)) {
            return ge::GRAPH_FAILED;
        }
        auto tableType = ge::DT_INT32;
        if (table != nullptr) {
            const auto &shape = table->GetStorageShape();
            const auto *desc = context->GetOptionalInputDesc(HASH_TABLE);
            if (shape.GetDimNum() != 2 || shape.GetDim(0) <= 0 || shape.GetDim(1) != *k || desc == nullptr) {
                return ge::GRAPH_FAILED;
            }
            tableType = desc->GetDataType();
        }
        key = HashTilingKey(idsType, tableType);
        if (key == 0) {
            return ge::GRAPH_FAILED;
        }
    }

    const int64_t cores = platform_ascendc::PlatformAscendC(platformInfo).GetCoreNumAiv();
    if (cores <= 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t perCore = (rows - 1) / cores + 1;
    const int64_t usedCores = (rows - 1) / perCore + 1;
    MoeGatingTopKWithExpertSkippingTilingData tiling;
    tiling.set_needCoreNum(usedCores);
    tiling.set_perCoreRowCount(perCore);
    tiling.set_lastCoreRowCount(rows - (usedCores - 1) * perCore);
    tiling.set_expertCount(expertCount);
    tiling.set_k(*k);
    tiling.set_addBias(bias != nullptr);
    tiling.set_hashFlag(table != nullptr);
    tiling.set_normType(*normType);
    tiling.set_expertSkipPaddingId(*paddingId);
    tiling.set_routedScalingFactor(*scaling);
    tiling.set_eps(*eps);
    tiling.set_expertSkipMassThreshold(*threshold);
    tiling.set_addBiasVl(visionBias != nullptr);
    tiling.set_imageSentinelLo(*sentinelLo);
    tiling.set_imageSentinelCount(*sentinelCount);
    context->SetTilingKey(key);
    context->SetBlockDim(usedCores);
    context->GetWorkspaceSizes(1)[0] = 0;
    auto *raw = context->GetRawTilingData();
    tiling.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

struct CompileInfo {};
ge::graphStatus ParseTiling(gert::TilingParseContext *)
{
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_OPTILING(MoeGatingTopKWithExpertSkipping).Tiling(Tiling).TilingParse<CompileInfo>(ParseTiling);
} // namespace optiling
