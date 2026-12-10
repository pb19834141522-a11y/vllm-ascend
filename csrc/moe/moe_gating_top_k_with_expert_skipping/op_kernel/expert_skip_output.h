/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MOE_GATING_TOP_K_EXPERT_SKIP_OUTPUT_H
#define MOE_GATING_TOP_K_EXPERT_SKIP_OUTPUT_H

#include "kernel_operator.h"

namespace MoeGatingTopKHash {
using namespace AscendC;

class ExpertSkipOutput {
public:
    static constexpr bool ENABLED = true;

    template <typename TilingData>
    __aicore__ inline void Init(GM_ADDR activeRows, const TilingData *tilingData)
    {
        activeRows_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(activeRows));
        threshold_ = tilingData->expertSkipMassThreshold;
        paddingId_ = static_cast<int32_t>(tilingData->expertSkipPaddingId);
    }

    __aicore__ inline void Apply(LocalTensor<float> weights, LocalTensor<int32_t> expertIds, int64_t row, int64_t k)
    {
        if (activeRows_.GetValue(row) == 0) {
            return;
        }
        if (k == SQRTSOFTPLUS_K) {
            SkipExpertsByMass<SQRTSOFTPLUS_K>(weights, expertIds);
        } else {
            SkipExpertsByMass<SIGMOID_K>(weights, expertIds);
        }
    }

private:
    static constexpr int32_t SQRTSOFTPLUS_K = 6;
    static constexpr int32_t SIGMOID_K = 8;
    GlobalTensor<int8_t> activeRows_;
    float threshold_;
    int32_t paddingId_;

    template <HardEvent event>
    __aicore__ inline void WaitFor()
    {
        event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
        SetFlag<event>(eventId);
        WaitFlag<event>(eventId);
    }

    template <int32_t K>
    __aicore__ inline void SkipExpertsByMass(LocalTensor<float> weights, LocalTensor<int32_t> expertIds)
    {
        WaitFor<HardEvent::V_S>();
        float scores[K];
        int32_t slots[K];
        for (int32_t i = 0; i < K; ++i) {
            scores[i] = weights.GetValue(i);
            slots[i] = i;
        }
        // Use the same FP32 addition order as the expert-skip reference policy.
        const float firstFour = (scores[0] + scores[1]) + (scores[2] + scores[3]);
        float total;
        if constexpr (K == SQRTSOFTPLUS_K) {
            total = firstFour + (scores[4] + scores[5]);
        } else {
            total = firstFour + ((scores[4] + scores[5]) + (scores[6] + scores[7]));
        }
        if (!(total > 0.0f)) {
            return;
        }
        constexpr float minNormal = 0x1p-126f;
        const float denominator = total < minNormal ? minNormal : total;
        for (int32_t i = 0; i < K; ++i) {
            scores[i] /= denominator;
        }

        // Stable ascending order lets us remove the lowest-mass prefix in original slots.
        for (int32_t i = 1; i < K; ++i) {
            const float score = scores[i];
            const int32_t slot = slots[i];
            int32_t j = i;
            while (j > 0 && scores[j - 1] > score) {
                scores[j] = scores[j - 1];
                slots[j] = slots[j - 1];
                --j;
            }
            scores[j] = score;
            slots[j] = slot;
        }
        int32_t skipCount = 0;
        if constexpr (K == SQRTSOFTPLUS_K) {
            float cumulative = scores[0];
            skipCount = cumulative <= threshold_;
            for (int32_t i = 1; i < K; ++i) {
                cumulative += scores[i];
                skipCount += cumulative <= threshold_;
            }
        } else {
            // The wide Triton path computes a doubling-stride FP32 prefix scan.
            for (int32_t stride = 1; stride < K; stride *= 2) {
                for (int32_t i = K - 1; i >= stride; --i) {
                    scores[i] += scores[i - stride];
                }
            }
            for (int32_t i = 0; i < K; ++i) {
                skipCount += scores[i] <= threshold_;
            }
        }
        if (skipCount == K) {
            --skipCount;
        }
        if (skipCount == 0) {
            return;
        }
        for (int32_t i = 0; i < skipCount; ++i) {
            weights.SetValue(slots[i], 0.0f);
            expertIds.SetValue(slots[i], paddingId_);
        }
        WaitFor<HardEvent::S_MTE3>();
    }
};
} // namespace MoeGatingTopKHash
#endif // MOE_GATING_TOP_K_EXPERT_SKIP_OUTPUT_H
