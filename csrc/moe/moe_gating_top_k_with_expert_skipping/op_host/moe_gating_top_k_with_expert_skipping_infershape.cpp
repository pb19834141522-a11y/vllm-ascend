/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

#include "register/op_impl_registry.h"

namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const auto *input = context->GetInputShape(0);
    const auto *attrs = context->GetAttrs();
    const auto *k = attrs == nullptr ? nullptr : attrs->GetInt(0);
    if (input == nullptr || input->GetDimNum() != 2 || k == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto *output = context->GetOutputShape(0);
    *output = *input;
    output->SetDim(1, *k);
    *context->GetOutputShape(1) = *output;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDtype(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MoeGatingTopKWithExpertSkipping).InferShape(InferShape).InferDataType(InferDtype);
} // namespace ops
