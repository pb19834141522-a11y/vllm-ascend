/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

#include <vector>

#include "register/op_def_registry.h"

namespace ops {
class MoeGatingTopKWithExpertSkipping : public OpDef {
public:
    explicit MoeGatingTopKWithExpertSkipping(const char *name) : OpDef(name)
    {
        // The four formats cover the two independently typed hash inputs.
        const std::vector<ge::Format> formats(4, ge::FORMAT_ND);
        const std::vector<ge::DataType> fp32(4, ge::DT_FLOAT);
        this->Input("x").ParamType(REQUIRED).DataType(fp32)
            .Format(formats).UnknownShapeFormat(formats).AutoContiguous();
        this->Input("active_rows").ParamType(REQUIRED).DataType({ge::DT_INT8, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8})
            .Format(formats).UnknownShapeFormat(formats).AutoContiguous();
        this->Input("bias").ParamType(OPTIONAL).DataType(fp32)
            .Format(formats).UnknownShapeFormat(formats).AutoContiguous();
        this->Input("input_ids").ParamType(OPTIONAL).DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT64, ge::DT_INT64})
            .Format(formats).UnknownShapeFormat(formats).AutoContiguous();
        this->Input("tid2eid").ParamType(OPTIONAL).DataType({ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, ge::DT_INT64})
            .Format(formats).UnknownShapeFormat(formats).AutoContiguous();
        this->Input("bias_vl").ParamType(OPTIONAL).DataType(fp32)
            .Format(formats).UnknownShapeFormat(formats).AutoContiguous();
        this->Output("y").ParamType(REQUIRED).DataType(fp32).Format(formats).UnknownShapeFormat(formats);
        this->Output("expert_idx").ParamType(REQUIRED).DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format(formats).UnknownShapeFormat(formats);

        this->Attr("k").Int();
        this->Attr("threshold").Float();
        this->Attr("padding_id").Int();
        this->Attr("norm_type").Int();
        this->Attr("routed_scaling_factor").AttrType(OPTIONAL).Float(1.0f);
        this->Attr("eps").AttrType(OPTIONAL).Float(1e-20f);
        this->Attr("image_sentinel_lo").AttrType(OPTIONAL).Int(129257);
        this->Attr("image_sentinel_count").AttrType(OPTIONAL).Int(5);
        this->AICore().AddConfig("ascend910_93");
    }
};

OP_ADD(MoeGatingTopKWithExpertSkipping);
} // namespace ops
