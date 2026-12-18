/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file confusion_matrix_def.cpp
 * \brief confusion_matrix def
 */

#include "register/op_def_registry.h"
#include "op_common/op_host/util/op_arch_helper.h"

namespace ops {

// 对齐 A2：labels/predictions/weights 各自接受 5 种 dtype，校验层不要求 labels 与 predictions 同型
// （与 A2 proto / TBE params_check 一致）；binary 清单与 A2 ops-info ini 相同为 25 组
// （labels==predictions 同型 × weights==output 同型，5×5），异型组合构图合法但无预编译 binary。
static const std::vector<ge::DataType> labelsDtypes = {
    ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT,
    ge::DT_FLOAT,   ge::DT_FLOAT,   ge::DT_FLOAT,   ge::DT_INT32,   ge::DT_INT32,   ge::DT_INT32, ge::DT_INT32,
    ge::DT_INT32,   ge::DT_INT8,    ge::DT_INT8,    ge::DT_INT8,    ge::DT_INT8,    ge::DT_INT8,  ge::DT_UINT8,
    ge::DT_UINT8,   ge::DT_UINT8,   ge::DT_UINT8,   ge::DT_UINT8,
};

static const std::vector<ge::DataType> predictionsDtypes = {
    ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT,
    ge::DT_FLOAT,   ge::DT_FLOAT,   ge::DT_FLOAT,   ge::DT_INT32,   ge::DT_INT32,   ge::DT_INT32, ge::DT_INT32,
    ge::DT_INT32,   ge::DT_INT8,    ge::DT_INT8,    ge::DT_INT8,    ge::DT_INT8,    ge::DT_INT8,  ge::DT_UINT8,
    ge::DT_UINT8,   ge::DT_UINT8,   ge::DT_UINT8,   ge::DT_UINT8,
};

static const std::vector<ge::DataType> weightsOutputDtypes = {
    ge::DT_FLOAT16, ge::DT_FLOAT,   ge::DT_INT32, ge::DT_INT8,    ge::DT_UINT8, ge::DT_FLOAT16, ge::DT_FLOAT,
    ge::DT_INT32,   ge::DT_INT8,    ge::DT_UINT8, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32,   ge::DT_INT8,
    ge::DT_UINT8,   ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32,   ge::DT_INT8,  ge::DT_UINT8,   ge::DT_FLOAT16,
    ge::DT_FLOAT,   ge::DT_INT32,   ge::DT_INT8,  ge::DT_UINT8,
};

static const std::vector<ge::Format> kFormats = {
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
};

class ConfusionMatrix : public OpDef {
public:
    explicit ConfusionMatrix(const char* name) : OpDef(name)
    {
        this->Input("labels").ParamType(REQUIRED).DataType(labelsDtypes).Format(kFormats).UnknownShapeFormat(kFormats);
        this->Input("predictions")
            .ParamType(REQUIRED)
            .DataType(predictionsDtypes)
            .Format(kFormats)
            .UnknownShapeFormat(kFormats);
        this->Input("weights")
            .ParamType(OPTIONAL)
            .DataType(weightsOutputDtypes)
            .Format(kFormats)
            .UnknownShapeFormat(kFormats);
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType(weightsOutputDtypes)
            .Format(kFormats)
            .UnknownShapeFormat(kFormats);
        this->Attr("num_classes").AttrType(REQUIRED).Int();
        this->Attr("dtype").AttrType(REQUIRED).String("float32");
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_3510, aicoreConfig);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9201, aicoreConfig);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9202, aicoreConfig);
    }
};
OP_ADD(ConfusionMatrix);
} // namespace ops
