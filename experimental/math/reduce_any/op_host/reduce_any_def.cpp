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
 * \file reduce_any_def.cpp
 * \brief aicore info for reduce any op
 */
#include "register/op_def_registry.h"

namespace ops {
static const std::vector<ge::DataType> INPUT_DATA_TYPES = {ge::DT_BOOL, ge::DT_BOOL, ge::DT_FLOAT, ge::DT_FLOAT};

static const std::vector<ge::DataType> OUTPUT_DATA_TYPES = {ge::DT_BOOL, ge::DT_BOOL, ge::DT_BOOL, ge::DT_BOOL};

static const std::vector<ge::Format> FORMATS = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

static const std::vector<ge::DataType> AXES_DATA_TYPES = {ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, ge::DT_INT64};

class ReduceAny : public OpDef {
public:
    explicit ReduceAny(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType(INPUT_DATA_TYPES).Format(FORMATS);

        this->Input("axes").ParamType(REQUIRED).ValueDepend(OPTIONAL).DataType(AXES_DATA_TYPES).Format(FORMATS);

        this->Output("y").ParamType(REQUIRED).DataType(OUTPUT_DATA_TYPES).Format(FORMATS);

        this->Attr("keep_dims").AttrType(OPTIONAL).Bool(false);

        auto config950 = GetAICoreConfig();
        constexpr size_t ascend950DtypeCount = 6;
        const std::vector<ge::Format> format950(ascend950DtypeCount, ge::FORMAT_ND);
        config950.Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BOOL, ge::DT_BOOL, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_BF16})
            .Format(format950);
        config950.Input("axes")
            .ParamType(REQUIRED)
            .ValueDepend(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, ge::DT_INT64})
            .Format(format950);
        config950.Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BOOL, ge::DT_BOOL, ge::DT_BOOL, ge::DT_BOOL, ge::DT_BOOL, ge::DT_BOOL})
            .Format(format950);
        this->AICore().AddConfig("ascend950", config950);
    }

private:
    static OpAICoreConfig GetAICoreConfig()
    {
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicRankSupportFlag(true).DynamicShapeSupportFlag(true);
        return config;
    }
};

OP_ADD(ReduceAny);
} // namespace ops
