/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file select_v2.cpp
 * \brief select_v2 def
 */

#include "op_common/op_host/util/op_arch_helper.h"
#include <cstdint>
#include "register/op_def_registry.h"

namespace ops {
// condition dtype/format lists must stay equal length (one entry per then-dtype slot, GE checks alignment)
static const std::vector<ge::DataType> conditionType = {ge::DT_BOOL, ge::DT_BOOL, ge::DT_BOOL, ge::DT_BOOL, ge::DT_BOOL,
                                                        ge::DT_BOOL, ge::DT_BOOL, ge::DT_BOOL, ge::DT_BOOL};

// float8 entries are carried by every RegBase binary json; the aclnn whitelist and the kernel dag are
// arch-level, so all RegBase SoCs share the same fp8 path
static const std::vector<ge::DataType> dataType = {ge::DT_BF16,  ge::DT_FLOAT16,       ge::DT_FLOAT,
                                                   ge::DT_INT32, ge::DT_INT8,          ge::DT_UINT8,
                                                   ge::DT_INT64, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2};

static const std::vector<ge::Format> baseFormat = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                                   ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                                   ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

class SelectV2 : public OpDef {
public:
    explicit SelectV2(const char* name) : OpDef(name)
    {
        this->Input("condition")
            .ParamType(REQUIRED)
            .DataType(conditionType)
            .Format(baseFormat)
            .UnknownShapeFormat(baseFormat);

        this->Input("then").ParamType(REQUIRED).DataType(dataType).Format(baseFormat).UnknownShapeFormat(baseFormat);

        this->Input("else").ParamType(REQUIRED).DataType(dataType).Format(baseFormat).UnknownShapeFormat(baseFormat);

        this->Output("result").ParamType(REQUIRED).DataType(dataType).Format(baseFormat).UnknownShapeFormat(baseFormat);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "select_v2_apt");
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_3510, aicoreConfig);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9201, aicoreConfig);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9202, aicoreConfig);
    }
};

OP_ADD(SelectV2);
} // namespace ops
