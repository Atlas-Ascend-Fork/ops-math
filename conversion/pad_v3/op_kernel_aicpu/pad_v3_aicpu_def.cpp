/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_def_registry.h"
#include "../../../common/inc/aicpu/aicpu_op_def.h"

namespace ops {
class PadV3 : public OpDef {
public:
    explicit PadV3(const char* name) : OpDef(name)
    {
        const std::vector<ge::DataType> types = {ge::DT_BOOL,   ge::DT_BF16,      ge::DT_UINT8,     ge::DT_UINT16,
                                                 ge::DT_UINT32, ge::DT_UINT64,    ge::DT_INT8,      ge::DT_INT16,
                                                 ge::DT_INT32,  ge::DT_INT64,     ge::DT_FLOAT16,   ge::DT_FLOAT,
                                                 ge::DT_DOUBLE, ge::DT_COMPLEX64, ge::DT_COMPLEX128};
        this->Input("x").DataType(types);
        this->Input("paddings").DataType({ge::DT_INT32, ge::DT_INT64});
        this->Input("constant_values").ParamType(OPTIONAL).DataType(types);
        this->Output("y").DataType(types);
        this->Attr("mode").AttrType(OPTIONAL).String("constant");
        this->Attr("paddings_contiguous").AttrType(OPTIONAL).Bool(true);
        ApplyMathAicpuDefaultCfg(*this);
    }
};
OP_ADD(PadV3);
} // namespace ops
