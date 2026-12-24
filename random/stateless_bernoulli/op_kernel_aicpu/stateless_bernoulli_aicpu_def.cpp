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
class StatelessBernoulli : public OpDef {
public:
    explicit StatelessBernoulli(const char* name) : OpDef(name)
    {
        this->Input("shape").DataType({ge::DT_INT32, ge::DT_INT64});
        this->Input("prob").DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_DOUBLE, ge::DT_BF16});
        this->Input("seed").DataType({ge::DT_INT64});
        this->Input("offset").DataType({ge::DT_INT64});
        this->Output("y").DataType({ge::DT_INT8, ge::DT_UINT8, ge::DT_INT16, ge::DT_UINT16, ge::DT_INT32, ge::DT_UINT32,
                                    ge::DT_INT64, ge::DT_UINT64, ge::DT_BOOL, ge::DT_FLOAT16, ge::DT_FLOAT,
                                    ge::DT_DOUBLE, ge::DT_BF16});

        ApplyMathAicpuDefaultCfg(*this);
        // Canndev source metadata: opsFlag=OPS_FLAG_CLOSE and formatAgnostic=False match the shared defaults;
        // subTypeOfInferShape=2 differs from the shared default 1 and must be overridden explicitly.
        this->AICPU().ExtendCfgInfo(OP_INFO_SUB_TYPE_OF_INFERSHAPE.c_str(), DEFAULT_SUB_TYPE_OF_INFERSHAPE_2.c_str());
    }
};

OP_ADD(StatelessBernoulli);
} // namespace ops
