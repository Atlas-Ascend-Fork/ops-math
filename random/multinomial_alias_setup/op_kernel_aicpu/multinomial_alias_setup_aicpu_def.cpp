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
class MultinomialAliasSetup : public OpDef {
public:
    explicit MultinomialAliasSetup(const char* name) : OpDef(name)
    {
        this->Input("probs").DataType({ge::DT_DOUBLE, ge::DT_FLOAT});
        this->Output("j").DataType({ge::DT_INT64});
        this->Output("q").DataType({ge::DT_DOUBLE, ge::DT_FLOAT});

        // Canndev source metadata: opsFlag=OPS_FLAG_CLOSE, subTypeOfInferShape=1, formatAgnostic=False,
        // which matches the ApplyMathAicpuDefaultCfg defaults, so no override is needed.
        ApplyMathAicpuDefaultCfg(*this);
    }
};

OP_ADD(MultinomialAliasSetup);
} // namespace ops
