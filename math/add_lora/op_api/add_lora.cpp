/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "add_lora.h"
#include "op_api/aclnn_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
// CANNBOTDSL_ACLNN 由 cannbotdsl_add_modules 定义
#if defined(CANNBOTDSL_ACLNN)
#include "runtime.h"
#endif

using namespace op;

namespace l0op {
#if defined(CANNBOTDSL_ACLNN)
OP_TYPE_REGISTER_CANNBOTDSL(AddLora);
#else
OP_TYPE_REGISTER(AddLora);
#endif

// 950 的实现在 cannbotdsl，其余芯片走 AiCore kernel
aclnnStatus AddLora(const aclTensor* y, const aclTensor* x, const aclTensor* weightB, const aclTensor* indices,
                    const aclTensor* weightAOptional, int64_t layerIdx, double scale, int64_t yOffset,
                    int64_t ySliceSize, const aclTensor* out, aclOpExecutor* executor)
{
    L0_DFX(AddLora, y, x, weightB, indices, weightAOptional, out);
#if defined(CANNBOTDSL_ACLNN)
    // 由 DSL host 包的 DirectInvoke 回调处理，IsRegBase 覆盖 950 系列
    if (IsRegBase()) {
        return ADD_TO_LAUNCHER_LIST_CANNBOTDSL(AddLora, OP_INPUT(y, x, weightB, indices, weightAOptional),
                                               OP_OUTPUT(out), OP_ATTR(layerIdx, scale, yOffset, ySliceSize));
    }
#endif
    // 算子定义中 scale 为 Float 属性，接口传入的是 double
    const auto scaleF = static_cast<float>(scale);
    return ADD_TO_LAUNCHER_LIST_AICORE(AddLora, OP_INPUT(y, x, weightB, indices, weightAOptional),
                                       OP_ATTR(layerIdx, scaleF, yOffset, ySliceSize), OP_OUTPUT(out));
}
} // namespace l0op
