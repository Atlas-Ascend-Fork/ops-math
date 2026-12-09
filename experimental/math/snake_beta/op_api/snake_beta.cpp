/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "snake_beta.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(SnakeBeta);

static const aclTensor* SnakeBetaAiCore(const aclTensor* x, const aclTensor* alpha, const aclTensor* invBeta,
                                        const aclTensor* y, aclOpExecutor* executor)
{
    L0_DFX(SnakeBetaAiCore, x, alpha, invBeta, y);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(SnakeBeta, OP_INPUT(x, alpha, invBeta), OP_OUTPUT(y));
    OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "SnakeBeta ADD_TO_LAUNCHER_LIST_AICORE failed."),
             return nullptr);
    return y;
}

const aclTensor* SnakeBeta(const aclTensor* x, const aclTensor* alpha, const aclTensor* invBeta,
                           aclOpExecutor* executor)
{
    // y has the same [B, C, T] shape as x and the same dtype (fp16).
    const aclTensor* y = executor->AllocTensor(x->GetViewShape(), x->GetDataType());
    if (y == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "SnakeBeta alloc output failed.");
        return nullptr;
    }
    return SnakeBetaAiCore(x, alpha, invBeta, y, executor);
}

} // namespace l0op
