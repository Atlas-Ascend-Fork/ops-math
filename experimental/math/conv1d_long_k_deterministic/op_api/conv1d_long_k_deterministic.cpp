/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "conv1d_long_k_deterministic.h"
#include "conversion/fill/op_api/fill.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(Conv1dLongKDeterministic);

static const aclTensor* Conv1dLongKDeterministicAiCore(const aclTensor* x, const aclTensor* weight,
                                                       const aclTensor* bias, int64_t pad, bool biasPresent,
                                                       const aclTensor* acc, aclOpExecutor* executor)
{
    L0_DFX(Conv1dLongKDeterministicAiCore, x, weight, bias, acc);
    // x/weight/bias are inputs, acc ([T, C_out] fp32) is the raw accumulator output.
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(Conv1dLongKDeterministic, OP_INPUT(x, weight, bias), OP_OUTPUT(acc),
                                           OP_ATTR(pad, biasPresent));
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Conv1dLongKDeterministic ADD_TO_LAUNCHER_LIST_AICORE failed."),
             return nullptr);
    return acc;
}

const aclTensor* Conv1dLongKDeterministic(const aclTensor* x, const aclTensor* weight, const aclTensor* bias,
                                          int64_t pad, bool biasPresent, aclOpExecutor* executor)
{
    // acc shape is [T, C_out]: T from x.dim0, C_out from weight.dim1. dtype is always fp32.
    const int64_t t = x->GetViewShape().GetDim(0);
    const int64_t cOut = weight->GetViewShape().GetDim(1);
    op::Shape accShape;
    accShape.AppendDim(t);
    accShape.AppendDim(cOut);

    // The kernel accumulates with atomic adds into acc (enAtomic=1), so acc MUST
    // start zeroed. Rows fully outside the padded window (e.g. pad == taps) are
    // never written by any tap and must read as 0. The executor memory pool does
    // not zero new allocations, so we explicitly fill acc with zeros first and
    // hand the zeroed tensor to the launcher as the kernel output.
    FVector<int64_t> dimsVec = {1};
    auto dimsTensor = executor->ConvertToTensor(dimsVec.data(), dimsVec.size(), op::DataType::DT_INT64);
    if (dimsTensor == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Conv1dLongKDeterministic alloc dims tensor failed.");
        return nullptr;
    }
    FVector<int64_t> accShapeVec = {t, cOut};
    auto accShapeArray = executor->AllocIntArray(accShapeVec.data(), accShapeVec.size());
    if (accShapeArray == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Conv1dLongKDeterministic alloc shape array failed.");
        return nullptr;
    }
    FVector<float> zeroVec = {0.0F};
    auto zeroTensor = executor->ConvertToTensor(zeroVec.data(), zeroVec.size(), op::DataType::DT_FLOAT);
    if (zeroTensor == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Conv1dLongKDeterministic alloc zero value tensor failed.");
        return nullptr;
    }
    auto acc = l0op::Fill(dimsTensor, zeroTensor, accShapeArray, executor);
    if (acc == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Conv1dLongKDeterministic zero-init output failed.");
        return nullptr;
    }
    return Conv1dLongKDeterministicAiCore(x, weight, bias, pad, biasPresent, acc, executor);
}

} // namespace l0op
