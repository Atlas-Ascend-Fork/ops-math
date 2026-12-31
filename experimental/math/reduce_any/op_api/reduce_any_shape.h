/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef REDUCE_ANY_SHAPE_H
#define REDUCE_ANY_SHAPE_H

#include "opdev/common_types.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

namespace NsReduceAny {
static inline op::Shape ExpectedOutputShape(const op::Shape& input, const aclIntArray* dim, bool keepDim)
{
    op::Shape expected;
    const int64_t rank = input.GetDimNum();
    for (int64_t axis = 0; axis < rank; ++axis) {
        bool reduced = dim->Size() == 0;
        for (size_t i = 0; !reduced && i < dim->Size(); ++i) {
            reduced = (*dim)[i] == axis || (*dim)[i] == axis - rank;
        }
        if (!reduced || keepDim) {
            expected.AppendDim(reduced ? 1 : input.GetDim(axis));
        }
    }
    return expected;
}

static inline bool CheckDim(const aclTensor* self, const aclIntArray* dim)
{
    auto inputShape = self->GetViewShape();
    int64_t inputDimNum = inputShape.GetDimNum();
    // Scalars accept dimension 0 or -1.
    if (inputDimNum == 0) {
        inputDimNum = 1;
    }
    for (size_t idx = 0; idx < dim->Size(); idx++) {
        if ((*dim)[idx] < -inputDimNum || (*dim)[idx] >= inputDimNum) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "dim[%zu]=%ld is out of range [%ld, %ld].", idx, (*dim)[idx], -inputDimNum,
                    inputDimNum - 1);
            return false;
        }
    }

    return true;
}

template <typename Infer>
static inline bool InferOutputShape(const aclTensor* self, const aclIntArray* dim, bool keepDim, const aclTensor* out,
                                    Infer infer)
{
    // A scalar already has its final shape when keepDim is set.
    if (self->GetViewShape().GetDimNum() == 0 && keepDim) {
        return true;
    }
    const auto ret = infer();
    if (ret == ACLNN_SUCCESS) {
        return true;
    }
    const auto& inputShape = self->GetViewShape();
    const int64_t rank = inputShape.GetDimNum() == 0 ? 1 : inputShape.GetDimNum();
    const auto expected = ExpectedOutputShape(inputShape, dim, keepDim);
    OP_LOGE_WITHOUT_REPORT(ret,
                           "InferShape failed, ret=%d, input=%s, keepDim=%d, "
                           "output=%s, expected=%s, valid axes=[%ld, %ld].",
                           static_cast<int32_t>(ret), op::ToString(inputShape).GetString(), static_cast<int>(keepDim),
                           op::ToString(out->GetViewShape()).GetString(), op::ToString(expected).GetString(), -rank,
                           rank - 1);
    return false;
}
} // namespace NsReduceAny

#endif
