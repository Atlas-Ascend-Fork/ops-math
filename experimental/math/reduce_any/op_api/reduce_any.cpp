/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "reduce_any.h"
#include "reduce_any_shape.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "op_common/op_host/util/op_const_def.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;
namespace l0op {
OP_TYPE_REGISTER(ReduceAny);

const aclTensor* ReduceAny(const aclTensor* self, const aclIntArray* dim, bool keepDim, aclOpExecutor* executor)
{
    L0_DFX(ReduceAny, self, dim, keepDim);
    auto dims = executor->ConvertToTensor(dim, op::DataType::DT_INT64);
    OP_CHECK_NULL(dims, return nullptr);
    const aclTensor* out = nullptr;
    bool isSpecialPlatform = GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_2201;
    if (isSpecialPlatform &&
        (self->GetDataType() == op::DataType::DT_BF16 || self->GetDataType() == op::DataType::DT_FLOAT)) {
        out = executor->AllocTensor(self->GetViewShape(), op::DataType::DT_FLOAT);
    } else if (isSpecialPlatform && self->GetDataType() == op::DataType::DT_FLOAT16) {
        out = executor->AllocTensor(self->GetViewShape(), op::DataType::DT_FLOAT16);
    } else {
        out = executor->AllocTensor(self->GetViewShape(), op::DataType::DT_BOOL);
    }
    OP_CHECK_NULL(out, return nullptr);
    if (!NsReduceAny::InferOutputShape(self, dim, keepDim, out, [&]() {
            return INFER_SHAPE(ReduceAny, OP_INPUT(self, dims), OP_OUTPUT(out), OP_ATTR(keepDim));
        })) {
        return nullptr;
    }
    // Removing singleton axes preserves both order and values of a dense
    // boolean tensor. Only forward a complete allocation because a direct
    // view copy can lose the byte offset of a sliced input.
    if (GetCurrentPlatformInfo().GetCurNpuArch() == Ops::Base::DAV_3510 &&
        self->GetDataType() == op::DataType::DT_BOOL && IsReduceAnyDenseFormat(self->GetStorageFormat()) &&
        self->GetViewOffset() == 0 && self->GetStorageShape() == self->GetViewShape() &&
        self->GetViewShape().GetShapeSize() == out->GetViewShape().GetShapeSize() && op::IsContiguous(self) &&
        op::IsContiguous(out) && out->GetViewOffset() == 0 && out->GetStorageShape() == out->GetViewShape()) {
        return executor->CreateView(self, out->GetViewShape(), self->GetStorageShape(), out->GetViewStrides(),
                                    self->GetViewOffset());
    }
    auto retAicore = ADD_TO_LAUNCHER_LIST_AICORE(ReduceAny, op::AI_CORE, OP_INPUT(self, dims), OP_ATTR(keepDim),
                                                 OP_OUTPUT(out));
    OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(retAicore != ACLNN_SUCCESS, return nullptr,
                                         "ADD_TO_LAUNCHER_LIST_AICORE failed, ret=%d.",
                                         static_cast<int32_t>(retAicore));
    return out;
}
} // namespace l0op
