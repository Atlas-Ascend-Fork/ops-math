/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "log/log.h"
#include "axpy_v2.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "op_api/aclnn_check.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(AxpyV2);

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_INT32, DataType::DT_FLOAT16, DataType::DT_BF16,
    DataType::DT_UINT8, DataType::DT_INT8,  DataType::DT_INT64,   DataType::DT_BOOL,
};
static const std::initializer_list<op::DataType> ASCEND910B_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_INT32, DataType::DT_FLOAT16, DataType::DT_BF16};
// 根据芯片类型、dtype判断算子是否支持走aicore
static bool IsAiCoreSupport(const aclTensor* self)
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (IsRegBase(curArch)) {
        return CheckType(self->GetDataType(), AICORE_DTYPE_SUPPORT_LIST);
    } else if (curArch == Ops::Base::DAV_2201) {
        return CheckType(self->GetDataType(), ASCEND910B_DTYPE_SUPPORT_LIST);
    }
    return false;
}

static inline bool CheckNotNull(const aclTensor* self, const aclTensor* other, const aclTensor* alpha,
                                aclOpExecutor* executor)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(other, return false);
    OP_CHECK_NULL(alpha, return false);
    OP_CHECK_NULL(executor, return false);
    return true;
}

// AICORE算子kernel
static const aclTensor* AxpyV2AiCore(const aclTensor* self, const aclTensor* other, const aclTensor* alpha,
                                     const aclTensor* out, aclOpExecutor* executor)
{
    L0_DFX(AxpyV2AiCore, self, other, alpha, out);
    OP_CHECK_NULL(out, return nullptr);
    if (!(self->GetDataType() == other->GetDataType() && self->GetDataType() == alpha->GetDataType() &&
          self->GetDataType() == out->GetDataType())) {
        std::string dtypeMsg = std::string(op::ToString(self->GetDataType()).GetString()) + ", " +
                               op::ToString(other->GetDataType()).GetString() + ", " +
                               op::ToString(alpha->GetDataType()).GetString() + " and " +
                               op::ToString(out->GetDataType()).GetString();
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON("AxpyV2", "self, other, alpha and out", dtypeMsg.c_str(),
                                               "The dtypes of self, other, alpha and out must be the same");
        return nullptr;
    }
    // 使用框架宏ADD_TO_KERNEL_OBJ_LIST，将AxpyV2算子加入任务队列
    // op::OP_TYPE_AxpyV2是算子的OpType，self、other、 alpha是算子的输入，out是算子的输出
    ADD_TO_LAUNCHER_LIST_AICORE(AxpyV2, OP_INPUT(self, other, alpha), OP_OUTPUT(out));
    return out;
}

const aclTensor* AxpyV2(const aclTensor* self, const aclTensor* other, const aclTensor* alpha, aclOpExecutor* executor)
{
    // 检查输入参数
    CHECK_RET(CheckNotNull(self, other, alpha, executor), nullptr);
    L0_DFX(AxpyV2, self, other, alpha);
    auto out = executor->AllocTensor(self->GetDataType(), op::Format::FORMAT_ND, op::Format::FORMAT_ND);
    auto ret = INFER_SHAPE(AxpyV2, OP_INPUT(self, other, alpha), OP_OUTPUT(out), OP_EMPTY_ARG);
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(ret, "InferShape failed, ret=%d, self=%s, other=%s, alpha=%s.",
                               static_cast<int32_t>(ret), op::ToString(self->GetViewShape()).GetString(),
                               op::ToString(other->GetViewShape()).GetString(),
                               op::ToString(alpha->GetViewShape()).GetString());
        return nullptr;
    }
    if (!IsAiCoreSupport(self)) {
        OP_LOGE_FOR_INVALID_DTYPE("AxpyV2", "self", op::ToString(self->GetDataType()).GetString(),
                                  op::ToString(AICORE_DTYPE_SUPPORT_LIST).GetString());
        return nullptr;
    }

    return AxpyV2AiCore(self, other, alpha, out, executor);
}
} // namespace l0op
