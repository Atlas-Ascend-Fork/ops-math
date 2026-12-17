/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_add_lora.h"
#include "add_lora.h"
#include "op_api/aclnn_check.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"

using namespace op;

namespace {
static const std::initializer_list<op::DataType> ADD_LORA_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT16};

static bool CheckNotNull(const aclTensor* y, const aclTensor* x, const aclTensor* weightB, const aclTensor* indices,
                         const aclTensor* out)
{
    OP_CHECK_NULL(y, return false);
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(weightB, return false);
    OP_CHECK_NULL(indices, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

// weightA 可选，传入时须为 FLOAT16/ND
static bool CheckDtypeValid(const aclTensor* y, const aclTensor* x, const aclTensor* weightB, const aclTensor* indices,
                            const aclTensor* weightAOptional, const aclTensor* out)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(y, ADD_LORA_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(x, ADD_LORA_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(weightB, ADD_LORA_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_MATCH(indices, op::DataType::DT_INT32, return false);
    if (weightAOptional != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(weightAOptional, ADD_LORA_DTYPE_SUPPORT_LIST, return false);
    }
    OP_CHECK_DTYPE_NOT_MATCH(out, op::DataType::DT_FLOAT16, return false);
    return true;
}

// 算子定义只声明 ND；非 ND 仅告警不拦截，保持与旧版自动生成 L0 的行为兼容
static void CheckTensorFormat(const aclTensor* t)
{
    if (t->GetStorageFormat() != op::Format::FORMAT_ND) {
        OP_LOGW("Only support ND format for addLora operator, but got format [%d].",
                static_cast<int32_t>(t->GetStorageFormat()));
    }
}

static void CheckFormat(const aclTensor* y, const aclTensor* x, const aclTensor* weightB, const aclTensor* indices,
                        const aclTensor* weightAOptional, const aclTensor* out)
{
    CheckTensorFormat(y);
    CheckTensorFormat(x);
    CheckTensorFormat(weightB);
    CheckTensorFormat(indices);
    CheckTensorFormat(out);
    if (weightAOptional != nullptr) {
        CheckTensorFormat(weightAOptional);
    }
}

static aclnnStatus CheckParams(const aclTensor* y, const aclTensor* x, const aclTensor* weightB,
                               const aclTensor* indices, const aclTensor* weightAOptional, const aclTensor* out)
{
    CHECK_RET(CheckNotNull(y, x, weightB, indices, out), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(y, x, weightB, indices, weightAOptional, out), ACLNN_ERR_PARAM_INVALID);
    CheckFormat(y, x, weightB, indices, weightAOptional, out);
    return ACLNN_SUCCESS;
}
} // namespace

aclnnStatus aclnnAddLoraGetWorkspaceSize(const aclTensor* y, const aclTensor* x, const aclTensor* weightB,
                                         const aclTensor* indices, const aclTensor* weightAOptional, int64_t layerIdx,
                                         double scale, int64_t yOffset, int64_t ySliceSize, const aclTensor* out,
                                         uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnAddLora, DFX_IN(y, x, weightB, indices, weightAOptional, layerIdx, scale, yOffset, ySliceSize),
                   DFX_OUT(out));
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    // 固定写法，参数检查
    auto ret = CheckParams(y, x, weightB, indices, weightAOptional, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    // 加入任务队列：950 走 cannbotdsl，其余芯片走 AiCore kernel
    auto rc = l0op::AddLora(y, x, weightB, indices, weightAOptional, layerIdx, scale, yOffset, ySliceSize, out,
                            uniqueExecutor.get());
    CHECK_RET(rc == ACLNN_SUCCESS, rc);
    // 固定写法，获取workspace大小并交还executor
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAddLora(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnAddLora);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
