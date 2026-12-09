/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_conv1d_long_k_deterministic.h"
#include "conv1d_long_k_deterministic.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static constexpr int64_t kRank2 = 2;
static constexpr int64_t kRank1 = 1;

static bool CheckParams(const aclTensor* x, const aclTensor* weight, const aclTensor* bias, int64_t pad,
                        const aclTensor* acc)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(weight, return false);
    OP_CHECK_NULL(bias, return false);
    OP_CHECK_NULL(acc, return false);

    OP_CHECK(
        x->GetDataType() == DataType::DT_FLOAT16,
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x dtype must be FLOAT16, got %s", op::ToString(x->GetDataType()).GetString()),
        return false);
    OP_CHECK(weight->GetDataType() == DataType::DT_FLOAT16,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "weight dtype must be FLOAT16, got %s",
                     op::ToString(weight->GetDataType()).GetString()),
             return false);
    OP_CHECK(bias->GetDataType() == DataType::DT_FLOAT,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "bias dtype must be FLOAT, got %s",
                     op::ToString(bias->GetDataType()).GetString()),
             return false);
    OP_CHECK(acc->GetDataType() == DataType::DT_FLOAT,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "acc dtype must be FLOAT, got %s",
                     op::ToString(acc->GetDataType()).GetString()),
             return false);

    OP_CHECK(x->GetViewShape().GetDimNum() == kRank2,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x must be 2-D, got rank %zu", x->GetViewShape().GetDimNum()),
             return false);
    OP_CHECK(weight->GetViewShape().GetDimNum() == kRank2,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "weight must be 2-D, got rank %zu", weight->GetViewShape().GetDimNum()),
             return false);
    OP_CHECK(bias->GetViewShape().GetDimNum() == kRank1,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "bias must be 1-D, got rank %zu", bias->GetViewShape().GetDimNum()),
             return false);

    const int64_t t = x->GetViewShape().GetDim(0);
    const int64_t cIn = x->GetViewShape().GetDim(1);
    const int64_t wRows = weight->GetViewShape().GetDim(0);
    const int64_t cOut = weight->GetViewShape().GetDim(1);
    OP_CHECK(cIn > 0 && cOut > 0, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "C_in and C_out must be > 0"), return false);
    OP_CHECK(wRows % cIn == 0,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "weight rows (%ld) must be a multiple of C_in (%ld)", wRows, cIn),
             return false);
    const int64_t taps = wRows / cIn;
    OP_CHECK(pad >= 0 && pad <= taps,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "pad (%ld) must be in [0, taps(%ld)]", pad, taps), return false);

    OP_CHECK(bias->GetViewShape().GetDim(0) == cOut,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "bias length (%ld) must equal C_out (%ld)",
                     bias->GetViewShape().GetDim(0), cOut),
             return false);

    const op::Shape& accShape = acc->GetViewShape();
    OP_CHECK(accShape.GetDimNum() == kRank2,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "acc must be 2-D, got rank %zu", accShape.GetDimNum()), return false);
    OP_CHECK(accShape.GetDim(0) == t && accShape.GetDim(1) == cOut,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "acc shape must be [%ld, %ld], got [%ld, %ld]", t, cOut,
                     accShape.GetDim(0), accShape.GetDim(1)),
             return false);
    return true;
}

aclnnStatus aclnnConv1dLongKDeterministicGetWorkspaceSize(const aclTensor* x, const aclTensor* weight,
                                                          const aclTensor* bias, int64_t pad, bool biasPresent,
                                                          aclTensor* acc, uint64_t* workspaceSize,
                                                          aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnConv1dLongKDeterministic, DFX_IN(x, weight, bias, pad, biasPresent), DFX_OUT(acc));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    CHECK_RET(CheckParams(x, weight, bias, pad, acc), ACLNN_ERR_PARAM_INVALID);

    // A non-empty acc with an empty input is not a well-defined case (taps == 0
    // can only happen with wRows == 0 while T > 0): reject instead of returning
    // success over an unwritten output.
    const int64_t wRows = weight->GetViewShape().GetDim(0);
    const int64_t cIn = x->GetViewShape().GetDim(1);
    const int64_t taps = wRows / cIn;
    OP_CHECK(!(x->IsEmpty() || weight->IsEmpty()) || acc->IsEmpty(),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "empty x/weight with non-empty acc is not supported (taps=%ld)", taps),
             return ACLNN_ERR_PARAM_INVALID);

    if (acc->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto wContiguous = l0op::Contiguous(weight, uniqueExecutor.get());
    CHECK_RET(wContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto bContiguous = l0op::Contiguous(bias, uniqueExecutor.get());
    CHECK_RET(bContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // fp32 deterministic accumulator, shape [T, C_out].
    auto accResult = l0op::Conv1dLongKDeterministic(xContiguous, wContiguous, bContiguous, pad, biasPresent,
                                                    uniqueExecutor.get());
    CHECK_RET(accResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(accResult, acc, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnConv1dLongKDeterministic(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                          const aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnConv1dLongKDeterministic);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
