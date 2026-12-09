/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_snake_beta.h"
#include "snake_beta.h"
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

static constexpr int64_t kXRank = 3;
static constexpr int64_t kCoefRank = 1;

// Returns ACLNN_ERR_PARAM_NULLPTR for a null tensor and ACLNN_ERR_PARAM_INVALID for every other
// rejection: the two are distinct codes in the aclnn contract (161001 vs 161002), as documented in
// docs/aclnnSnakeBeta.md, so a bool return conflating them would be wrong.
// op_host/snake_beta_def.cpp registers the kernel only for ascend910b and ascend910_93, and both
// report NpuArch::DAV_2201 (NpuArch=2201 in their platform_config .ini). The def also sets
// NeedCheckSupportFlag(false), so without this guard a call on any other arch would fail deep inside
// kernel launch with an opaque error; reject it up front instead.
static aclnnStatus CheckPlatform()
{
    const NpuArch curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    OP_CHECK(curArch == NpuArch::DAV_2201,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "aclnnSnakeBeta only supports ascend910b/ascend910_93 (NpuArch=DAV_2201=2201), got NpuArch=%d",
                     static_cast<int32_t>(curArch)),
             return ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* alpha, const aclTensor* invBeta, const aclTensor* y)
{
    const aclnnStatus platRet = CheckPlatform();
    CHECK_RET(platRet == ACLNN_SUCCESS, platRet);

    OP_CHECK_NULL(x, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(alpha, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(invBeta, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(y, return ACLNN_ERR_PARAM_NULLPTR);

    OP_CHECK(
        x->GetDataType() == DataType::DT_FLOAT16,
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x dtype must be FLOAT16, got %s", op::ToString(x->GetDataType()).GetString()),
        return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(alpha->GetDataType() == DataType::DT_FLOAT,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "alpha dtype must be FLOAT, got %s",
                     op::ToString(alpha->GetDataType()).GetString()),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(invBeta->GetDataType() == DataType::DT_FLOAT,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "invBeta dtype must be FLOAT, got %s",
                     op::ToString(invBeta->GetDataType()).GetString()),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(
        y->GetDataType() == DataType::DT_FLOAT16,
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "y dtype must be FLOAT16, got %s", op::ToString(y->GetDataType()).GetString()),
        return ACLNN_ERR_PARAM_INVALID);

    OP_CHECK(x->GetViewShape().GetDimNum() == kXRank,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x must be 3-D [B,C,T], got rank %zu", x->GetViewShape().GetDimNum()),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(alpha->GetViewShape().GetDimNum() == kCoefRank,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "alpha must be 1-D, got rank %zu", alpha->GetViewShape().GetDimNum()),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(invBeta->GetViewShape().GetDimNum() == kCoefRank,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "invBeta must be 1-D, got rank %zu", invBeta->GetViewShape().GetDimNum()),
             return ACLNN_ERR_PARAM_INVALID);

    const int64_t c = x->GetViewShape().GetDim(1);
    OP_CHECK(
        alpha->GetViewShape().GetDim(0) == c,
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "alpha length (%ld) must equal C (%ld)", alpha->GetViewShape().GetDim(0), c),
        return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(invBeta->GetViewShape().GetDim(0) == c,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "invBeta length (%ld) must equal C (%ld)",
                     invBeta->GetViewShape().GetDim(0), c),
             return ACLNN_ERR_PARAM_INVALID);

    // y must match x exactly ([B, C, T]).
    const op::Shape& yShape = y->GetViewShape();
    OP_CHECK(yShape.GetDimNum() == kXRank,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "y rank must be 3, got %zu", yShape.GetDimNum()),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(yShape.GetDim(0) == x->GetViewShape().GetDim(0) && yShape.GetDim(1) == c &&
                 yShape.GetDim(2) == x->GetViewShape().GetDim(2),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "y shape must equal x shape [B,C,T]"), return ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnSnakeBetaGetWorkspaceSize(const aclTensor* x, const aclTensor* alpha, const aclTensor* invBeta,
                                           aclTensor* y, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnSnakeBeta, DFX_IN(x, alpha, invBeta), DFX_OUT(y));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // Propagate the exact status from CheckParams so a null tensor surfaces as
    // ACLNN_ERR_PARAM_NULLPTR (161001) and only the value checks as ACLNN_ERR_PARAM_INVALID (161002).
    const aclnnStatus paramRet = CheckParams(x, alpha, invBeta, y);
    CHECK_RET(paramRet == ACLNN_SUCCESS, paramRet);

    // An empty x with a non-empty y would return success without writing any output element, so it
    // is rejected instead of silently succeeding (161002).
    OP_CHECK(!x->IsEmpty() || y->IsEmpty(),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "empty x with non-empty y is not supported"),
             return ACLNN_ERR_PARAM_INVALID);

    if (x->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto alphaContiguous = l0op::Contiguous(alpha, uniqueExecutor.get());
    CHECK_RET(alphaContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto invBetaContiguous = l0op::Contiguous(invBeta, uniqueExecutor.get());
    CHECK_RET(invBetaContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto yResult = l0op::SnakeBeta(xContiguous, alphaContiguous, invBetaContiguous, uniqueExecutor.get());
    CHECK_RET(yResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(yResult, y, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnSnakeBeta(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, const aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnSnakeBeta);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
