/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_hans_decode.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/format_utils.h"
#include "opdev/framework_op.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(HansDecode);
} // namespace l0op

extern "C" aclnnStatus aclnnHansDecodeGetWorkspaceSize(const aclTensor* mantissa, const aclTensor* fixed,
                                                       const aclTensor* var, const aclTensor* pdf, bool reshuff,
                                                       const aclTensor* out, uint64_t* workspaceSize,
                                                       aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnHansDecode, DFX_IN(mantissa, fixed, var, pdf, reshuff), DFX_OUT(out));
    CHECK_RET(mantissa != nullptr && fixed != nullptr && var != nullptr && pdf != nullptr && out != nullptr &&
                  workspaceSize != nullptr && executor != nullptr,
              ACLNN_ERR_PARAM_NULLPTR);
    const auto dtype = out->GetDataType();
    const std::initializer_list<DataType> supportList = {DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16};
    OP_CHECK_DTYPE_NOT_SUPPORT(out, supportList, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(mantissa, dtype, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(fixed, dtype, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(var, dtype, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(pdf, DataType::DT_INT32, return ACLNN_ERR_PARAM_INVALID);
    for (const auto tensor : {mantissa, fixed, var, pdf, out}) {
        CHECK_RET(!IsPrivateFormat(tensor->GetStorageFormat()), ACLNN_ERR_PARAM_INVALID);
    }

    auto uniqueExecutor = CREATE_EXECUTOR();
    auto opExecutor = uniqueExecutor.get();
    CHECK_RET(opExecutor != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto mantissaContiguous = l0op::Contiguous(mantissa, opExecutor);
    auto fixedContiguous = l0op::Contiguous(fixed, opExecutor);
    auto varContiguous = l0op::Contiguous(var, opExecutor);
    auto pdfContiguous = l0op::Contiguous(pdf, opExecutor);
    CHECK_RET(mantissaContiguous != nullptr && fixedContiguous != nullptr && varContiguous != nullptr &&
                  pdfContiguous != nullptr,
              ACLNN_ERR_INNER_NULLPTR);
    auto result = out;
    // Tiling must see the logical output size, not the backing storage of a slice.
    if (!IsContiguous(out) || out->GetViewOffset() != 0 || out->GetStorageShape() != out->GetViewShape()) {
        result = opExecutor->AllocTensor(out->GetViewShape(), out->GetDataType());
        CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    auto args = GetOpArgContext(OP_INPUT(mantissaContiguous, fixedContiguous, varContiguous, pdfContiguous),
                                OP_OUTPUT(result), OP_ATTR(reshuff));
    const auto status = CreatAiCoreKernelLauncher("HansDecode", l0op::HansDecodeOpTypeId(), opExecutor, args);
    // The AI Core launcher reports tiling failures as INNER; retain the generated API's error code.
    CHECK_RET(status != ACLNN_ERR_INNER, ACLNN_ERR_INNER_TILING_ERROR);
    CHECK_RET(status == ACLNN_SUCCESS, status);
    if (result != out && !out->IsEmpty()) {
        if (IsContiguous(out)) {
            // An explicit copy prevents workspace aliasing to an unaligned slice.
            const auto view = opExecutor->CreateView(out, out->GetViewShape(), out->GetViewOffset());
            CHECK_RET(view != nullptr && CopyNpuToNpu(result, view, opExecutor) == ACLNN_SUCCESS,
                      ACLNN_ERR_INNER_NULLPTR);
        } else {
            CHECK_RET(l0op::ViewCopy(result, out, opExecutor) != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
    }
    *workspaceSize = opExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnHansDecode(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                       aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnHansDecode);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
