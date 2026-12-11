/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_hans_encode.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/op_def.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/format_utils.h"
#include "opdev/framework_op.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(HansEncode);
} // namespace l0op

extern "C" aclnnStatus aclnnHansEncodeGetWorkspaceSize(const aclTensor* inputTensor, aclTensor* pdfRef, bool statistic,
                                                       bool reshuff, const aclTensor* mantissaOut,
                                                       const aclTensor* fixedOut, const aclTensor* varOut,
                                                       uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnHansEncode, DFX_IN(inputTensor, pdfRef, statistic, reshuff),
                   DFX_OUT(pdfRef, mantissaOut, fixedOut, varOut));
    CHECK_RET(inputTensor != nullptr && pdfRef != nullptr && mantissaOut != nullptr && fixedOut != nullptr &&
                  varOut != nullptr && workspaceSize != nullptr && executor != nullptr,
              ACLNN_ERR_PARAM_NULLPTR);
    const auto dtype = inputTensor->GetDataType();
    const std::initializer_list<DataType> supportList = {DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16};
    OP_CHECK_DTYPE_NOT_SUPPORT(inputTensor, supportList, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(pdfRef, DataType::DT_INT32, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(mantissaOut, dtype, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(fixedOut, dtype, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(varOut, dtype, return ACLNN_ERR_PARAM_INVALID);
    for (const auto tensor : {inputTensor, static_cast<const aclTensor*>(pdfRef), mantissaOut, fixedOut, varOut}) {
        CHECK_RET(!IsPrivateFormat(tensor->GetStorageFormat()), ACLNN_ERR_PARAM_INVALID);
    }

    auto uniqueExecutor = CREATE_EXECUTOR();
    auto opExecutor = uniqueExecutor.get();
    CHECK_RET(opExecutor != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto input = l0op::Contiguous(inputTensor, opExecutor);
    auto pdf = l0op::Contiguous(pdfRef, opExecutor);
    CHECK_RET(input != nullptr && pdf != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* outputs[] = {mantissaOut, fixedOut, varOut, pdfRef};
    const aclTensor* results[] = {mantissaOut, fixedOut, varOut, pdf};
    for (size_t i = 0; i < 3; ++i) {
        const auto out = outputs[i];
        // Tiling must see the logical capacity, not the backing storage of a slice.
        if (!IsContiguous(out) || out->GetViewOffset() != 0 || out->GetStorageShape() != out->GetViewShape()) {
            results[i] = opExecutor->AllocTensor(out->GetViewShape(), out->GetDataType());
            CHECK_RET(results[i] != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
    }

    auto args = GetOpArgContext(OP_INPUT(input, pdf), OP_OUTPUT(pdf, results[0], results[1], results[2]),
                                OP_ATTR(statistic, reshuff));
    const auto status = CreatAiCoreKernelLauncher("HansEncode", l0op::HansEncodeOpTypeId(), opExecutor, args);
    // The AI Core launcher reports tiling failures as INNER; retain the generated API's error code.
    CHECK_RET(status != ACLNN_ERR_INNER, ACLNN_ERR_INNER_TILING_ERROR);
    CHECK_RET(status == ACLNN_SUCCESS, status);
    for (size_t i = 0; i < (statistic ? 4U : 3U); ++i) {
        const auto out = outputs[i];
        if (results[i] == out || out->IsEmpty()) {
            continue;
        }
        if (IsContiguous(out)) {
            // An explicit copy prevents workspace aliasing to an unaligned slice.
            const auto view = opExecutor->CreateView(out, out->GetViewShape(), out->GetViewOffset());
            CHECK_RET(view != nullptr && CopyNpuToNpu(results[i], view, opExecutor) == ACLNN_SUCCESS,
                      ACLNN_ERR_INNER_NULLPTR);
        } else {
            CHECK_RET(l0op::ViewCopy(results[i], out, opExecutor) != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
    }
    *workspaceSize = opExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnHansEncode(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                       aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnHansEncode);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
