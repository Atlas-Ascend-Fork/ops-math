/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "triangular_solve.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(TriangularSolve);

static const aclTensor* TriangularSolveAiCPU(const aclTensor* self, const aclTensor* aMatrix, bool upper,
                                             bool transpose, aclTensor* solution, aclOpExecutor* executor)
{
    L0_DFX(TriangularSolveAiCPU, self, aMatrix, upper, transpose, solution);
    static internal::AicpuTaskSpace space("MatrixTriangularSolve", ge::DEPEND_IN_SHAPE, true);
    auto ret = ADD_TO_LAUNCHER_LIST_AICPU(TriangularSolve, OP_ATTR_NAMES({"lower", "adjoint"}), OP_INPUT(aMatrix, self),
                                          OP_OUTPUT(solution), OP_ATTR(!upper, transpose));
    CHECK_RET(ret == ACLNN_SUCCESS, nullptr);

    return solution;
}

const aclTensor* TriangularSolveAiCoreDirect(const aclTensor* self, const aclTensor* aMatrix, bool upper,
                                             bool transpose, bool unitriangular, aclTensor* solution,
                                             aclTensor* matrixCopy, aclOpExecutor* executor)
{
    L0_DFX(TriangularSolveAiCoreDirect, self, aMatrix, upper, transpose, unitriangular, solution);
    CHECK_RET(op::GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510, nullptr);
    // The 950 binary has a fixed argument list. A rank-one placeholder
    // keeps the tiling argument in its slot for solves without a matrix copy.
    if (matrixCopy == nullptr) {
        matrixCopy = executor->AllocTensor(op::Shape{1}, aMatrix->GetDataType(), op::Format::FORMAT_ND);
        CHECK_RET(matrixCopy != nullptr, nullptr);
    }
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(TriangularSolve, OP_INPUT(aMatrix, self), OP_OUTPUT(solution, matrixCopy),
                                           OP_ATTR(upper, transpose, unitriangular));
    CHECK_RET(ret == ACLNN_SUCCESS, nullptr);
    return solution;
}

const aclTensor* TriangularSolve(const aclTensor* self, const aclTensor* aMatrix, bool upper, bool transpose,
                                 const aclTensor* xOut, aclOpExecutor* executor)
{
    auto solution = executor->AllocTensor(xOut->GetViewShape(), self->GetDataType(), self->GetStorageFormat());
    CHECK_RET(solution != nullptr, nullptr);
    return TriangularSolveAiCPU(self, aMatrix, upper, transpose, solution, executor);
}
} // namespace l0op
