/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <initializer_list>
#include <string>
#include "aclnn_triangular_solve.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "conversion/broadcast_to/op_api/broadcast_to.h"
#include "aclnn_kernels/contiguous.h"
#include "log/log.h"
#include "triangular_solve.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

static const std::initializer_list<op::DataType> ASCEND950_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_DOUBLE, op::DataType::DT_COMPLEX64, op::DataType::DT_COMPLEX128,
    op::DataType::DT_BF16};

static constexpr int64_t MATRIX_RANK = 2;
static constexpr int64_t MAX_RANK = 8;
static constexpr int64_t MAX_PANEL_ORDER = 512;
static constexpr int64_t MAX_PANEL_WIDTH = INT32_MAX / static_cast<int64_t>(sizeof(float));

static bool IsAscend950()
{
    const auto& platform = op::GetCurrentPlatformInfo();
    return platform.GetCurNpuArch() == NpuArch::DAV_3510;
}

static bool CanWriteDirectly(const aclTensor* out, const aclTensor* self, const aclTensor* aMatrix)
{
    if (out == nullptr || out == self || out == aMatrix || !op::IsContiguous(out) || out->GetViewOffset() != 0) {
        return false;
    }
    const auto format = out->GetStorageFormat();
    return format == op::Format::FORMAT_ND ||
           (IsAscend950() && (format == op::Format::FORMAT_NCL || format == op::Format::FORMAT_NCHW ||
                              format == op::Format::FORMAT_NHWC || format == op::Format::FORMAT_NCDHW ||
                              format == op::Format::FORMAT_NDHWC));
}

static void PrepareDirectOutput(aclTensor* out)
{
    auto shape = out->GetViewShape();
    out->SetStorageShape(shape);
    out->SetOriginalShape(shape);
}

inline static bool CheckNotNull(const aclTensor* self, const aclTensor* aMatrix, const aclTensor* xOut)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(aMatrix, return false);
    OP_CHECK_NULL(xOut, return false);
    return true;
}

inline static bool CheckDtypeValid(const aclTensor* self, const aclTensor* aMatrix, const aclTensor* xOut,
                                   const aclTensor* mOut)
{
    if (!IsAscend950()) {
        const auto arch = op::GetCurrentPlatformInfo().GetCurNpuArch();
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "aclnnTriangularSolve requires NpuArch::DAV_3510 (Ascend 950 series), got arch=%d.",
                static_cast<int32_t>(arch));
        return false;
    }
    const auto& supportList = ASCEND950_DTYPE_SUPPORT_LIST;
    OP_CHECK_DTYPE_NOT_SUPPORT(self, supportList, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(aMatrix, supportList, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(xOut, supportList, return false);

    OP_CHECK_DTYPE_NOT_SAME(self, aMatrix, return false);
    OP_CHECK_DTYPE_NOT_SAME(self, xOut, return false);
    if (mOut != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(mOut, supportList, return false);
        OP_CHECK_DTYPE_NOT_SAME(self, mOut, return false);
    }

    return true;
}

static bool CheckShape(const aclTensor* self, const aclTensor* aMatrix, const aclTensor* xOut, const aclTensor* mOut)
{
    OP_CHECK_MIN_DIM(self, MATRIX_RANK, return false);
    OP_CHECK_MIN_DIM(aMatrix, MATRIX_RANK, return false);
    OP_CHECK_MIN_DIM(xOut, MATRIX_RANK, return false);
    OP_CHECK_MAX_DIM(self, MAX_RANK, return false);
    OP_CHECK_MAX_DIM(aMatrix, MAX_RANK, return false);
    OP_CHECK_MAX_DIM(xOut, MAX_RANK, return false);
    auto aShape = aMatrix->GetViewShape();
    size_t aDimNum = aShape.GetDimNum();
    auto aHDim = aShape.GetDim(aDimNum - MATRIX_RANK);
    auto aWDim = aShape.GetDim(aDimNum - 1);
    OP_CHECK(aHDim == aWDim,
             OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON("aclnnTriangularSolve", "A", op::ToString(aShape).GetString(),
                                                   "The last two dimensions of A must be equal"),
             return false);
    auto bShape = self->GetViewShape();
    size_t bDimNum = bShape.GetDimNum();
    auto bHDim = bShape.GetDim(bDimNum - MATRIX_RANK);
    auto bWDim = bShape.GetDim(bDimNum - 1);
    OP_CHECK(bHDim == aHDim,
             OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                 "aclnnTriangularSolve", "self, A",
                 (std::string(op::ToString(bShape).GetString()) + ", " + op::ToString(aShape).GetString()).c_str(),
                 "The penultimate dimension of self must equal the matrix order of A"),
             return false);
    if (self->GetDataType() == op::DataType::DT_BF16) {
        OP_CHECK(
            aHDim <= MAX_PANEL_ORDER && bWDim <= MAX_PANEL_WIDTH,
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON("aclnnTriangularSolve", "self", op::ToString(bShape).GetString(),
                                                      "BF16 requires order <= 512 and width <= 536870911"),
            return false);
    }
    auto tempShape = bShape;
    tempShape.SetDim(bDimNum - 1, bHDim);
    op::Shape broadcastShape;
    OP_CHECK(BroadcastInferShape(aShape, tempShape, broadcastShape),
             OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                 "aclnnTriangularSolve", "A, self",
                 (std::string(op::ToString(aShape).GetString()) + ", " + op::ToString(bShape).GetString()).c_str(),
                 "Batch dimensions of A and self must be broadcastable"),
             return false);
    auto xShape = broadcastShape;
    xShape.SetDim(xShape.GetDimNum() - 1, bWDim);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(xOut, xShape, return false);
    if (mOut != nullptr) {
        OP_CHECK_MIN_DIM(mOut, MATRIX_RANK, return false);
        OP_CHECK_MAX_DIM(mOut, MAX_RANK, return false);
        OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(mOut, broadcastShape, return false);
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* self, const aclTensor* aMatrix, const aclTensor* xOut,
                               const aclTensor* mOut)
{
    CHECK_RET(CheckNotNull(self, aMatrix, xOut), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(self, aMatrix, xOut, mOut), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(self, aMatrix, xOut, mOut), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static const aclTensor* BroadcastTensor(const op::Shape& dstShape, const aclTensor* src, aclOpExecutor* executor)
{
    auto dstTensor = executor->AllocTensor(dstShape, src->GetDataType());
    CHECK_RET(dstTensor != nullptr, nullptr);
    op::FVector<int64_t, op::MAX_DIM_NUM> broadcastDims = op::ToShapeVector(dstShape);
    auto shape = executor->ConvertToTensor(broadcastDims.data(), broadcastDims.size(),
                                           static_cast<op::DataType>(ACL_INT64));
    CHECK_RET(shape != nullptr, nullptr);
    return l0op::BroadcastTo(src, dstTensor, shape, executor);
}

aclnnStatus aclnnTriangularSolveGetWorkspaceSize(const aclTensor* self, const aclTensor* A, bool upper, bool transpose,
                                                 bool unitriangular, aclTensor* xOut, aclTensor* mOut,
                                                 uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnTriangularSolve, DFX_IN(self, A, upper, transpose, unitriangular), DFX_OUT(xOut, mOut));
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(self, A, xOut, mOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    const bool hasNonEmptyMatrixOutput = mOut != nullptr && !mOut->IsEmpty();
    if ((A->IsEmpty() || self->IsEmpty()) && !hasNonEmptyMatrixOutput) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto aContiguous = l0op::Contiguous(A, uniqueExecutor.get());
    CHECK_RET(aContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const auto dtype = self->GetDataType();
    const bool useAiCore = dtype == op::DataType::DT_FLOAT || dtype == op::DataType::DT_BF16;
    const auto& outShape = xOut->GetViewShape();
    const auto rank = outShape.GetDimNum();
    const auto order = outShape.GetDim(rank - MATRIX_RANK);
    const bool usePanels = useAiCore && order <= MAX_PANEL_ORDER && outShape.GetDim(rank - 1) <= MAX_PANEL_WIDTH;
    const bool fuseMatrix = !self->IsEmpty() && usePanels && CanWriteDirectly(mOut, self, A);

    // Panel kernels can index broadcast batches directly when storage matches the view.
    const aclTensor* selfBroadcast = selfContiguous;
    const aclTensor* aBroadcast = aContiguous;
    const bool indexB = usePanels && selfContiguous->GetViewShape() == selfContiguous->GetStorageShape();
    if (!indexB && selfContiguous->GetViewShape() != outShape) {
        selfBroadcast = BroadcastTensor(outShape, selfContiguous, uniqueExecutor.get());
        CHECK_RET(selfBroadcast != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    const bool indexA = usePanels && (mOut == nullptr || fuseMatrix) &&
                        aContiguous->GetViewShape() == aContiguous->GetStorageShape();
    if (!indexA && (useAiCore || mOut != nullptr)) {
        auto matrixShape = outShape;
        matrixShape.SetDim(rank - 1, order);
        if (aContiguous->GetViewShape() != matrixShape) {
            aBroadcast = BroadcastTensor(matrixShape, aContiguous, uniqueExecutor.get());
            CHECK_RET(aBroadcast != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
    }
    if (fuseMatrix) {
        PrepareDirectOutput(mOut);
    } else if (mOut != nullptr) {
        auto viewCopyResultM = l0op::ViewCopy(aBroadcast, mOut, uniqueExecutor.get());
        CHECK_RET(viewCopyResultM != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    if (self->IsEmpty()) {
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    const aclTensor* resultX = nullptr;
    if (useAiCore) {
        aclTensor* output = xOut;
        if (CanWriteDirectly(xOut, self, A)) {
            PrepareDirectOutput(xOut);
        } else {
            output = uniqueExecutor->AllocTensor(outShape, dtype, op::Format::FORMAT_ND);
            CHECK_RET(output != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
        resultX = l0op::TriangularSolveAiCoreDirect(selfBroadcast, aBroadcast, upper, transpose, unitriangular, output,
                                                    fuseMatrix ? mOut : nullptr, uniqueExecutor.get());
    } else {
        // FLOAT and BF16 handle unit diagonals on the AI Core. The built-in
        // MatrixTriangularSolve fallback for DOUBLE and complex types cannot.
        OP_CHECK(!unitriangular,
                 OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON("aclnnTriangularSolve", "self", op::ToString(dtype).GetString(),
                                                       "unitriangular requires FLOAT or BF16"),
                 return ACLNN_ERR_PARAM_INVALID);
        resultX = l0op::TriangularSolve(selfBroadcast, aBroadcast, upper, transpose, xOut, uniqueExecutor.get());
    }
    CHECK_RET(resultX != nullptr, ACLNN_ERR_INNER_NULLPTR);
    if (resultX != xOut) {
        auto viewCopyResultX = l0op::ViewCopy(resultX, xOut, uniqueExecutor.get());
        CHECK_RET(viewCopyResultX != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnTriangularSolve(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnTriangularSolve);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
