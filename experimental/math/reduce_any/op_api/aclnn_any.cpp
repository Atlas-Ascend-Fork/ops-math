/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <vector>
#include "reduce_any.h"
#include "reduce_any_shape.h"
#include "aclnn_any.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/transdata.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"
#include "op_common/op_host/util/op_const_def.h"
#include "../op_host/arch35/reduce_any_fast_plan.h"
#include "conversion/fill/op_api/fill.h"
#include "op_api/op_api_def_math.h"
#include "op_api/aclnn_check.h"

using namespace op;

static const std::initializer_list<DataType> ASCEND910_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_UINT8,
    op::DataType::DT_INT8,  op::DataType::DT_INT16,   op::DataType::DT_INT32,
    op::DataType::DT_INT64, op::DataType::DT_BOOL,    op::DataType::DT_DOUBLE};

static const std::initializer_list<DataType> ASCEND910B_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT,  op::DataType::DT_FLOAT16, op::DataType::DT_UINT8, op::DataType::DT_INT8,
    op::DataType::DT_INT16,  op::DataType::DT_INT32,   op::DataType::DT_INT64, op::DataType::DT_BOOL,
    op::DataType::DT_DOUBLE, op::DataType::DT_BF16};

static const std::initializer_list<DataType> NON_CONTIGUOUS_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT};

static const std::initializer_list<DataType> OUT_DTYPE_SUPPORT_LIST = {op::DataType::DT_UINT8, op::DataType::DT_BOOL};

static bool CheckNotNull(const aclTensor* self, const aclIntArray* dim, const aclTensor* out)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(dim, return false);
    OP_CHECK_NULL(out, return false);

    return true;
}

static const aclIntArray* GetAllDims(const aclTensor* self, aclOpExecutor* executor)
{
    auto inputShape = self->GetViewShape();
    const size_t inputDimNum = inputShape.GetDimNum();
    std::vector<int64_t> dims(inputDimNum);
    for (size_t idx = 0; idx < inputDimNum; idx++) {
        dims[idx] = idx;
    }
    return executor->AllocIntArray(dims.data(), inputDimNum);
}

static const aclIntArray* DeduplicateDims(const aclTensor* self, const aclIntArray* dim, aclOpExecutor* executor)
{
    const auto& inputShape = self->GetViewShape();
    const int64_t rank = inputShape.GetDimNum() == 0 ? 1 : static_cast<int64_t>(inputShape.GetDimNum());
    std::vector<int64_t> uniqueDims;
    uniqueDims.reserve(dim->Size());
    for (size_t idx = 0; idx < dim->Size(); ++idx) {
        const int64_t rawAxis = (*dim)[idx];
        const int64_t axis = rawAxis < 0 ? rawAxis + rank : rawAxis;
        if (std::find(uniqueDims.begin(), uniqueDims.end(), axis) == uniqueDims.end()) {
            uniqueDims.push_back(axis);
        }
    }
    return executor->AllocIntArray(uniqueDims.data(), uniqueDims.size());
}

static const std::initializer_list<DataType>& GetDtypeSupportList()
{
    const auto arch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (arch == NpuArch::DAV_2201 || arch == NpuArch::DAV_3510 || IsRegBase()) {
        return ASCEND910B_DTYPE_SUPPORT_LIST;
    } else {
        return ASCEND910_DTYPE_SUPPORT_LIST;
    }
}

static bool CheckDtypeValid(const aclTensor* self, const aclTensor* out)
{
    const auto& supportList = GetDtypeSupportList();
    OP_CHECK_DTYPE_NOT_SUPPORT(self, supportList, return false);

    OP_CHECK_DTYPE_NOT_SUPPORT(out, OUT_DTYPE_SUPPORT_LIST, return false);
    return true;
}

static bool CheckShape(const aclTensor* self, const aclTensor* out)
{
    OP_CHECK_MAX_DIM(self, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(out, MAX_SUPPORT_DIMS_NUMS, return false);

    return true;
}

static aclnnStatus CheckParams(const aclTensor* self, const aclIntArray* dim, const aclTensor* out)
{
    CHECK_RET(CheckNotNull(self, dim, out), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(self, out), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(NsReduceAny::CheckDim(self, dim), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(self, out), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static const aclTensor* GetTensorWithValueFalse(aclTensor* out, aclOpExecutor* executor)
{
    if (out->IsEmpty()) {
        return out;
    }
    aclScalar* scalar = executor->AllocScalar(0);
    OP_CHECK_NULL(scalar, return nullptr);
    auto valueTensor = executor->ConvertToTensor(scalar, out->GetDataType());
    OP_CHECK_NULL(valueTensor, return nullptr);
    auto outputDims = op::ToShapeVector(out->GetViewShape());
    aclIntArray* dimArray = executor->AllocIntArray(outputDims.data(), outputDims.size());
    OP_CHECK_NULL(dimArray, return nullptr);
    auto dimTensor = executor->ConvertToTensor(dimArray, op::DataType::DT_INT64);
    OP_CHECK_NULL(dimTensor, return nullptr);
    auto falseTensor = l0op::Fill(dimTensor, valueTensor, dimArray, executor);
    if (falseTensor == nullptr) {
        return nullptr;
    }
    auto viewCopyResult = l0op::ViewCopy(falseTensor, out, executor);
    return viewCopyResult;
}

static bool IsNonContiguousSupport(const aclTensor* self, const aclIntArray* dim)
{
    if (!IsRegBase()) {
        return false;
    }
    if (!CheckType(self->GetDataType(), NON_CONTIGUOUS_DTYPE_SUPPORT_LIST)) {
        return false;
    }
    if (!op::IsReduceNonContiguousSupport(self, dim)) {
        return false;
    }
    return true;
}

static bool CanReduceDirectly(const aclTensor* input, const aclIntArray* dim)
{
    const auto type = input->GetDataType();
    if (GetCurrentPlatformInfo().GetCurNpuArch() != Ops::Base::DAV_3510 ||
        (type != op::DataType::DT_BF16 && type != op::DataType::DT_FLOAT) ||
        !l0op::IsReduceAnyDenseFormat(input->GetStorageFormat()) || !op::IsContiguous(input) ||
        input->GetStorageShape() != input->GetViewShape()) {
        return false;
    }
    const auto& shape = input->GetViewShape();
    const auto& strides = input->GetViewStrides();
    NsReduceAny::FastPlan plan;
    return plan.Init(
        shape.GetDimNum(), *dim, dim->Size(), [&](int64_t i) { return shape.GetDim(i); },
        [&](int64_t i) { return strides[i]; }, type == op::DataType::DT_BF16 ? sizeof(uint16_t) : sizeof(float),
        GetCurrentPlatformInfo().GetVectorCoreNum());
}

aclnnStatus aclnnAnyGetWorkspaceSize(const aclTensor* self, const aclIntArray* dim, bool keepdim, aclTensor* out,
                                     uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnAny, DFX_IN(self, dim, keepdim), DFX_OUT(out));

    OP_CHECK_NULL(workspaceSize, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(executor, return ACLNN_ERR_PARAM_NULLPTR);
    auto ret = CheckParams(self, dim, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // An empty dimension list reduces all axes; repeated axes are deduplicated per contract.
    if (dim->Size() == 0) {
        dim = GetAllDims(self, uniqueExecutor.get());
        CHECK_RET(dim != nullptr, ACLNN_ERR_INNER_NULLPTR);
    } else if (dim->Size() > 1) {
        dim = DeduplicateDims(self, dim, uniqueExecutor.get());
        CHECK_RET(dim != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    if (self->IsEmpty()) {
        // No inferred tensor is available here. Match CheckShapeAndScalarSame for single-element outputs.
        const auto expected = NsReduceAny::ExpectedOutputShape(self->GetViewShape(), dim, keepdim);
        const auto& actual = out->GetViewShape();
        if (expected != actual && !(expected.GetShapeSize() == 1 && actual.GetShapeSize() == 1)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Expect out shape %s, but got %s.", op::ToString(expected).GetString(),
                    op::ToString(actual).GetString());
            return ACLNN_ERR_PARAM_INVALID;
        }
        auto falseTensor = GetTensorWithValueFalse(out, uniqueExecutor.get());
        CHECK_RET(falseTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    const aclTensor* reduceInput = nullptr;
    if (IsNonContiguousSupport(self, dim)) {
        OP_LOGI("Entering NonContiguous Reduce Any");
        reduceInput = uniqueExecutor.get()->CreateView(self, self->GetViewShape(), self->GetStorageShape(),
                                                       self->GetViewStrides(), self->GetViewOffset());
        CHECK_RET(reduceInput != nullptr, ACLNN_ERR_INNER_NULLPTR);
    } else {
        OP_LOGI("Entering Contiguous Reduce Any");
        auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
        CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

        reduceInput = selfContiguous;
        const auto type = selfContiguous->GetDataType();
        const auto arch = GetCurrentPlatformInfo().GetCurNpuArch();
        const bool direct910 = (arch == NpuArch::DAV_2201) &&
                               (type == op::DataType::DT_FLOAT16 || type == op::DataType::DT_BF16 ||
                                type == op::DataType::DT_FLOAT);
        if (!direct910 && !CanReduceDirectly(selfContiguous, dim)) {
            // Use the boolean fallback for inputs without a direct reduction path.
            reduceInput = l0op::Cast(selfContiguous, DataType::DT_BOOL, uniqueExecutor.get());
            CHECK_RET(reduceInput != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
    }

    auto anyResult = l0op::ReduceAny(reduceInput, dim, keepdim, uniqueExecutor.get());
    CHECK_RET(anyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(CheckShapeAndScalarSame(anyResult, out), ACLNN_ERR_PARAM_INVALID);

    auto anyResultCasted = l0op::Cast(anyResult, out->GetDataType(), uniqueExecutor.get());
    CHECK_RET(anyResultCasted != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto anyResultFormat = l0op::ReFormat(anyResultCasted, out->GetStorageFormat());
    CHECK_RET(anyResultFormat != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(anyResultFormat, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAny(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnAny);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
