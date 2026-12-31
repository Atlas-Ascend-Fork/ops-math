/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_neg.h"
#include "neg.h"
#include "../op_kernel/arch35/neg_layout.h"
#include "graph/types.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/framework_op.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/platform.h"
#include "platform/soc_spec.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {
    op::DataType::DT_INT8,      op::DataType::DT_UINT8,     op::DataType::DT_INT16, op::DataType::DT_INT32,
    op::DataType::DT_INT64,     op::DataType::DT_FLOAT16,   op::DataType::DT_FLOAT, op::DataType::DT_DOUBLE,
    op::DataType::DT_COMPLEX64, op::DataType::DT_COMPLEX128};

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_AFTER_V200 = {
    op::DataType::DT_INT8,      op::DataType::DT_UINT8,      op::DataType::DT_INT16, op::DataType::DT_INT32,
    op::DataType::DT_INT64,     op::DataType::DT_FLOAT16,    op::DataType::DT_FLOAT, op::DataType::DT_DOUBLE,
    op::DataType::DT_COMPLEX64, op::DataType::DT_COMPLEX128, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_950 = {
    op::DataType::DT_INT8,      op::DataType::DT_INT32,      op::DataType::DT_INT64,
    op::DataType::DT_FLOAT16,   op::DataType::DT_FLOAT,      op::DataType::DT_DOUBLE,
    op::DataType::DT_COMPLEX64, op::DataType::DT_COMPLEX128, op::DataType::DT_BF16};

static bool CheckNotNull(const aclTensor* self, const aclTensor* out)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(out, return false);

    return true;
}

static bool CheckDtypeValid(const aclTensor* self)
{
    const auto& platform = GetCurrentPlatformInfo();
    const auto arch = platform.GetCurNpuArch();
    const bool is950 = arch == NpuArch::DAV_3510 && platform.GetSocVersion() == SocVersion::ASCEND950;
    const bool isAfterV200 = arch == NpuArch::DAV_2201 || arch == NpuArch::DAV_3510;
    const auto& supported = is950 ? DTYPE_SUPPORT_LIST_950 :
                                    (isAfterV200 ? DTYPE_SUPPORT_LIST_AFTER_V200 : DTYPE_SUPPORT_LIST);
    if (!CheckType(self->GetDataType(), supported)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Self dtype %s should be in dtype support list %s.",
                ToString(self->GetDataType()).GetString(), ToString(supported).GetString());
        return false;
    }
    return true;
}

static bool CheckPromoteType(const aclTensor* self, const aclTensor* out)
{
    OP_CHECK_RESULT_DTYPE_CAST_FAILED(self->GetDataType(), out->GetDataType(), return false);

    return true;
}

static bool CheckShape(const aclTensor* self, const aclTensor* out)
{
    OP_CHECK_MAX_DIM(self, NsNeg::NEG_MAX_DIM, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(self, out, return false);
    return true;
}

static aclnnStatus CheckParams(const aclTensor* self, const aclTensor* out)
{
    CHECK_RET(CheckNotNull(self, out), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(self), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckPromoteType(self, out), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(self, out), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

static bool IsPlainFormat(Format format)
{
    return format == Format::FORMAT_ND || format == Format::FORMAT_NCL || format == Format::FORMAT_NCHW ||
           format == Format::FORMAT_NHWC || format == Format::FORMAT_NCDHW || format == Format::FORMAT_NDHWC;
}

struct NegByteRange {
    uintptr_t begin = 0;
    uintptr_t end = 0;
};

// Bound the whole view, including gaps between rows, before choosing a layout.
// Negative strides extend the lower bound, and broadcast strides add no extent.
static bool GetByteRange(const aclTensor* tensor, NegByteRange& range)
{
    const auto& shape = tensor->GetViewShape();
    const auto& strides = tensor->GetViewStrides();
    const auto& storageShape = tensor->GetStorageShape();
    int64_t storage = 1;
    for (size_t i = 0; i < storageShape.GetDimNum(); ++i) {
        if (storageShape[i] <= 0 || __builtin_mul_overflow(storage, storageShape[i], &storage)) {
            return false;
        }
    }
    const int64_t storageOffset = tensor->GetStorageOffset();
    const int64_t viewOffset = tensor->GetViewOffset();
    if (strides.size() != shape.GetDimNum() || !NsNeg::FitsStorage(storage, storageOffset, viewOffset, 1)) {
        return false;
    }
    int64_t first = storageOffset + viewOffset;
    int64_t end = first + 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        int64_t extent = 0;
        if (shape[i] <= 0 || __builtin_mul_overflow(shape[i] - 1, strides[i], &extent)) {
            return false;
        }
        auto& bound = extent < 0 ? first : end;
        if (__builtin_add_overflow(bound, extent, &bound) || first < 0 || end > storage) {
            return false;
        }
    }
    const auto base = reinterpret_cast<uintptr_t>(tensor->GetStorageAddr());
    const auto bytes = ge::GetSizeByDataType(tensor->GetDataType());
    // opbase uses signed byte offsets. Check those before adding them to the unsigned GM address.
    int64_t firstByte = 0;
    int64_t endByte = 0;
    return bytes > 0 && !__builtin_mul_overflow(first, bytes, &firstByte) &&
           !__builtin_mul_overflow(end, bytes, &endByte) && !__builtin_add_overflow(base, firstByte, &range.begin) &&
           !__builtin_add_overflow(base, endByte, &range.end);
}

// Skip singleton dimensions and coalesce a dense suffix followed by equally spaced rows.
// A stride-two vector is the special case of one element in each two-element row.
static bool MatchRows(const aclTensor* x, op::Shape& outputShape, int64_t& span)
{
    using namespace NsNeg;
    const auto& shape = x->GetViewShape();
    const auto& strides = x->GetViewStrides();
    const size_t dimNum = shape.GetDimNum();
    if (strides.size() != dimNum) {
        return false;
    }
    const int64_t bytes = ge::GetSizeByDataType(x->GetDataType());
    // The last half of each [sequence, heads, 2 * width] row is skipped before transposing.
    if (dimNum == NEG_TRANSPOSE_RANK || (dimNum == NEG_TRANSPOSE_RANK + 1 && shape[0] == 1)) {
        const size_t first = dimNum - NEG_TRANSPOSE_RANK;
        const int64_t heads = shape[first];
        const int64_t seq = shape[first + 1];
        const int64_t cols = shape[dimNum - 1];
        if (heads > 1 && seq > 1 && IsValidRowWidth(cols, bytes) &&
            heads <= INT32_MAX / (NEG_PAIR_STRIDE * cols * bytes) &&
            seq <= INT32_MAX / (NEG_PAIR_STRIDE * cols * heads) && strides[dimNum - 1] == 1 &&
            strides[first] == NEG_PAIR_STRIDE * cols && strides[first + 1] == NEG_PAIR_STRIDE * cols * heads) {
            span = NEG_PAIR_STRIDE * cols * heads * seq - cols;
            outputShape = op::Shape({heads, seq, cols});
            return true;
        }
    }
    int64_t rows = 1;
    int64_t width = 1;
    int64_t pitch = 0;
    for (size_t i = dimNum; i-- > 0;) {
        if (shape[i] == 1) {
            continue;
        }
        if (shape[i] <= 0 || strides[i] <= 0 || strides[i] > INT32_MAX) {
            return false;
        }
        if (pitch == 0 && strides[i] == width) {
            if (shape[i] > INT32_MAX / width) {
                return false;
            }
            width *= shape[i];
            continue;
        }
        if (pitch == 0) {
            pitch = strides[i];
        }
        if (pitch <= width || strides[i] != rows * pitch || shape[i] > INT32_MAX / rows) {
            return false;
        }
        rows *= shape[i];
    }
    if (pitch == 0 || bytes <= 0 || pitch * bytes > INT32_MAX ||
        (!(width == 1 && pitch == NEG_PAIR_STRIDE) && !IsValidRowWidth(width, bytes))) {
        return false;
    }
    outputShape = op::Shape({rows, width});
    span = (rows - 1) * pitch + width;
    return span <= INT32_MAX;
}

static aclTensor* CreatePlainView(const aclTensor* tensor, const op::Shape& shape, aclOpExecutor* executor)
{
    // CreateView shares storage. Only the view offset belongs to the new descriptor.
    auto view = executor->CreateView(tensor, shape, tensor->GetViewOffset());
    if (view != nullptr) {
        view->SetStorageShape(shape);
        view->SetOriginalFormat(Format::FORMAT_ND);
        view->SetStorageFormat(Format::FORMAT_ND);
        view->SetViewFormat(Format::FORMAT_ND);
    }
    return view;
}

static bool CanFuseRows(const aclTensor* x, const aclTensor* y)
{
    return (x->GetDataType() == op::DataType::DT_FLOAT || x->GetDataType() == op::DataType::DT_BF16) &&
           x->GetDataType() == y->GetDataType() && !op::IsContiguous(x) && op::IsContiguous(y) &&
           y->GetViewOffset() == 0;
}

struct NegPlan {
    bool allowPacked = false;
    bool stageDense = false;
    bool bypassCache = false;
};

static aclnnStatus BuildNegExecutor(const aclTensor* self, aclTensor* out, uint64_t* workspaceSize,
                                    aclOpExecutor** executor, const NegPlan& plan)
{
    auto ret = CheckParams(self, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    if (self->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    op::Shape outputShape;
    int64_t span = 0;
    const bool packed = plan.allowPacked && CanFuseRows(self, out) && MatchRows(self, outputShape, span);
    if (packed || plan.bypassCache) {
        // A repeatable packed executor could be rebound without checking the new addresses.
        uniqueExecutor->AbandonCache(true);
    }
    if (packed) {
        // Private L0 layout: exact source span -> dense rows. The tiler recovers pitch
        // from the gap between the first and last row, without reading trailing padding.
        auto input = CreatePlainView(self, op::Shape({span}), uniqueExecutor.get());
        if (input == nullptr) {
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Failed to create the input view for packed rows.");
            return ACLNN_ERR_INNER_NULLPTR;
        }
        auto output = CreatePlainView(out, outputShape, uniqueExecutor.get());
        if (output == nullptr) {
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Failed to create the output view for packed rows.");
            return ACLNN_ERR_INNER_NULLPTR;
        }
        CHECK_RET(l0op::NegAiCore(input, output, uniqueExecutor.get()) != nullptr, ACLNN_ERR_INNER_NULLPTR);
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto negOpOut = l0op::Neg(selfContiguous, uniqueExecutor.get());
    CHECK_RET(negOpOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto castOut = l0op::Cast(negOpOut, out->GetDataType(), uniqueExecutor.get());
    CHECK_RET(castOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    if (plan.stageDense) {
        // ViewCopy can redirect the Neg write to out. Force a separate copy for shifted dense aliases.
        ret = op::CopyNpuToNpu(castOut, out, uniqueExecutor.get());
        CHECK_RET(ret == ACLNN_SUCCESS, ret);
    } else {
        auto viewCopyResult = l0op::ViewCopy(castOut, out, uniqueExecutor.get());
        CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnNegGetWorkspaceSize(const aclTensor* self, aclTensor* out, uint64_t* workspaceSize,
                                     aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    // The phase-one cache key includes neither buffer addresses nor storage offsets.
    // Validate before a possible cache hit and bypass lookup for aliases and shifted storage.
    NegPlan plan;
    const auto& platform = GetCurrentPlatformInfo();
    if (platform.GetCurNpuArch() == NpuArch::DAV_3510 && platform.GetSocVersion() == SocVersion::ASCEND950 &&
        self != nullptr && out != nullptr && !self->IsEmpty() && !out->IsEmpty()) {
        NegByteRange input;
        NegByteRange output;
        const bool plainInput = IsPlainFormat(self->GetStorageFormat());
        const bool plainOutput = IsPlainFormat(out->GetStorageFormat());
        if (plainInput && !GetByteRange(self, input)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "Input self view exceeds its storage or address range: storageShape=%s, viewShape=%s, "
                    "storageOffset=%ld, viewOffset=%ld.",
                    ToString(self->GetStorageShape()).GetString(), ToString(self->GetViewShape()).GetString(),
                    self->GetStorageOffset(), self->GetViewOffset());
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (plainOutput && !GetByteRange(out, output)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "Output out view exceeds its storage or address range: storageShape=%s, viewShape=%s, "
                    "storageOffset=%ld, viewOffset=%ld.",
                    ToString(out->GetStorageShape()).GetString(), ToString(out->GetViewShape()).GetString(),
                    out->GetStorageOffset(), out->GetViewOffset());
            return ACLNN_ERR_PARAM_INVALID;
        }
        const bool unknown = self->GetStorageAddr() == nullptr || out->GetStorageAddr() == nullptr;
        const bool overlap = input.begin < output.end && output.begin < input.end;
        const bool inPlace = overlap && input.begin == output.begin && self->GetDataType() == out->GetDataType() &&
                             op::IsContiguous(self) && op::IsContiguous(out);
        plan.allowPacked = plainInput && plainOutput && !unknown && !overlap;
        plan.stageDense = overlap && !inPlace && op::IsContiguous(self) && op::IsContiguous(out);
        plan.bypassCache = unknown || (overlap && !inPlace) || self->GetStorageOffset() != 0 ||
                           out->GetStorageOffset() != 0;
    }
    if (plan.bypassCache) {
        L2_DFX_PHASE_1_WITHOUT_CACHE(aclnnNeg, DFX_IN(self), DFX_OUT(out));
        return BuildNegExecutor(self, out, workspaceSize, executor, plan);
    }
    L2_DFX_PHASE_1(aclnnNeg, DFX_IN(self), DFX_OUT(out));
    return BuildNegExecutor(self, out, workspaceSize, executor, plan);
}

aclnnStatus aclnnInplaceNegGetWorkspaceSize(aclTensor* selfRef, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    return aclnnNegGetWorkspaceSize(selfRef, selfRef, workspaceSize, executor);
}

aclnnStatus aclnnNeg(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, const aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnNeg);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnInplaceNeg(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnInplaceNeg);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
