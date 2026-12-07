/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file op_replication_pad.h
 * \brief
 */

#ifndef OP_REPLICATION_PAD_H_
#define OP_REPLICATION_PAD_H_

#include <string>
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "op_api/aclnn_check.h"

namespace l0op {
// AsStridedToContiguous 定义在 conversion/contiguous/op_host/op_api/contiguous.cpp，
// 是 l0op::Contiguous 在非连续场景实际使用的物化实现（输出 offset=0）。
const aclTensor* AsStridedToContiguous(const aclTensor* x, aclOpExecutor* executor);
} // namespace l0op

namespace op {
static const std::string REPLICATION_MODE = "edge";
// 根据API定义，需要列出所能支持的所有dtype
static const std::initializer_list<op::DataType> dtypeSupportList = {
    op::DataType::DT_FLOAT,     op::DataType::DT_INT32,      op::DataType::DT_INT64, op::DataType::DT_FLOAT16,
    op::DataType::DT_INT16,     op::DataType::DT_DOUBLE,     op::DataType::DT_INT8,  op::DataType::DT_UINT8,
    op::DataType::DT_COMPLEX64, op::DataType::DT_COMPLEX128, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_REGBASE_LIST = {
    op::DataType::DT_INT64,      op::DataType::DT_UINT64,      op::DataType::DT_DOUBLE,
    op::DataType::DT_COMPLEX64,  op::DataType::DT_INT32,       op::DataType::DT_UINT32,
    op::DataType::DT_FLOAT,      op::DataType::DT_COMPLEX128,  op::DataType::DT_INT16,
    op::DataType::DT_UINT16,     op::DataType::DT_FLOAT16,     op::DataType::DT_BF16,
    op::DataType::DT_INT8,       op::DataType::DT_UINT8,       op::DataType::DT_BOOL,
    op::DataType::DT_HIFLOAT8,   op::DataType::DT_FLOAT8_E5M2, op::DataType::DT_FLOAT8_E4M3FN,
    op::DataType::DT_FLOAT8_E8M0};

inline static bool CheckNotNull(const aclTensor* self, const aclIntArray* padding, const aclTensor* out)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(padding, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

// 安全计算dimSize + padFront + padBack并校验有效性：求和会溢出int64、或任一侧负pad裁剪超出
// 对应维度（与aclnnConstantPadNd的min检查语义一致）时返回false，避免有符号溢出(UB)导致coredump
inline static bool SafePadSum(int64_t dimSize, int64_t padFront, int64_t padBack, int64_t& result)
{
    if ((padFront > 0 && padBack > 0 && padFront > INT64_MAX - padBack) ||
        (padFront < 0 && padBack < 0 && padFront < INT64_MIN - padBack)) {
        return false;
    }
    int64_t padSum = padFront + padBack;
    if (padSum > 0 && dimSize > INT64_MAX - padSum) {
        return false;
    }
    result = dimSize + padSum;
    if ((padFront < 0 && dimSize + padFront < 0) || (padBack < 0 && dimSize + padBack < 0) || result < 0) {
        return false;
    }
    return true;
}

inline static bool CheckFormat(const aclTensor* self, const aclTensor* out)
{
    OP_CHECK(
        self->GetViewFormat() == out->GetViewFormat(),
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format of input and output should be equal, self [%s], gradInoutput [%s].",
                op::ToString(self->GetViewFormat()).GetString(), op::ToString(out->GetViewFormat()).GetString()),
        return false);
    return true;
}

inline static bool CheckDtypeValid(const aclTensor* self, const aclTensor* out)
{
    if (IsRegBase()) {
        OP_CHECK_DTYPE_NOT_SUPPORT(self, DTYPE_SUPPORT_REGBASE_LIST, return false);
        OP_CHECK_DTYPE_NOT_SUPPORT(out, DTYPE_SUPPORT_REGBASE_LIST, return false);
        OP_CHECK_DTYPE_NOT_MATCH(out, self->GetDataType(), return false);
    } else {
        // 检查self的数据类型是否在支持列表内
        OP_CHECK_DTYPE_NOT_SUPPORT(self, dtypeSupportList, return false);

        // 检查out的数据类型是否在支持列表内
        OP_CHECK_DTYPE_NOT_SUPPORT(out, dtypeSupportList, return false);

        // self和out数据类型必须一样
        OP_CHECK_DTYPE_NOT_MATCH(out, self->GetDataType(), return false);
    }
    return true;
}

// A2/A3（910B/910_93）上 FP 走 AICore 时不支持负 padding（裁剪），拦截避免 device 侧 507035；
// INT32 等走 AICPU、RegBase 等平台不在此拦截。条件与 padv3.cpp IsAiCoreSupport(edge) 对齐。
inline static bool CheckNegativePadSupportedOnAiCore(const aclTensor* self, const aclIntArray* padding)
{
    bool hasNegativePad = false;
    for (uint64_t i = 0; i < padding->Size(); ++i) {
        if ((*padding)[i] < 0) {
            hasNegativePad = true;
            break;
        }
    }
    if (!hasNegativePad) {
        return true;
    }

    if (IsRegBase()) {
        return true;
    }

    auto socVersion = GetCurrentPlatformInfo().GetSocVersion();
    if (socVersion != SocVersion::ASCEND910B && socVersion != SocVersion::ASCEND910_93) {
        return true;
    }

    // 与 PadV3 分派一致：维数 > 5 会走 AICPU，负 padding 可由 AICPU 处理
    constexpr size_t kReplicationPadAiCoreDimBound = 5;
    if (self->GetViewShape().GetDimNum() > kReplicationPadAiCoreDimBound) {
        return true;
    }

    static const std::initializer_list<op::DataType> kAscend910bReplicationAiCoreDtypes = {
        op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT, op::DataType::DT_BF16};
    if (!CheckType(self->GetDataType(), kAscend910bReplicationAiCoreDtypes)) {
        return true;
    }

    OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "Negative padding is not supported for ReplicationPad on Ascend 910B/910_93 AICore when dtype is "
            "float16/float/bfloat16.");
    return false;
}

static const aclTensor* GetPaddingTensor(int64_t dim, const aclIntArray* padding, aclOpExecutor* executor)
{
    FVector<int64_t, op::MAX_DIM_NUM> paddingsVector;
    // 2 is the magnification
    for (size_t i = 2 * dim; i > 0; i -= 2) {
        if (i <= static_cast<size_t>(padding->Size())) {
            // 2 and 1 indicate the element of padding is put into paddingsVector from the back to the front
            paddingsVector.emplace_back((*padding)[i - 2]);
            paddingsVector.emplace_back((*padding)[i - 1]);
        } else {
            paddingsVector.emplace_back(0);
            paddingsVector.emplace_back(0);
        }
    }
    // 2 is the magnification
    auto newpadding = executor->AllocIntArray(paddingsVector.data(), 2 * dim);
    auto paddingsTensor = executor->ConvertToTensor(newpadding, static_cast<op::DataType>(ACL_INT64));
    return paddingsTensor;
}

// PadV3 的 SIMT 模板在尾轴无 pad 时会把元素类型加宽到 int32/int64 访存（见
// pad_v3_tiling_arch35 的 XDtypeImproveSimt），要求输入 GM 基址按加宽宽度对齐。
// 带 storage_offset 的连续视图会被 l0op::Contiguous 透传（op::IsContiguous 只看 stride），
// 基址可能未对齐，触发 aivec 340（VEC 访存地址未对齐）。此处统一物化到 offset=0 的缓冲，
// 供 ReplicationPad1d/2d/3d 共用。
inline const aclTensor* PrepareReplicationPadInput(const aclTensor* self, aclOpExecutor* executor)
{
    if (self->GetViewOffset() == 0) {
        return l0op::Contiguous(self, executor);
    }
    return l0op::AsStridedToContiguous(self, executor);
}
} // namespace op
#endif // OP_REPLICATION_PAD_H_
