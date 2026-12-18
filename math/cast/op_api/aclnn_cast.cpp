/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_cast.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn/aclnn_base.h"
#include "opdev/common_types.h"
#include "opdev/shape_utils.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/platform.h"
#include "log/log.h"
#include "op_api/aclnn_check.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

/* Cast 算子的完整计算流程如下:
 *          self               dtype
 *            \                 /
 *  Contiguous(workspace_0)    /
 *               \            /
 *             Cast(workspace_1)
 *                      |
 *                   ViewCopy
 *                      |
 *                    result
 */

static const size_t MAX_DIM = 8;

// 根据API定义，需要列出所能支持的所有dtype
static const std::initializer_list<op::DataType> ASCEND910_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT16,   op::DataType::DT_FLOAT,     op::DataType::DT_DOUBLE, op::DataType::DT_INT8,
    op::DataType::DT_UINT8,     op::DataType::DT_INT16,     op::DataType::DT_INT32,  op::DataType::DT_INT64,
    op::DataType::DT_UINT16,    op::DataType::DT_UINT32,    op::DataType::DT_UINT64, op::DataType::DT_BOOL,
    op::DataType::DT_COMPLEX64, op::DataType::DT_COMPLEX128};
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_DEFAULT = {
    op::DataType::DT_FLOAT16,   op::DataType::DT_FLOAT,      op::DataType::DT_DOUBLE, op::DataType::DT_INT8,
    op::DataType::DT_UINT8,     op::DataType::DT_INT16,      op::DataType::DT_INT32,  op::DataType::DT_INT64,
    op::DataType::DT_UINT16,    op::DataType::DT_UINT32,     op::DataType::DT_UINT64, op::DataType::DT_BOOL,
    op::DataType::DT_COMPLEX64, op::DataType::DT_COMPLEX128, op::DataType::DT_BF16};
static const std::initializer_list<op::DataType> REGBASE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT16,   op::DataType::DT_FLOAT,       op::DataType::DT_DOUBLE,
    op::DataType::DT_INT8,      op::DataType::DT_UINT8,       op::DataType::DT_INT16,
    op::DataType::DT_INT32,     op::DataType::DT_INT64,       op::DataType::DT_UINT16,
    op::DataType::DT_UINT32,    op::DataType::DT_UINT64,      op::DataType::DT_BOOL,
    op::DataType::DT_COMPLEX64, op::DataType::DT_COMPLEX128,  op::DataType::DT_BF16,
    op::DataType::DT_HIFLOAT8,  op::DataType::DT_FLOAT8_E5M2, op::DataType::DT_FLOAT8_E4M3FN,
    op::DataType::DT_COMPLEX32, op::DataType::DT_FLOAT4_E1M2, op::DataType::DT_FLOAT4_E2M1,
    op::DataType::DT_INT4,      op::DataType::DT_FLOAT8_E8M0, op::DataType::DT_HIFLOAT4};
static const std::initializer_list<op::DataType> REGBASE_SELF_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT16,     op::DataType::DT_FLOAT,       op::DataType::DT_DOUBLE,
    op::DataType::DT_INT8,        op::DataType::DT_UINT8,       op::DataType::DT_INT16,
    op::DataType::DT_INT32,       op::DataType::DT_INT64,       op::DataType::DT_UINT16,
    op::DataType::DT_UINT32,      op::DataType::DT_UINT64,      op::DataType::DT_BOOL,
    op::DataType::DT_COMPLEX64,   op::DataType::DT_COMPLEX128,  op::DataType::DT_BF16,
    op::DataType::DT_HIFLOAT8,    op::DataType::DT_FLOAT8_E5M2, op::DataType::DT_FLOAT8_E4M3FN,
    op::DataType::DT_COMPLEX32,   op::DataType::DT_FLOAT4_E1M2, op::DataType::DT_FLOAT4_E2M1,
    op::DataType::DT_FLOAT8_E8M0, op::DataType::DT_HIFLOAT4};
// HIFLOAT4 仅支持与以下类型互转（该约束仅在 ascend960dt 生效，其他平台 HIFLOAT4 整体不支持）
static const std::initializer_list<op::DataType> HIFLOAT4_PAIR_SUPPORT_LIST = {
    op::DataType::DT_FLOAT,    op::DataType::DT_FLOAT16,     op::DataType::DT_BF16,
    op::DataType::DT_HIFLOAT8, op::DataType::DT_FLOAT8_E5M2, op::DataType::DT_FLOAT8_E4M3FN};

static bool CheckNotNull(const aclTensor* self, const aclTensor* out)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* self, const DataType dtype)
{
    // 检查self的数据类型是否在算子的支持列表内
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    auto supportList = ASCEND910_DTYPE_SUPPORT_LIST;
    auto selfSupportList = ASCEND910_DTYPE_SUPPORT_LIST;
    if (curArch == Ops::Base::DAV_2201) {
        supportList = DTYPE_SUPPORT_LIST_DEFAULT;
        selfSupportList = DTYPE_SUPPORT_LIST_DEFAULT;
    } else if (IsRegBase(curArch)) {
        supportList = REGBASE_DTYPE_SUPPORT_LIST;
        selfSupportList = REGBASE_SELF_DTYPE_SUPPORT_LIST;
    }
    OP_CHECK_DTYPE_NOT_SUPPORT(self, selfSupportList, return false);
    bool isSupport = CheckType(dtype, supportList);
    // HIFLOAT4 相关转换仅在 ascend960dt(DAV_9201) 上支持，且仅支持与指定浮点类型互转
    if (isSupport && (dtype == op::DataType::DT_HIFLOAT4 || self->GetDataType() == op::DataType::DT_HIFLOAT4)) {
        if (curArch != NpuArch::DAV_9201) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON("aclnnCast", "self", op::ToString(self->GetDataType()).GetString(),
                                                  "HIFLOAT4 is only supported on Ascend960DT");
            return false;
        }
        op::DataType otherDtype = (dtype == op::DataType::DT_HIFLOAT4) ? self->GetDataType() : dtype;
        if (otherDtype != op::DataType::DT_HIFLOAT4 && !CheckType(otherDtype, HIFLOAT4_PAIR_SUPPORT_LIST)) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON("aclnnCast", "self", op::ToString(self->GetDataType()).GetString(),
                                                  "HIFLOAT4 supports conversion only with FLOAT32, FLOAT16, BFLOAT16, "
                                                  "HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN");
            return false;
        }
    }
    // 检查参数dtype是否在Cast算子的输出数据类型支持列表内
    if (!isSupport) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "The param dtype %s is not implemented. It should be in the dtype support list %s.",
                op::ToString(dtype).GetString(), op::ToString(supportList).GetString());
        return false;
    }
    return true;
}

static inline bool CheckShape(const aclTensor* self, const aclTensor* out)
{
    OP_CHECK_MAX_DIM(self, MAX_DIM, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(out, self, return false);
    return true;
}

static inline aclnnStatus CheckParams(const aclTensor* self, const DataType dtype, const aclTensor* out)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(self, out), ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查输入的数据类型是否在API支持的数据类型范围之内，需要根据api定义校验
    CHECK_RET(CheckDtypeValid(self, dtype), ACLNN_ERR_PARAM_INVALID);

    // 3. 检查输入tensor的shape是否为异常，输出和输入的shape是否相同
    CHECK_RET(CheckShape(self, out), ACLNN_ERR_PARAM_INVALID);

    // 4. 如果为非支持数据格式，输出warning日志，为向前兼容暂不做校验拦截
    if (IsPrivateFormat(self->GetStorageFormat())) {
        OP_LOGW("Format only support ND, NCHW, NHWC, HWCN, NDHWC, NCDHW.");
    }

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnCastGetWorkspaceSize(const aclTensor* self, const aclDataType dtype, aclTensor* out,
                                      uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnCast, DFX_IN(self, dtype), DFX_OUT(out));

    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 固定写法，参数检查
    auto ret = CheckParams(self, op::ToOpDataType(dtype), out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 输入为int4或hifloat4时，self必须是连续的tensor
    if ((out->GetDataType() == DataType::DT_INT4 || self->GetDataType() == DataType::DT_HIFLOAT4) &&
        !IsContiguous(self)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "Input tensor must be contiguous if dst_type is INT4 or self dtype is HIFLOAT4");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 输入为空tensor时，直接返回dtype类型的空tensor
    if (self->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 固定写法，将输入self转换成连续的tensor
    auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 调用Cast算子kernel,将输入self的数据类型转换成指定的数据类型
    auto castOut = l0op::Cast(selfContiguous, op::ToOpDataType(dtype), uniqueExecutor.get());
    CHECK_RET(castOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，将计算结果拷贝到输出out上，out可能是非连续的tensor
    auto viewCopyResult = l0op::ViewCopy(castOut, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnCast(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnCast);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
