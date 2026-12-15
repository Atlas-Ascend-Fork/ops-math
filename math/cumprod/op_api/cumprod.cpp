/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cumprod.h"
#include "aclnn_kernels/cast.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/aicpu/aicpu_task.h"

using namespace op;
namespace l0op {
OP_TYPE_REGISTER(Cumprod);

// Ascend950走PyPTO Pro AICore kernel（tf.math.cumprod四模式全支持：exclusive/reverse
// 经TilingKey编译期区分）；ACLNN低精度在launcher中提升，A2/A3保持既有路径
static inline bool IsAiCoreSupport(const aclTensor* x)
{
    if (GetCurrentPlatformInfo().GetSocVersion() != SocVersion::ASCEND950) {
        return false;
    }
    op::DataType dtype = x->GetDataType();
    return dtype == DataType::DT_FLOAT || dtype == DataType::DT_FLOAT16 || dtype == DataType::DT_BF16 ||
           dtype == DataType::DT_INT32 || dtype == DataType::DT_INT8 || dtype == DataType::DT_UINT8;
}

const aclTensor* Cumprod(const aclTensor* x, const aclScalar* axis, bool exclusive, bool reverse,
                         aclOpExecutor* executor)
{
    const auto outputType = x->GetDataType();
    const bool promote = GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND950 &&
                         (outputType == DataType::DT_FLOAT16 || outputType == DataType::DT_BF16);
    if (promote) {
        // Keep the existing FP32 conversion; parallel execution is checked against CSV tolerances.
        x = l0op::Cast(x, DataType::DT_FLOAT, executor);
        CHECK_RET(x != nullptr, nullptr);
    }
    auto out = executor->AllocTensor(x->GetViewShape(), x->GetDataType(), Format::FORMAT_ND);
    if (out == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "alloc out tensor allocation failed.");
        return nullptr;
    }
    L0_DFX(Cumprod, x, axis, exclusive, reverse, out);
    if (IsAiCoreSupport(x)) {
        // PyPTO Pro AICore kernel：axis显式转为def声明的int32标量张量后作为第二个输入下发
        // （直接透传aclScalar会走框架隐式转换，其dtype/format无法通过AICore二进制的SelectBin校验），
        // exclusive/reverse按def声明的默认值透传以匹配二进制属性签名
        auto axisTensor = executor->ConvertToTensor(axis, op::DataType::DT_INT32);
        if (axisTensor == nullptr) {
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "convert axis scalar to tensor failed.");
            return nullptr;
        }
        auto retAicore = ADD_TO_LAUNCHER_LIST_AICORE(Cumprod, OP_INPUT(x, axisTensor), OP_OUTPUT(out),
                                                     OP_ATTR(exclusive, reverse));
        OP_LOGI("cumprod aicore ret:%d, out:%p\n", retAicore, out);
        CHECK_RET(retAicore == ACL_SUCCESS, nullptr);
        return promote ? l0op::Cast(out, outputType, executor) : out;
    }
    static internal::AicpuTaskSpace space("Cumprod", ge::DEPEND_IN_SHAPE, true);
    auto ret = ADD_TO_LAUNCHER_LIST_AICPU(Cumprod, OP_ATTR_NAMES({"exclusive", "reverse", "Tidx"}), OP_INPUT(x, axis),
                                          OP_OUTPUT(out), OP_ATTR(exclusive, reverse, ge::DataType::DT_INT32));
    OP_LOGI("cumprod ret:%d, out:%p", ret, out);
    CHECK_RET(ret == ACLNN_SUCCESS, nullptr);
    return promote ? l0op::Cast(out, outputType, executor) : out;
}
} // namespace l0op
