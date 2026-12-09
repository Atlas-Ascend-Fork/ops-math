/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file dsa_gen_bit_mask_infershape.cpp
 * \brief DSAGenBitMask 算子 infershape 推导与注册：count 为 1 元素 int64 常量输入（proto 仅支持
 *        int64）；输出 dtype 为 uint8 时输出 ceil(count/8) 个 8bit 打包随机数（防溢出取整），
 *        否则输出 uint1，shape 与 count 一致；count 非常量时输出一维未知维。
 */
#include <cstring>
#include <string>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "op_util.h"

using namespace ge;
namespace ops {
static constexpr size_t DSA_GEN_BIT_MASK_COUNT = 0;
static constexpr size_t DSA_GEN_BIT_MASK_OUT = 0;
static constexpr size_t DSA_GEN_BIT_MASK_OUTPUT_DTYPE_IDX = 1;
static constexpr int64_t DSA_GEN_BIT_MASK_UNKNOWN_DIM = -1;
static constexpr int64_t DSA_GEN_BIT_MASK_UINT8_BIT_NUMBER = 8;
static constexpr int64_t DSA_GEN_BIT_MASK_COUNT_ELEMENT_NUM = 1;

static bool IsUint1Output(const gert::RuntimeAttrs* attrs)
{
    if (attrs == nullptr) {
        return false; // 属性缺省时按 proto 默认值 "uint8" 处理
    }
    const char* outputDtype = attrs->GetAttrPointer<char>(DSA_GEN_BIT_MASK_OUTPUT_DTYPE_IDX);
    if (outputDtype == nullptr) {
        return false;
    }
    return strcmp(outputDtype, "uint1") == 0;
}

static graphStatus InferShapeDSAGenBitMask(gert::InferShapeContext* context)
{
    auto* outShape = context->GetOutputShape(DSA_GEN_BIT_MASK_OUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);

    const gert::Tensor* countTensor = context->GetInputTensor(DSA_GEN_BIT_MASK_COUNT);
    if (countTensor != nullptr) {
        // proto 约束 count 仅支持 int64（TensorType({DT_INT64})）
        if (countTensor->GetDataType() != ge::DT_INT64) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                context->GetNodeName(), "count",
                std::to_string(static_cast<int32_t>(countTensor->GetDataType())).c_str(),
                "The dtype of input[count] should be int64.");
            return ge::GRAPH_FAILED;
        }
        // 静态可知的元素个数必须恰为 1（未知 shape 的 GetShapeSize 为负值，走动态路径）；
        // 校验前置到非常量早退之前，避免非常量多元素 count 绕过
        const int64_t countSize = countTensor->GetShapeSize();
        if (countSize >= 0 && countSize != DSA_GEN_BIT_MASK_COUNT_ELEMENT_NUM) {
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "count",
                                                      std::to_string(countSize).c_str(),
                                                      "The element size of input[count] should be equal to 1.");
            return ge::GRAPH_FAILED;
        }
    }

    // count 数值编译期不可得（非常量输入或数据不可得）时，输出一维未知维
    if (countTensor == nullptr || countTensor->GetData<int64_t>() == nullptr) {
        outShape->SetDimNum(1);
        outShape->SetDim(0, DSA_GEN_BIT_MASK_UNKNOWN_DIM);
        return GRAPH_SUCCESS;
    }

    const int64_t count = countTensor->GetData<int64_t>()[0];
    // count 语义为元素个数，不允许负值
    if (count < 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "count", std::to_string(count).c_str(),
                                              "The input[count] should be non-negative.");
        return ge::GRAPH_FAILED;
    }

    outShape->SetDimNum(1);
    if (IsUint1Output(context->GetAttrs())) {
        outShape->SetDim(0, count);
    } else {
        // 防溢出向上取整：先除后补，避免 count 接近 INT64_MAX 时 count+7 加法溢出
        const int64_t packedDim = count / DSA_GEN_BIT_MASK_UINT8_BIT_NUMBER +
                                  (count % DSA_GEN_BIT_MASK_UINT8_BIT_NUMBER != 0 ? 1 : 0);
        outShape->SetDim(0, packedDim);
    }
    return GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(DSAGenBitMask).InputsDataDependency({DSA_GEN_BIT_MASK_COUNT}).InferShape(InferShapeDSAGenBitMask);

} // namespace ops
