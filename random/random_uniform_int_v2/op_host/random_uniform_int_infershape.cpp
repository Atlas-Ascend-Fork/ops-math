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
 * \file random_uniform_int_infershape.cpp
 * \brief RandomUniformInt 融合前源算子（RandomUniformIntFusionPass 的 pattern 源）的 infershape 推导
 *        与注册，proto 见 common\inc\op_graph\op_math_proto_extend.h。对齐本仓实际链路：融合 pass 与
 *        RandomUniformIntV2 推导均不校验 min/max（取值校验延迟到运行时 aclnn），y.shape 取 shape
 *        张量内容；InferDataType 推导见 op_graph\random_uniform_int_graph_infer.cpp。
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "random/random_common/op_host/random_infershape_base.h"

using namespace ge;
namespace ops {
static constexpr size_t RANDOM_UNIFORM_INT_SHAPE = 0;
static constexpr size_t RANDOM_UNIFORM_INT_Y = 0;

static graphStatus InferShapeForRandomUniformInt(gert::InferShapeContext* context)
{
    // shape 张量长度未知（{-1}）时输出秩未知：修复公共推导将秩错置为一维的问题
    const gert::Shape* shapeInputShape = context->GetInputShape(RANDOM_UNIFORM_INT_SHAPE);
    OP_CHECK_NULL_WITH_CONTEXT(context, shapeInputShape);
    if (shapeInputShape->GetDimNum() == 1U && shapeInputShape->GetDim(0) == -1) {
        gert::Shape* outShape = context->GetOutputShape(RANDOM_UNIFORM_INT_Y);
        OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
        Ops::Base::SetUnknownRank(*outShape);
        return ge::GRAPH_SUCCESS;
    }
    const std::unordered_map<std::string, size_t>& inputMap = {{"shape", RANDOM_UNIFORM_INT_SHAPE}};
    const std::unordered_map<std::string, size_t>& outputMap = {{"y", RANDOM_UNIFORM_INT_Y}};
    int32_t mode = ops::randomCommon::MODE_DEPENDENCY;
    return ops::randomCommon::CommonInferShape(context, inputMap, outputMap, mode);
}
IMPL_OP_INFERSHAPE(RandomUniformInt)
    .InputsDataDependency({RANDOM_UNIFORM_INT_SHAPE})
    .InferShape(InferShapeForRandomUniformInt);
} // namespace ops
