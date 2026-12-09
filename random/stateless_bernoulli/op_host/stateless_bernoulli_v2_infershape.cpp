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
 * \file stateless_bernoulli_v2_infershape.cpp
 * \brief StatelessBernoulliV2 融合前源算子（BernoulliFusionPass 的 pattern 源）的 infershape 推导
 *        与注册，proto 见 common\inc\op_graph\op_math_proto_extend.h。y.shape 与输入 x 一致（融合规则
 *        以 x 的 shape 构造输出；x 含未知维时按 x 的秩全置未知维，系仓内 CommonInferShape 既有约定
 *        而非逐维拷贝）；InferDataType 推导见 op_graph\stateless_bernoulli_v2_graph_infer.cpp。
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "random/random_common/op_host/random_infershape_base.h"

using namespace ge;
namespace ops {
static constexpr size_t STATELESS_BERNOULLI_V2_X = 0;
static constexpr size_t STATELESS_BERNOULLI_V2_Y = 0;

static graphStatus InferShapeForStatelessBernoulliV2(gert::InferShapeContext* context)
{
    const std::unordered_map<std::string, size_t>& inputMap = {{"x", STATELESS_BERNOULLI_V2_X}};
    const std::unordered_map<std::string, size_t>& outputMap = {{"y", STATELESS_BERNOULLI_V2_Y}};
    int32_t mode = ops::randomCommon::MODE_NO_DEPENDENCY;
    return ops::randomCommon::CommonInferShape(context, inputMap, outputMap, mode);
}
IMPL_OP_INFERSHAPE(StatelessBernoulliV2).InferShape(InferShapeForStatelessBernoulliV2);
} // namespace ops
