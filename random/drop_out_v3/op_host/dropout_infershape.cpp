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
 * \file dropout_infershape.cpp
 * \brief InferShape registration of the Dropout operator (the GE type mapped from ONNX Dropout,
 *        whose proto is provided by libopsproto.so in the CANN package): y has the same shape as
 *        x; when x contains unknown dims, all dims of the output rank are set to unknown,
 *        following the CommonInferShape convention. InferDataType is registered in
 *        op_graph/dropout_graph_infer.cpp; unit test is in tests/ut/op_host/test_dropout_infershape.cpp.
 */
#include <cstddef>
#include <string>
#include <unordered_map>

#include "register/op_impl_registry.h"
#include "random/random_common/op_host/random_infershape_base.h"
using namespace ge;
namespace ops {
static constexpr size_t X_INPUT_IDX = 0U;
static constexpr size_t Y_OUTPUT_IDX = 0U;

static graphStatus InferShapeDropout(gert::InferShapeContext* context)
{
    const std::unordered_map<std::string, size_t>& requiredInputMap = {{"x", X_INPUT_IDX}};
    const std::unordered_map<std::string, size_t>& outputMap = {{"y", Y_OUTPUT_IDX}};
    int32_t mode = ops::randomCommon::MODE_NO_DEPENDENCY;
    return ops::randomCommon::CommonInferShape(context, requiredInputMap, outputMap, mode);
}
IMPL_OP_INFERSHAPE(Dropout).InferShape(InferShapeDropout);

} // namespace ops
