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
#include <string>

#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {
constexpr int64_t INPUT_X_INDEX = 0;
constexpr int64_t OUTPUT_Y_INDEX = 0;
constexpr size_t MAX_RANK = 8;

static ge::graphStatus InferShapeCumulativeLogsumexp(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(INPUT_X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    gert::Shape* yShape = context->GetOutputShape(OUTPUT_Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    // x 不支持标量，且 rank 不得超过 FORMAT_ND 上限 8（README 声明不支持标量、shape 支持 1-8 维）。
    const size_t xDimNum = xShape->GetDimNum();
    OP_CHECK_IF(xDimNum == 0 || xDimNum > MAX_RANK,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(xDimNum).c_str(),
                                                         "x rank must be in [1, 8]"),
                return ge::GRAPH_FAILED);

    yShape->SetDimNum(xDimNum);
    for (size_t i = 0; i < xDimNum; ++i) {
        yShape->SetDim(i, xShape->GetDim(i));
    }
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(CumulativeLogsumexp).InferShape(InferShapeCumulativeLogsumexp);
} // namespace ops
