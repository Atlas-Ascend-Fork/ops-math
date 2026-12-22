/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 * Authors (accounts):
 * - Zhou Jiamin <@zhou-jiamin-666>
 * - Su Tonghua <@sutonghua>
 */

/*!
 * \file lin_space_d_infer.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr size_t IDX_IN_NUM = 2;
static constexpr size_t IDX_OUT_OUTPUT = 0;

static ge::graphStatus InferShapeLinSpaceD(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeLinSpaceD");

    auto numTensor = context->GetInputTensor(IDX_IN_NUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, numTensor);
    auto outShape = context->GetOutputShape(IDX_OUT_OUTPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
    OP_CHECK_IF(numTensor->GetDataType() != ge::DT_INT64, OP_LOGE(context->GetNodeName(), "num must be int64."),
                return ge::GRAPH_FAILED);
    const auto* num = numTensor->GetData<int64_t>();
    OP_CHECK_NULL_WITH_CONTEXT(context, num);
    OP_CHECK_IF(*num < 0, OP_LOGE(context->GetNodeName(), "num must be non-negative."), return ge::GRAPH_FAILED);
    outShape->SetDimNum(1);
    outShape->SetDim(0, *num);

    OP_LOGD(context->GetNodeName(), "End to do InferShapeLinSpaceD");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LinSpaceD).InputsDataDependency({IDX_IN_NUM}).InferShape(InferShapeLinSpaceD);
} // namespace ops
