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
 * \file masked_fill_graph_infer.cpp
 * \brief masked_fill operater graph infer resource
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {
static constexpr size_t IDX_INPUT_X = 0;
static constexpr size_t IDX_OUT_OUTPUT = 0;

static graphStatus InferDataTypeMaskedFill(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "InferDataTypeMaskedFill enter");
    context->SetOutputDataType(IDX_OUT_OUTPUT, context->GetInputDesc(IDX_INPUT_X)->GetDataType());
    OP_LOGD(context->GetNodeName(), "InferDataTypeMaskedFill end");
    return GRAPH_SUCCESS;
}
IMPL_OP(MaskedFill).InferDataType(InferDataTypeMaskedFill);

}; // namespace ops
