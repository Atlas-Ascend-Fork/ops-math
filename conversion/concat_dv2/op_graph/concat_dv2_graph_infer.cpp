/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
static ge::graphStatus InferDataTypeForConcatDV2(gert::InferDataTypeContext* context)
{
    const auto* inputDesc = context->GetDynamicInputDesc(0, 0);
    if (inputDesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(Ops::Base::GetOpInfo(context->GetNodeName()), "x");
        return ge::GRAPH_FAILED;
    }
    return context->SetOutputDataType(0, inputDesc->GetDataType());
}

IMPL_OP(ConcatDV2).InferDataType(InferDataTypeForConcatDV2);
} // namespace ops
