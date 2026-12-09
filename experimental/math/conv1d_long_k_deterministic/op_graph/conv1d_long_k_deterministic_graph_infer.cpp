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
 * \file conv1d_long_k_deterministic_graph_infer.cpp
 * \brief graph-mode dtype inference: acc is always fp32 (see the op declaration).
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {

static ge::graphStatus InferDataTypeConv1dLongKDeterministic(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeConv1dLongKDeterministic");
    context->SetOutputDataType(0, ge::DT_FLOAT);
    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeConv1dLongKDeterministic");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(Conv1dLongKDeterministic).InferDataType(InferDataTypeConv1dLongKDeterministic);

} // namespace ops
