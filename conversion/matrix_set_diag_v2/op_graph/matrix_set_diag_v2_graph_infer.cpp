/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {
static ge::graphStatus MatrixSetDiagV2InferDataTypeFunc(gert::InferDataTypeContext* context)
{
    auto inputDtype = context->GetInputDataType(0);
    OP_LOGD(context, "input dtype: %s", Ops::Base::ToString(inputDtype).c_str());
    auto diagDtype = context->GetInputDataType(1);
    OP_CHECK_IF(inputDtype != diagDtype,
                OP_LOGE(context->GetNodeName(),
                        "input and diag datatypes must be the same, but got input [%s] and "
                        "diag [%s]",
                        Ops::Base::ToString(inputDtype).c_str(), Ops::Base::ToString(diagDtype).c_str()),
                return ge::GRAPH_FAILED);

    context->SetOutputDataType(0, inputDtype);
    OP_LOGD(context, "MatrixSetDiagV2InferDataTypeFunc end");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(MatrixSetDiagV2).InferDataType(MatrixSetDiagV2InferDataTypeFunc);
} // namespace ops
