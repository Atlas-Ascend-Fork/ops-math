/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or
 * modify it under the terms and conditions of CANN Open Software License Agreement Version 2.0 (the "License"). Please
 * refer to the License for details. You may not use this file except in compliance with the License. THIS SOFTWARE IS
 * PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
 * NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software
 * repository for the full text of the License.
 */

/*!
 * \file sinh_infershap.cpp
 * \brief sinh infershape
 */

#include "util/shape_util.h"
#include "infershape_elewise_util.h"
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {
static ge::graphStatus InferShape4Sinh(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do SinhInferShapeFunc");
    ge::graphStatus ret = Ops::Base::InferShape4Elewise(context);
    if (ret == ge::GRAPH_SUCCESS) {
        OP_LOGI(context->GetNodeName(), "[InferShape] output shape=%s",
                Ops::Base::ToString(*context->GetOutputShape(0)).c_str());
    }
    return ret;
}

IMPL_OP_INFERSHAPE(Sinh).InferShape(InferShape4Sinh);
} // namespace ops
