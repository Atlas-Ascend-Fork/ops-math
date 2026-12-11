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
 * \file dropout_graph_infer.cpp
 * \brief InferDataType registration of the Dropout operator; the implementation is in
 *        dropout_graph_infer_internal.h. Shape inference is registered in
 *        op_host/dropout_infershape.cpp.
 */
#include "dropout_graph_infer_internal.h"

namespace ops {
static ge::graphStatus InferDataTypeForDropout(gert::InferDataTypeContext* context)
{
    return dropout_graph_infer_internal::InferDataType(context);
}

IMPL_OP(Dropout).InferDataType(InferDataTypeForDropout);
} // namespace ops
