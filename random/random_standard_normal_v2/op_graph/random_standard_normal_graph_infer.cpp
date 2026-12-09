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
 * \file random_standard_normal_graph_infer.cpp
 * \brief RandomStandardNormal 融合前源算子的 InferDataType 推导与注册，推导逻辑见
 *        random_standard_normal_graph_infer_internal.h。
 */

#include "random_standard_normal_graph_infer_internal.h"

namespace ops {
static ge::graphStatus InferDataTypeForRandomStandardNormal(gert::InferDataTypeContext* context)
{
    return random_standard_normal_graph_infer_internal::InferDataType(context);
}

IMPL_OP(RandomStandardNormal).InferDataType(InferDataTypeForRandomStandardNormal);
} // namespace ops
