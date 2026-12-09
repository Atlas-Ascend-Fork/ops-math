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
 * \file dsa_random_uniform_graph_infer.cpp
 * \brief DSARandomUniform 算子 InferDataType 推导与注册，推导逻辑见 dsa_random_uniform_graph_infer_internal.h。
 */

#include "dsa_random_uniform_graph_infer_internal.h"

namespace ops {
static ge::graphStatus InferDataTypeForDSARandomUniform(gert::InferDataTypeContext* context)
{
    return dsa_random_uniform_graph_infer_internal::InferDataType(context);
}

IMPL_OP(DSARandomUniform).InferDataType(InferDataTypeForDSARandomUniform);
} // namespace ops
