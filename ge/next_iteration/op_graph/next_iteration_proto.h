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
 * \file next_iteration_proto.h
 * \brief Definition of the NextIteration operator.
 */
#ifndef NEXT_ITERATION_PROTO_H_
#define NEXT_ITERATION_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
 *@brief Makes the input available to the next iteration .

 *@par Inputs:
 *x: The tensor to be made available to the next iteration.
 *   Must be one of the following types: float16, float32, float64, int8,
 *   int16, int32, int64, uint8, uint16, uint32, uint64, bool . \n

 *@par Outputs:
 *y: A Tensor. Has the same type as "x" . \n

 *@par Third-party framework compatibility
 *Compatible with the TensorFlow operator NextIteration.
 */
#ifndef OPS_PROTO_DEF_NEXTITERATION
#define OPS_PROTO_DEF_NEXTITERATION
REG_OP(NextIteration)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE, DT_INT8, DT_INT16, DT_INT32, DT_INT64, DT_UINT8, DT_UINT16,
                          DT_UINT32, DT_UINT64, DT_BOOL}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE, DT_INT8, DT_INT16, DT_INT32, DT_INT64, DT_UINT8, DT_UINT16,
                           DT_UINT32, DT_UINT64, DT_BOOL}))
    .OP_END_FACTORY_REG(NextIteration)
#endif
} // namespace ge
#endif // NEXT_ITERATION_PROTO_H_
