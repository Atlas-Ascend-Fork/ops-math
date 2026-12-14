/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_OP_PROTO_INC_GREATER_H_
#define OPS_OP_PROTO_INC_GREATER_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
*@brief Returns the truth value of (x1 > x2) element-wise. Supports broadcasting operations. \n
*When input is int32 and (x1 - x2) > 2^31 or < -2^31,
*AiCore accuracy is not guaranteed.

*@par Inputs
*Two inputs, including:
* @li x1: An ND Tensor with TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT, DT_INT32, DT_UINT32, DT_INT64, DT_UINT64,
 * DT_INT16, DT_UINT16, DT_INT8, DT_UINT8, DT_DOUBLE, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2}).
* @li x2: An ND Tensor to be compared to "x1", and the data type is the same as "x1".

*@par Outputs
*y: An ND Tensor. Has the bool dtype. True means x1 > x2, false means x1 <= x2.

* @attention Constraints
* Broadcasting is supported. \n

* @par Third-party framework compatibility
* Compatible with the TensorFlow operator Greater. \n

*/
REG_OP(Greater)
    .INPUT(x1, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT, DT_INT32, DT_UINT32, DT_INT64, DT_UINT64, DT_INT16, DT_UINT16,
                           DT_INT8, DT_UINT8, DT_DOUBLE, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2}))
    .INPUT(x2, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT, DT_INT32, DT_UINT32, DT_INT64, DT_UINT64, DT_INT16, DT_UINT16,
                           DT_INT8, DT_UINT8, DT_DOUBLE, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2}))
    .OUTPUT(y, TensorType({DT_BOOL}))
    .OP_END_FACTORY_REG(Greater)

} // namespace ge

#endif // OPS_OP_PROTO_INC_GREATER_H_
