/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_CUMMAX_PROTO_H
#define OPS_CUMMAX_PROTO_H

#include "graph/operator.h"
#include "graph/operator_reg.h"

namespace ge {
/**
    * @brief Returns a namedtuple (values, indices) where values is the cumulative
    * the cumulative maximum of elements of input in the dimension dim.
    * And indices is the index location of each maximum value found in the dimension dim. \n

    * @par Inputs:
    * One inputs, including:
    * x: A tensor . Must be one of the following types:
    *     float16, float32, int32, uint32, int8, uint8, bfloat16. \n

    * @par Attributes:
    * dim: Axis along which to cummax. \n

    * @par Outputs:
    * @li y: A Tensor with the same type and shape of x's.
    * @li indices: A Tensor with the int32/int64 type and the same shape of x's. \n

    * @par Third-party framework compatibility
    * Compatible with the Pytorch operator Cummax. \n
    */
#ifndef OPS_PROTO_DEF_CUMMAX
#define OPS_PROTO_DEF_CUMMAX
REG_OP(Cummax)
    .INPUT(x, TensorType({TensorType::BasicType(), DT_BF16}))
    .OUTPUT(y, TensorType({TensorType::BasicType(), DT_BF16}))
    .OUTPUT(indices, TensorType::BasicType())
    .REQUIRED_ATTR(dim, Int)
    .OP_END_FACTORY_REG(Cummax)
#endif
} // namespace ge

#endif // OPS_CUMMAX_PROTO_H
