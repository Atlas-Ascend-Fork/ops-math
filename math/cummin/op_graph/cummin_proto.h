/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_CUMMIN_PROTO_H
#define OPS_CUMMIN_PROTO_H

#include "graph/operator.h"
#include "graph/operator_reg.h"

namespace ge {
/**
    * @brief Returns a namedtuple (values, indices) where values is the cumulative
    * the cumulative minimum of elements of input in the dimension dim.
    * And indices is the index location of each maximum value found in the dimension dim. \n

    * @par Inputs:
    * One inputs, including:
    * x: A tensor . Must be one of the types in BasicType:
    complex128, complex64, double, float32, float16, int16, int32, int64, int8, qint16,
    qint32, qint8, quint16, quint8, quint16, uint32, uint64, uint8, bfloat16, complex32.

    * @par Attributes:
    * axis: Axis along which to cummin. \n

    * @par Outputs:
    * @li y: A Tensor with the same type and shape of x's. Must be one of the types in BasicType:
    complex128, complex64, double, float32, float16, int16, int32, int64, int8, qint16,
    qint32, qint8, quint16, quint8, quint16, uint32, uint64, uint8, bfloat16, complex32.
    * @li indices: A Tensor with the int32 type and the same shape of x's. Must be one of the types in BasicType:
    complex128, complex64, double, float32, float16, int16, int32, int64, int8, qint16,
    qint32, qint8, quint16, quint8, quint16, uint32, uint64, uint8, bfloat16, complex32.

    * @par Third-party framework compatibility
    * Compatible with the Pytorch operator Cummin. \n
    */
#ifndef OPS_PROTO_DEF_CUMMIN
#define OPS_PROTO_DEF_CUMMIN
REG_OP(Cummin)
    .INPUT(x, TensorType::BasicType())
    .OUTPUT(y, TensorType::BasicType())
    .OUTPUT(indices, TensorType::BasicType())
    .REQUIRED_ATTR(axis, Int)
    .OP_END_FACTORY_REG(Cummin)
#endif
} // namespace ge

#endif // OPS_CUMMIN_PROTO_H
