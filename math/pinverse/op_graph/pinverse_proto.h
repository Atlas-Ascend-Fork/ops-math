/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_PINVERSE_PROTO_H
#define OPS_PINVERSE_PROTO_H

#include "graph/operator.h"
#include "graph/operator_reg.h"

namespace ge {
/**
* @brief  Computes the generalized inverse of any matrix.

* @par Inputs:
* @li x: input matrix. Must be one of the following types:
*     double, float. \n

* @par Attributes:
* @li rcond: An optional float >= 0 or inf. Defaults to 1e-15. \n

* @par Outputs:
* y: A Tensor with the same type and shape of x's transpose. \n

*/
#ifndef OPS_PROTO_DEF_PINVERSE
#define OPS_PROTO_DEF_PINVERSE
REG_OP(Pinverse)
    .INPUT(x, TensorType({DT_FLOAT, DT_DOUBLE}))
    .OUTPUT(y, TensorType({DT_FLOAT, DT_DOUBLE}))
    .ATTR(rcond, Float, 1e-15f)
    .OP_END_FACTORY_REG(Pinverse)
#endif
} // namespace ge

#endif // OPS_PINVERSE_PROTO_H
