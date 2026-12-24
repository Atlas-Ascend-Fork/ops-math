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
 * \file geometric_proto.h
 * \brief
 */
#ifndef OPS_MATH_OP_GRAPH_GEOMETRIC_PROTO_H_
#define OPS_MATH_OP_GRAPH_GEOMETRIC_PROTO_H_

#include "graph/operator.h"
#include "graph/operator_reg.h"

namespace ge {
/**
*@brief Fills a tensor with elements drawn from the geometric distribution. \n

*@par Inputs:
*x:  A Tensor. Must be one of the following types: float16, float. \n

*@par Attributes:
*@li p: The probability of experimental success in Bernoulli's experiment.
*@li seed: An optional int. Defaults to 0. \n

*@par Outputs:
*y: A Tensor list with same type as "x" . \n

*@par Third-party framework compatibility
*@ Compatible with the Pytorch operator Geometric.
*/
#ifndef OPS_PROTO_DEF_GEOMETRIC
#define OPS_PROTO_DEF_GEOMETRIC
REG_OP(Geometric)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT}))
    .REQUIRED_ATTR(p, Float)
    .ATTR(seed, Int, 0)
    .OP_END_FACTORY_REG(Geometric)
#endif
} // namespace ge

#endif // OPS_MATH_OP_GRAPH_GEOMETRIC_PROTO_H_
