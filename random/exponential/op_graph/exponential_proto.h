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
 * \file exponential_proto.h
 * \brief
 */
#ifndef OPS_MATH_OP_GRAPH_EXPONENTIAL_PROTO_H_
#define OPS_MATH_OP_GRAPH_EXPONENTIAL_PROTO_H_

#include "graph/operator.h"
#include "graph/operator_reg.h"

namespace ge {
/**
*@brief Outputs random values from the Exponential distribution(s) described by rate . \n

*@par Inputs:
*Inputs include:
* @li x: A Tensor. Must be one of the following types: float16, float32, double. \n

*@par Attributes:
*@li lambda: An optional float. Defaults to 1.
*@li seed: An optional int. Defaults to 0.The random number generator is seeded by the given seed.
 Otherwise, it is seeded by a random seed. \n

*@par Outputs:
*y: A Tensor of type dtype float16, float32, double. \n

*@attention Constraints:
*The implementation for Exponential on Ascend uses AICPU, with bad performance.

*@par Third-party framework compatibility
*@li compatible with tensorflow Exponential operator.
*/
#ifndef OPS_PROTO_DEF_EXPONENTIAL
#define OPS_PROTO_DEF_EXPONENTIAL
REG_OP(Exponential)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE}))
    .ATTR(lambda, Float, 1)
    .ATTR(seed, Int, 0)
    .OP_END_FACTORY_REG(Exponential)
#endif
} // namespace ge

#endif // OPS_MATH_OP_GRAPH_EXPONENTIAL_PROTO_H_
