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
 * \file multinomial_alias_draw_proto.h
 * \brief
 */
#ifndef OPS_MATH_OP_GRAPH_MULTINOMIAL_ALIAS_DRAW_PROTO_H_
#define OPS_MATH_OP_GRAPH_MULTINOMIAL_ALIAS_DRAW_PROTO_H_

#include "graph/operator.h"
#include "graph/operator_reg.h"

namespace ge {
/**
*@brief Creates a multinomial distribution.

*@par Inputs:
*Inputs include:
* @li q: A Tensor. Must be one of the following types: float, double.
1-D Tensor with shape [num_classes].
* @li j: A Tensor. Must be one of the following types: int64.
1-D Tensor with shape [num_classes].
* @li num_samples: A Tensor of type int32. 0-D. Number of independent samples to draw for each row slice . \n

*@par Attributes:
*@li output_dtype: An optional type from: int32, int64. Defaults to int64.
*@li seed: An optional int. Defaults to 0.
*@li seed2: An optional int. Defaults to 0. \n

*@par Outputs:
*y: A Tensor of type int32 or int64. \n

*@attention Constraints:
*The implementation for MultinomialAliasDraw on Ascend uses AICPU, with bad performance.

*@par Third-party framework compatibility
*@li compatible with torch _multinomial_alias_draw operator.
*/
#ifndef OPS_PROTO_DEF_MULTINOMIALALIASDRAW
#define OPS_PROTO_DEF_MULTINOMIALALIASDRAW
REG_OP(MultinomialAliasDraw)
    .INPUT(q, TensorType({DT_FLOAT, DT_DOUBLE}))
    .INPUT(j, TensorType({DT_INT64}))
    .OUTPUT(y, TensorType({DT_INT64}))
    .REQUIRED_ATTR(num_samples, Int)
    .ATTR(seed, Int, 0)
    .OP_END_FACTORY_REG(MultinomialAliasDraw)
#endif
} // namespace ge

#endif // OPS_MATH_OP_GRAPH_MULTINOMIAL_ALIAS_DRAW_PROTO_H_
