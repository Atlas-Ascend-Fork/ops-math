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
 * \file multinomial_with_replacement_proto.h
 * \brief
 */
#ifndef OPS_MATH_OP_GRAPH_MULTINOMIAL_WITH_REPLACEMENT_PROTO_H_
#define OPS_MATH_OP_GRAPH_MULTINOMIAL_WITH_REPLACEMENT_PROTO_H_

#include "graph/operator.h"
#include "graph/operator_reg.h"

namespace ge {
/**
* @brief Returns a tensor where each row contains numsamples indices sampled from the multinomial distribution. \n

* @par Inputs:
* x:  A Tensor. Must be one of the following types: float16, float, double.
* @li seed:If seed is set to be -1, and offset is set to be 0, the random number
* generator is seeded by a random seed. Otherwise, it is seeded by the given seed.
* @li offset:To avoid seed collision . \n

* @par Attributes:
* @li numsamples: An Required int, number of samples to draw.
* @li replacement: An optional bool, whether to draw with replacement or not. Defaults to false. \n

* @par Outputs:
* y: A Tensor, with type int64 . \n

* @par Third-party framework compatibility
* @ Compatible with the Pytorch operator multinomial.
*/
#ifndef OPS_PROTO_DEF_MULTINOMIALWITHREPLACEMENT
#define OPS_PROTO_DEF_MULTINOMIALWITHREPLACEMENT
REG_OP(MultinomialWithReplacement)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE, DT_BF16}))
    .INPUT(seed, TensorType({DT_INT64}))
    .INPUT(offset, TensorType({DT_INT64}))
    .OUTPUT(y, TensorType({DT_INT64}))
    .REQUIRED_ATTR(numsamples, Int)
    .ATTR(replacement, Bool, false)
    .OP_END_FACTORY_REG(MultinomialWithReplacement)
#endif
} // namespace ge

#endif // OPS_MATH_OP_GRAPH_MULTINOMIAL_WITH_REPLACEMENT_PROTO_H_
