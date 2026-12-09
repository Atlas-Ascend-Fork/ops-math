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
 * \file snake_beta_proto.h
 * \brief
 */
#ifndef OP_PROTO_SNAKE_BETA_PROTO_H_
#define OP_PROTO_SNAKE_BETA_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
*@brief SnakeBeta periodic activation used in neural audio codecs:
* y[b,c,t] = x[b,c,t] + inv_beta[c] * sin(alpha[c] * x[b,c,t])^2.

* @par Inputs:
* Three inputs:
* x: A 3-D channel-major tensor of dtype float16, shape [B, C, T].
* alpha: A 1-D vector of dtype float32, shape [C] (per-channel frequency).
* inv_beta: A 1-D vector of dtype float32, shape [C] (per-channel 1/beta amplitude).

* @par Outputs:
* y: A 3-D tensor of dtype float16, shape [B, C, T] (all arithmetic in fp32, single rounding out).

* @par Restrictions:
* Warning: x must be 3-D; alpha/inv_beta length must equal C = x.dim1.
*/
REG_OP(SnakeBeta)
    .INPUT(x, TensorType({DT_FLOAT16}))
    .INPUT(alpha, TensorType({DT_FLOAT}))
    .INPUT(inv_beta, TensorType({DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT16}))
    .OP_END_FACTORY_REG(SnakeBeta)

} // namespace ge
#endif // OP_PROTO_SNAKE_BETA_PROTO_H_
