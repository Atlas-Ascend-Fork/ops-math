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
 * \file conv1d_long_k_deterministic_proto.h
 * \brief
 */
#ifndef OP_PROTO_CONV1D_LONGK_DETERMINISTIC_PROTO_H_
#define OP_PROTO_CONV1D_LONGK_DETERMINISTIC_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
*@brief k-tap, stride-1, symmetric-zero-padded 1D convolution reduced in fp32 with a
* bitwise-deterministic accumulation order; outputs the raw fp32 accumulator.

* @par Inputs:
* Three inputs:
* x: A 2-D matrix of dtype float16, shape [T, C_in].
* weight: A 2-D tap-major matrix of dtype float16, shape [taps*C_in, C_out].
* bias: A 1-D vector of dtype float32, shape [C_out] (consumed by the composed epilogue, not the GEMM).

* @par Attributes:
* pad: Optional symmetric zero padding, int. Default 0. Must satisfy 0 <= pad <= taps.
* bias_present: Optional flag consumed by the composed epilogue, bool. Default true.

* @par Outputs:
* acc: A 2-D matrix of dtype float32, shape [T, C_out]. The raw fp32 accumulator.

* @par Restrictions:
* Warning: stride is fixed to 1; weight rows must be a multiple of C_in (taps = wRows / C_in).
*/
REG_OP(Conv1dLongKDeterministic)
    .INPUT(x, TensorType({DT_FLOAT16}))
    .INPUT(weight, TensorType({DT_FLOAT16}))
    .INPUT(bias, TensorType({DT_FLOAT}))
    .OUTPUT(acc, TensorType({DT_FLOAT}))
    .ATTR(pad, Int, 0)
    .ATTR(bias_present, Bool, true)
    .OP_END_FACTORY_REG(Conv1dLongKDeterministic)

} // namespace ge
#endif // OP_PROTO_CONV1D_LONGK_DETERMINISTIC_PROTO_H_
