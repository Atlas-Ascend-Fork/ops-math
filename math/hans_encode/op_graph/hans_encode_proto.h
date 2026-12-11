/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file hans_encode_proto.h
 * \brief
 */
#ifndef OP_PROTO_HANS_ENCODE_PROTO_H_
#define OP_PROTO_HANS_ENCODE_PROTO_H_
#include "graph/operator_reg.h"

namespace ge {

/**
 * @brief Losslessly compress the exponent bits of the input tensor.
 *
 * @par Inputs:
 * Two inputs, including:
 * @li input_tensor: A continuous tensor to be compressed. Number of elements must be a multiple of 64 and at least
 * 32768. Must be one of the following types: bfloat16, float16, float32.
 * @li pdf: A tensor of type int32, with shape(1, 256). Exponential bit frequency distribution of input tensor.
 *
 * @par Attributes:
 * @li statistic: An optional bool, specifying whether to compute the statistic PDF.
 * True: use the online statistical pdf;
 * False: use the input pdf. Defaults to false.
 * @li reshuff: An optional bool, specifying whether to reshuffle the per-core compression results in memory.
 * True: compact the per-core results; false: preserve the unreshuffled per-core layout. Defaults to false.
 * The decoder must use the same reshuff value as the encoder.
 *
 * @attention Constraints:
 * The mantissa tensor must contain exactly (B - 1) * N bytes, where N is the input element count
 * and B is the input element width in bytes. The fixed tensor must contain at least 512 bytes.
 * On Atlas A2/A3, fixed bytes + var bytes must be at least U = N + N / 64 + 8448 * C + 512,
 * where C = min(floor(N / 32768), available AIV cores). If reshuff is true, fixed bytes alone
 * must be at least U. Ascend 950 uses separate per-core capacity rules; see
 * math/hans_encode/tests/README.md (Ascend 950 output capacity).
 *
 * @par Outputs:
 * @li pdf: An int32 tensor specifying the exponential bit frequency distribution of the input tensor,
 * valid when statistic is true.
 * @li mantissa: Mantissa output. The type must be the same as input_tensor.
 * @li fixed: Compress output part 1. The type must be the same as input_tensor.
 * @li var: Compress output part 2. The type must be the same as input_tensor.
 *
 * @par Third-party framework compatibility
 * Compatible with the PyTorch operator HansEncode.
 */
REG_OP(HansEncode)
    .INPUT(input_tensor, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .INPUT(pdf, TensorType({DT_INT32}))
    .OUTPUT(pdf, TensorType({DT_INT32}))
    .OUTPUT(mantissa, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(fixed, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(var, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .ATTR(statistic, Bool, false)
    .ATTR(reshuff, Bool, false)
    .OP_END_FACTORY_REG(HansEncode)

} // namespace ge

#endif // OP_PROTO_HANS_ENCODE_PROTO_H_
