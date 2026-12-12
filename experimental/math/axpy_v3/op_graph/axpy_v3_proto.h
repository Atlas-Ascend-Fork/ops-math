/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 * Authors (accounts):
 * - Zhou Jianhua<@LePenseur>
 * - Su Tonghua <@sutonghua>
 */

/*!
 * \file axpy_v3_proto.h
 * \brief
 */
#ifndef OPS_OP_PROTO_INC_AXPY_V3_H_
#define OPS_OP_PROTO_INC_AXPY_V3_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
*@brief Returns a * x + y.
*@par Inputs:
*Two inputs, including:
* @li x: A NCHW or NHWC Tensor. Must be one of the following types: float32, float16.
* @li y: A NCHW or NHWC Tensor. Must be one of the following types: float32, float16. \n

*@par Attributes:
* @li a: A Float. Scaling factor for x. Defaults to 1.0.

*@par Outputs:
*z: A NCHW or NHWC Tensor. Must be one of the following types: float32, float16.
*@par Third-party framework compatibility
*Compatible with the TensorFlow operator AxpyV3.
*/
REG_OP(AxpyV3)
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16}))
    .INPUT(y, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(z, TensorType({DT_FLOAT, DT_FLOAT16}))
    .ATTR(a, Float, 1.0)
    .OP_END_FACTORY_REG(AxpyV3)

} // namespace ge

#endif // OPS_OP_PROTO_INC_AXPY_V3_H_