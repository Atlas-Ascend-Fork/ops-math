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
 * - Tu Yuanhang <@TuYHAAAAAA>
 * - Su Tonghua <@sutonghua>
 */

/*!
 * \file invert_v2_proto.h
 * \brief
 */
#ifndef OPS_OP_PROTO_INC_INVERTV2_H_
#define OPS_OP_PROTO_INC_INVERTV2_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
*@brief Returns invert (x)
*@par Inputs:
*Two inputs, including:
* @li x1: A NCHW or NHWC Tensor. Must be one of the following types: DT_INT16，DT_UINT16.

*@par Outputs:
*y: A NCHW or NHWC Tensor. Must be one of the following types: DT_INT16，DT_UINT16.
*@par Third-party framework compatibility
*Compatible with the TensorFlow operator InvertV2.
*/
REG_OP(InvertV2)
    .INPUT(x1, TensorType({DT_INT16, DT_UINT16}))
    .OUTPUT(y, TensorType({DT_INT16, DT_UINT16}))
    .OP_END_FACTORY_REG(InvertV2)

} // namespace ge

#endif // OPS_OP_PROTO_INC_INVERTV2_H_