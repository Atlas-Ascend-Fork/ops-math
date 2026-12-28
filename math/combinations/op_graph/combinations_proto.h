/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_COMBINATIONS_PROTO_H
#define OPS_COMBINATIONS_PROTO_H

#include "graph/operator.h"
#include "graph/operator_reg.h"

namespace ge {
/**
*@brief Compute combinations of length of the given tensor.

*@par Inputs:
*x:  A list of 1D Tensor objects.

*@par Attributes:
*@li r: An optional int indicates number of elements to combine. Defaults to 2.
*@li with_replacement: An optional bool indicates whether to allow duplication
*in combination. Defaults to "False".

*@par Outputs:
*y: A Tensor list with same type as "x" .

*@par Third-party framework compatibility
*@ Compatible with the Pytorch operator Combinations.
*/
#ifndef OPS_PROTO_DEF_COMBINATIONS
#define OPS_PROTO_DEF_COMBINATIONS
REG_OP(Combinations)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
    .ATTR(r, Int, 2)
    .ATTR(with_replacement, Bool, false)
    .OP_END_FACTORY_REG(Combinations)
#endif
} // namespace ge

#endif // OPS_COMBINATIONS_PROTO_H
