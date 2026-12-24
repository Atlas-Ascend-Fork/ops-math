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
 * \file multinomial_alias_setup_proto.h
 * \brief
 */
#ifndef OPS_MATH_OP_GRAPH_MULTINOMIAL_ALIAS_SETUP_PROTO_H_
#define OPS_MATH_OP_GRAPH_MULTINOMIAL_ALIAS_SETUP_PROTO_H_

#include "graph/operator.h"
#include "graph/operator_reg.h"

namespace ge {
/**
*@brief Prepares for MultinomialAliasDraw to create a multinomial distribution. \n

*@par Inputs:
*Inputs include:
* @li probs: A Tensor. Must be one of the following types: float, double.
1-D Tensor with shape [num_classes]. \n

*@par Outputs:
*j: A Tensor. Must be one of the following types: int64.
1-D Tensor with shape [num_classes].
*q: A Tensor. Must be one of the following types: float, double.
1-D Tensor with shape [num_classes]. \n

*@attention Constraints:
*The implementation for MultinomialAliasSetup on Ascend uses AICPU, with bad performance.

*@par Third-party framework compatibility
*@li compatible with torch _multinomial_alias_setup operator.
*/
#ifndef OPS_PROTO_DEF_MULTINOMIALALIASSETUP
#define OPS_PROTO_DEF_MULTINOMIALALIASSETUP
REG_OP(MultinomialAliasSetup)
    .INPUT(probs, TensorType({DT_FLOAT, DT_DOUBLE}))
    .OUTPUT(j, TensorType({DT_INT64}))
    .OUTPUT(q, TensorType({DT_FLOAT, DT_DOUBLE}))
    .OP_END_FACTORY_REG(MultinomialAliasSetup)
#endif
} // namespace ge

#endif // OPS_MATH_OP_GRAPH_MULTINOMIAL_ALIAS_SETUP_PROTO_H_
