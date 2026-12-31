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
 * \file strided_slice_assign_v2_proto.h
 * \brief
 */

#ifndef STRIDED_SLICE_ASSIGN_V2_PROTO_H
#define STRIDED_SLICE_ASSIGN_V2_PROTO_H
#include "graph/operator_reg.h"

namespace ge {
/**
* @brief Assigns "value" to the sliced l-value reference of "var".
* The values of "value" are assigned to the positions in the variable. "var"
* that are selected by the slice parameters. The slice parameters "begin, "end",
* "strides", etc. work exactly as in "StridedSlice" . \n

* @par Inputs:
* Five required inputs and one optional input:
* @li var: A mutable ND Tensor of type BasicType.
* Support dtype: [float16, float32, bfloat16, int32, int64, double, int8], Support format: [ND]. \n
* @li input_value: A mutable ND Tensor of type BasicType .
* Support dtype: [float16, float32, bfloat16, int32, int64, double, int8], Support format: [ND]. \n
* @li begin: A mutable ND Tensor of type IndexNumberType.
* Support dtype: [int64], Support format: [ND]. \n
* Specifies the index of the first value to select.
* @li end: A mutable ND Tensor of type IndexNumberType.
* Support dtype: [int64], Support format: [ND]. \n
* Specifies the index of the last value to select.
* @li strides: A mutable ND Tensor of type IndexNumberType.
* Support dtype: [int64], Support format: [ND]. \n
* Specifies the stride to select.
* @li axes: Optional. A mutable ND Tensor of type IndexNumberType.
* Support dtype: [int64], Support format: [ND]. \n
* Specifies the axes to select. Each axis must be in [-dim, dim) with no duplicates.
* When axes is omitted, begin, end and strides apply to the first len(begin) axes of var,
* which is equivalent to axes = [0, 1, ..., len(begin)-1]. The remaining axes use a full slice
* (begin=0, end=dim, strides=1). \n

* @par Outputs:
* var: A mutable Tensor. Has the same type and format as "var" . \n

* @attention Constraints:
* begin, end and strides must have the same length, and the length must not exceed the rank of var.
* When axes is provided, its length must equal the length of begin.
* This operator currently does not support broadcasting. Therefore, the shape
* of "value" must be exactly the shape produced by the slice of "var" . \n

* @see StridedSlice()

* @par Third-party framework compatibility
* @li Compatible with the TensorFlow operator StridedSlice.
*/
REG_OP(StridedSliceAssignV2)
    .INPUT(var, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16, DT_INT32, DT_INT64, DT_DOUBLE, DT_INT8}))
    .INPUT(input_value, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16, DT_INT32, DT_INT64, DT_DOUBLE, DT_INT8}))
    .INPUT(begin, TensorType::IndexNumberType())
    .INPUT(end, TensorType::IndexNumberType())
    .INPUT(strides, TensorType::IndexNumberType())
    .OPTIONAL_INPUT(axes, TensorType::IndexNumberType())
    .OUTPUT(var, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16, DT_INT32, DT_INT64, DT_DOUBLE, DT_INT8}))
    .OP_END_FACTORY_REG(StridedSliceAssignV2)
} // namespace ge
#endif
