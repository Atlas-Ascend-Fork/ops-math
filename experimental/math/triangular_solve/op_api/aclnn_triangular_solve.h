/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_API_INC_TRIANGULAR_SOLVE_H_
#define OP_API_INC_TRIANGULAR_SOLVE_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Plan a batched triangular solve and return its workspace requirement.
 * @domain aclnn_math
 * @param [in] self Right-hand sides of shape (..., m, n).
 * @param [in] A Square coefficient matrices of shape (..., m, m). Batch axes must broadcast with self.
 * @param [in] upper Select the upper triangle when true and the lower triangle otherwise.
 * @param [in] transpose Solve with the transpose of the selected triangle.
 * @param [in] unitriangular Treat the diagonal as ones for FLOAT or BF16.
 * @param [out] xOut Solutions with the broadcast batch dimensions and trailing dimensions (m, n).
 * @param [out] mOut Optional copy of the original broadcast matrices, including unused entries.
 * @param [out] workspaceSize Required device memory in bytes.
 * @param [out] executor Execution plan for aclnnTriangularSolve.
 * @return ACLNN status.
 */
ACLNN_API aclnnStatus aclnnTriangularSolveGetWorkspaceSize(const aclTensor* self, const aclTensor* A, bool upper,
                                                           bool transpose, bool unitriangular, aclTensor* xOut,
                                                           aclTensor* mOut, uint64_t* workspaceSize,
                                                           aclOpExecutor** executor);

/**
 * @brief Execute the triangular solve on the supplied stream.
 * @param [in] workspace Device buffer allocated for the plan.
 * @param [in] workspaceSize Buffer size in bytes.
 * @param [in] executor Plan from aclnnTriangularSolveGetWorkspaceSize.
 * @param [in] stream Execution stream.
 * @return ACLNN status.
 */
ACLNN_API aclnnStatus aclnnTriangularSolve(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                           aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_TRIANGULAR_SOLVE_H_
