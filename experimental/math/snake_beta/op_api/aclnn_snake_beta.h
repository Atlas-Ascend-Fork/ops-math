/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL2_ACLNN_SNAKE_BETA_H_
#define OP_API_INC_LEVEL2_ACLNN_SNAKE_BETA_H_

#include "aclnn_util.h"
#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnSnakeBeta 的第一段接口，计算 workspace 大小。
 * @domain aclnn_math
 * 算子功能：SnakeBeta 周期激活（神经音频编解码器），通道主序 [B, C, T]，逐通道标量 alpha/inv_beta。
 * 计算公式：
 * $$ y[b, c, t] = x[b, c, t] + inv\_beta[c]\cdot \sin(alpha[c]\cdot x[b, c, t])^2 $$
 *
 * @param [in] x: 输入，npu device 侧 aclTensor，FLOAT16，ND，维度=3，shape=[B, C, T]。
 * @param [in] alpha: 频率参数，npu device 侧 aclTensor，FLOAT，ND，维度=1，shape=[C]。
 * @param [in] invBeta: 幅度参数（1/beta），npu device 侧 aclTensor，FLOAT，ND，维度=1，shape=[C]。
 * @param [out] y: 输出，npu device 侧 aclTensor，FLOAT16，ND，shape=[B, C, T]。
 * @param [out] workspaceSize: 返回需在 npu device 侧申请的 workspace 大小。
 * @param [out] executor: 返回 op 执行器。
 * @return aclnnStatus: 返回状态码
 */
ACLNN_API aclnnStatus aclnnSnakeBetaGetWorkspaceSize(const aclTensor* x, const aclTensor* alpha,
                                                     const aclTensor* invBeta, aclTensor* y, uint64_t* workspaceSize,
                                                     aclOpExecutor** executor);

/**
 * @brief aclnnSnakeBeta 的第二段接口，执行计算。
 * @param [in] workspace: npu device 侧 workspace 起址。
 * @param [in] workspaceSize: workspace 大小，由第一段接口获取。
 * @param [in] executor: op 执行器。
 * @param [in] stream: acl stream 流。
 * @return aclnnStatus: 返回状态码
 */
ACLNN_API aclnnStatus aclnnSnakeBeta(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                     const aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_SNAKE_BETA_H_
