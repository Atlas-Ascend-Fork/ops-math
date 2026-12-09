/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL2_ACLNN_CONV1D_LONGK_DETERMINISTIC_H_
#define OP_API_INC_LEVEL2_ACLNN_CONV1D_LONGK_DETERMINISTIC_H_

#include "aclnn_util.h"
#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnConv1dLongKDeterministic 的第一段接口，计算 workspace 大小。
 * @domain aclnn_math
 * 算子功能：stride-1、k-tap、对称零填充的 1D 卷积，fp32 逐位确定归约，输出 fp32 累加器。
 * 计算公式：
 * $$ acc[t, co] = \sum_{tap=0}^{k-1}\sum_{ci=0}^{C_{in}-1} x[t+tap-pad, ci]\cdot w[tap\cdot C_{in}+ci, co] $$
 *
 * @param [in] x: 输入，npu device 侧 aclTensor，FLOAT16，ND，维度=2，shape=[T, C_in]。
 * @param [in] weight: 输入，npu device 侧 aclTensor，FLOAT16，ND，维度=2，shape=[taps*C_in, C_out]（tap-major）。
 * @param [in] bias: 输入，npu device 侧 aclTensor，FLOAT，ND，维度=1，shape=[C_out]（本 kernel 不消费，供组合
 * epilogue）。
 * @param [in] pad: 对称零填充大小，int64，须满足 0 <= pad <= taps。
 * @param [in] biasPresent: 是否加 bias，bool（由组合 epilogue 使用）。
 * @param [out] acc: 输出 fp32 累加器，npu device 侧 aclTensor，FLOAT，ND，shape=[T, C_out]。
 * @param [out] workspaceSize: 返回用户需要在 npu device 侧申请的 workspace 大小。
 * @param [out] executor: 返回 op 执行器。
 * @return aclnnStatus: 返回状态码
 */
ACLNN_API aclnnStatus aclnnConv1dLongKDeterministicGetWorkspaceSize(const aclTensor* x, const aclTensor* weight,
                                                                    const aclTensor* bias, int64_t pad,
                                                                    bool biasPresent, aclTensor* acc,
                                                                    uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnConv1dLongKDeterministic 的第二段接口，执行计算。
 * @param [in] workspace: npu device 侧 workspace 起址。
 * @param [in] workspaceSize: workspace 大小，由第一段接口获取。
 * @param [in] executor: op 执行器。
 * @param [in] stream: acl stream 流。
 * @return aclnnStatus: 返回状态码
 */
ACLNN_API aclnnStatus aclnnConv1dLongKDeterministic(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                    const aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_CONV1D_LONGK_DETERMINISTIC_H_
