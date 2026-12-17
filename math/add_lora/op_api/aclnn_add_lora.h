/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL2_ACLNN_ADD_LORA_H_
#define OP_API_INC_LEVEL2_ACLNN_ADD_LORA_H_

#include "aclnn_util.h"
#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnAddLora的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_math
 * 算子功能：将输入x按索引indices与对应的weightA、weightB相乘，结果乘以scale后累加到输入y上并输出。
 * 计算公式：
 * $$ out[:, yOffset:yOffset+ySliceSize] = y[:, yOffset:yOffset+ySliceSize] + scale * ((x \cdot weightA[indices,
 * layerIdx]) \cdot weightB[indices, layerIdx]) $$
 *
 * @param [in] y: 待累加更新的张量，device侧的aclTensor，shape为2维[B, H3]，
 * 数据类型支持FLOAT16，数据格式支持ND，不支持空Tensor。
 * @param [in] x: 分组前的输入张量，device侧的aclTensor，shape为2维[B, H1]，第一维与y一致，
 * 数据类型支持FLOAT16，数据格式支持ND，不支持空Tensor。
 * @param [in] weightB: 第二个权重矩阵，device侧的aclTensor，shape为4维[W, L, H2, R]，
 * 数据类型支持FLOAT16，数据格式支持ND，不支持空Tensor。
 * @param [in] indices: x的分组索引，device侧的aclTensor，shape为1维[B]，
 * 数据类型支持INT32，数据格式支持ND，不支持空Tensor。
 * @param [in] weightAOptional: 第一个权重矩阵，可选，device侧的aclTensor，shape为4维[W, L, R, H1]，
 * 为空时跳过第一个矩阵乘，数据类型支持FLOAT16，数据格式支持ND。
 * @param [in] layerIdx: 层数索引，host侧的int64_t，需小于weightB的第二维L。
 * @param [in] scale: 缩放系数，host侧的double。
 * @param [in] yOffset: y更新时的偏移量，host侧的int64_t，需小于y的第二维H3。
 * @param [in] ySliceSize: y更新时的范围，host侧的int64_t，需小于等于y的第二维H3。
 * @param [out] out: 输出张量，device侧的aclTensor，数据类型支持FLOAT16，数据格式支持ND，shape与y一致。
 * @param [out] workspaceSize: 返回需要在Device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含了算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnAddLoraGetWorkspaceSize(const aclTensor* y, const aclTensor* x, const aclTensor* weightB,
                                                   const aclTensor* indices, const aclTensor* weightAOptional,
                                                   int64_t layerIdx, double scale, int64_t yOffset, int64_t ySliceSize,
                                                   const aclTensor* out, uint64_t* workspaceSize,
                                                   aclOpExecutor** executor);

/**
 * @brief aclnnAddLora的第二段接口，用于执行计算。
 * @param [in] workspace: 在Device侧申请的workspace内存地址。
 * @param [in] workspaceSize: 在Device侧申请的workspace大小，由第一段接口aclnnAddLoraGetWorkspaceSize获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: 指定执行任务的Stream。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnAddLora(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                   aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_ADD_LORA_H_
