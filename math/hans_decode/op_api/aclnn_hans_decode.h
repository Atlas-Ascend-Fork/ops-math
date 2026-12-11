/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ACLNN_HANS_DECODE_H_
#define ACLNN_HANS_DECODE_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnHansDecode的第一段接口，计算workspace大小并创建执行器。
 * @domain aclnn_math
 * 根据pdf解码压缩数据，并与mantissa重组恢复原始张量。
 * 所有Tensor均位于Device侧，数据格式支持ND，支持非连续的Tensor。
 * mantissa、fixed、var、out的数据类型支持FLOAT16、BFLOAT16、FLOAT32，且须与编码时的原始张量一致。
 * 编码数据须来自同一次HansEncode调用，长度及配对约束详见docs/aclnnHansDecode.md。
 *
 * @param [in] mantissa: 编码产生的尾数部分，对应HansEncode的mantissaOut。
 * @param [in] fixed: 包含元信息的第一段编码数据，对应HansEncode的fixedOut，保持编码时的shape。
 * @param [in] var: fixed未容纳的编码数据，对应HansEncode的varOut，保持编码时的shape。
 * @param [in] pdf: 编码时使用的概率密度分布，数据类型为INT32，shape为(1, 256)。
 * @param [in] reshuff: true表示紧凑布局；false表示分核布局，须与编码时的取值一致。
 * @param [out] out: 解压恢复后的完整张量，元素个数须与编码时的原始张量一致。
 * @param [out] workspaceSize: 返回需要在Device侧申请的workspace字节数。
 * @param [out] executor: 返回包含算子计算流程的执行器。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnHansDecodeGetWorkspaceSize(const aclTensor* mantissa, const aclTensor* fixed,
                                                      const aclTensor* var, const aclTensor* pdf, bool reshuff,
                                                      const aclTensor* out, uint64_t* workspaceSize,
                                                      aclOpExecutor** executor);
/**
 * @brief aclnnHansDecode的第二段接口，执行解码。
 * @param [in] workspace: 在Device侧申请的workspace内存起址。
 * @param [in] workspaceSize: workspace字节数，由aclnnHansDecodeGetWorkspaceSize获取。
 * @param [in] executor: 第一段接口返回的执行器。
 * @param [in] stream: 执行计算的acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnHansDecode(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                      aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_HANS_DECODE_H_
