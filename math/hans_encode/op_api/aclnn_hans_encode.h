/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ACLNN_HANS_ENCODE_H_
#define ACLNN_HANS_ENCODE_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnHansEncode的第一段接口，计算workspace大小并创建执行器。
 * @domain aclnn_math
 * 对inputTensor的指数位所在字节进行可选的PDF统计和无损压缩。
 * 所有Tensor均位于Device侧，数据格式支持ND，支持非连续的Tensor。
 * inputTensor、mantissaOut、fixedOut、varOut的数据类型支持FLOAT16、BFLOAT16、FLOAT32，且必须一致。
 * 输出容量和各产品的约束详见docs/aclnnHansEncode.md。
 *
 * @param [in] inputTensor: 待压缩张量，元素个数N须为64的倍数且不小于32768。
 * @param [in,out] pdfRef: 指数位所在字节的概率密度分布，数据类型为INT32，shape为(1, 256)。
 * @param [in] statistic: true表示根据inputTensor重新统计并写回pdfRef；false表示使用传入的pdfRef。
 * @param [in] reshuff: true表示将各核编码结果重整为紧凑布局；false表示保留分核布局，解码时须取相同值。
 * @param [out] mantissaOut: 尾数部分，字节数须等于N乘以（输入元素字节数-1）。
 * @param [out] fixedOut: 包含元信息的第一段编码输出，至少512字节，须满足对应产品的容量约束。
 * @param [out] varOut: fixedOut未容纳的编码输出，须与fixedOut共同满足对应产品的容量约束。
 * @param [out] workspaceSize: 返回需要在Device侧申请的workspace字节数。
 * @param [out] executor: 返回包含算子计算流程的执行器。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnHansEncodeGetWorkspaceSize(const aclTensor* inputTensor, aclTensor* pdfRef, bool statistic,
                                                      bool reshuff, const aclTensor* mantissaOut,
                                                      const aclTensor* fixedOut, const aclTensor* varOut,
                                                      uint64_t* workspaceSize, aclOpExecutor** executor);
/**
 * @brief aclnnHansEncode的第二段接口，执行编码。
 * @param [in] workspace: 在Device侧申请的workspace内存起址。
 * @param [in] workspaceSize: workspace字节数，由aclnnHansEncodeGetWorkspaceSize获取。
 * @param [in] executor: 第一段接口返回的执行器。
 * @param [in] stream: 执行计算的acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnHansEncode(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                      aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_HANS_ENCODE_H_
