/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef PTA_NPU_OP_API_INC_LEVEL0_OP_COMPLEX_OP_H_
#define PTA_NPU_OP_API_INC_LEVEL0_OP_COMPLEX_OP_H_

#include "opdev/op_executor.h"
#include "opdev/platform.h"

namespace l0op {
const aclTensor* Complex(const aclTensor* real, const aclTensor* imag, op::DataType Tout, aclOpExecutor* executor);

// \brief    判断当前平台是否由 Complex 的 AICore kernel 处理，kernel 分派与 Format 校验共用。
// \return   ascend950 按型号判断；ascend960dt（DAV_9201）、ascend960pr（DAV_9202）按架构判断。
//           ascend350 与 ascend950 同属 DAV_3510 但未使能，按型号区分，保持原 AICPU 路径。
inline bool IsComplexAiCoreSoc()
{
    if (op::GetCurrentPlatformInfo().GetSocVersion() == op::SocVersion::ASCEND950) {
        return true;
    }
    const NpuArch npuArch = op::GetCurrentPlatformInfo().GetCurNpuArch();
    return npuArch == NpuArch::DAV_9201 || npuArch == NpuArch::DAV_9202;
}
} // namespace l0op

#endif // PTA_NPU_OP_API_INC_LEVEL0_OP_COMPLEX_OP_H_
