/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PTA_NPU_OP_API_INC_LEVEL0_OP_ARANGE_OP_H_
#define PTA_NPU_OP_API_INC_LEVEL0_OP_ARANGE_OP_H_

#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/op_executor.h"
#include "op_api/aclnn_check.h"

namespace l0op {
const aclTensor* Arange(const aclScalar* start, const aclScalar* end, const aclScalar* step, const aclTensor* out,
                        const bool isClosed, aclOpExecutor* executor);
} // namespace l0op

namespace op {
inline static bool IsRangeAiCoreSupported(DataType outType)
{
    const auto soc = GetCurrentPlatformInfo().GetSocVersion();
    if (soc == SocVersion::ASCEND910B || soc == SocVersion::ASCEND910_93 || IsRegBase()) {
        return CheckType(outType, {DataType::DT_FLOAT, DataType::DT_INT32, DataType::DT_INT64, DataType::DT_BF16,
                                   DataType::DT_FLOAT16});
    }
    if (soc == SocVersion::ASCEND310B) {
        return CheckType(outType, {DataType::DT_FLOAT, DataType::DT_INT32, DataType::DT_FLOAT16});
    }
    return CheckType(outType, {DataType::DT_FLOAT, DataType::DT_INT32, DataType::DT_INT64, DataType::DT_FLOAT16});
}

inline static double GetClosedRangeLimit(const aclScalar* end)
{
    constexpr double EPS = 1e-13;
    return end->ToDouble() + EPS;
}
} // namespace op

#endif
