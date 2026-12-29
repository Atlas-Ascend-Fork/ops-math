/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_MATH_AICPU_PAD_V3_UTILS_H
#define OPS_MATH_AICPU_PAD_V3_UTILS_H
#include <cstdint>

namespace aicpu {
namespace PadV3Utils {
constexpr int64_t PADS_PER_AXIS = 2;
constexpr int64_t FIRST_SPATIAL_AXIS = 2;
constexpr int64_t NON_SPATIAL_PADS = FIRST_SPATIAL_AXIS * PADS_PER_AXIS;
constexpr const char* MODE_ATTR = "mode";
constexpr const char* PADDINGS_CONTIGUOUS_ATTR = "paddings_contiguous";
constexpr const char* ACLNN_PADDINGS_CONTIGUOUS_ATTR = "paddingsContiguous";
constexpr const char* CONSTANT_MODE = "constant";
constexpr const char* EDGE_MODE = "edge";
constexpr const char* REFLECT_MODE = "reflect";

} // namespace PadV3Utils
} // namespace aicpu
#endif
