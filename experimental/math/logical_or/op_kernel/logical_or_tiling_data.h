/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file logical_or_tiling_data.h
 * \brief tiling data struct
 */

#ifndef LOGICAL_OR_TILING_DATA_H
#define LOGICAL_OR_TILING_DATA_H

#include <cstdint>

constexpr uint32_t LOGICAL_OR_MAX_DIMS = 8;

struct LogicalOrTilingData {
    uint64_t totalLength;
    uint64_t blockLength;
    uint32_t tileLength;
    uint32_t rank;
    // Innermost dimension first. A zero stride reuses the same input element along that axis.
    uint64_t shape[LOGICAL_OR_MAX_DIMS];
    uint64_t x1Stride[LOGICAL_OR_MAX_DIMS];
    uint64_t x2Stride[LOGICAL_OR_MAX_DIMS];
};
#endif // LOGICAL_OR_TILING_DATA_H
