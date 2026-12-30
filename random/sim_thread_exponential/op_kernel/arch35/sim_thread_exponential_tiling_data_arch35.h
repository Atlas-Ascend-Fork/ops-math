/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SIM_THREAD_EXPONENTIAL_TILING_DATA_ARCH35_H
#define SIM_THREAD_EXPONENTIAL_TILING_DATA_ARCH35_H

#include <sstream>
// 基类头文件按编译上下文选择可解析路径：host/UT 从源码树解析（三级路径），
// kernel 二进制构建从 staging 目录解析（二级路径，源码平铺于 <build>/impl/<op>/）
#if __has_include("../../../random_common/op_kernel/arch35/random_simd_tiling_data_arch35.h")
#include "../../../random_common/op_kernel/arch35/random_simd_tiling_data_arch35.h"
#else
#include "../../random_common/arch35/random_simd_tiling_data_arch35.h"
#endif

class SimThreadExponentialSimdTilingData : public RandomSimdTilingDataBase {
public:
    int64_t seed = 0;
    int64_t offset = 0;
    float lambd = 1.0f;

    std::string DumpTilingInfo() const
    {
        std::ostringstream info;
        info << RandomSimdTilingDataBase::DumpTilingInfo() << ", seed: " << seed << ", offset: " << offset
             << ", lambd: " << lambd;
        return info.str();
    }
};

#endif // SIM_THREAD_EXPONENTIAL_TILING_DATA_ARCH35_H
