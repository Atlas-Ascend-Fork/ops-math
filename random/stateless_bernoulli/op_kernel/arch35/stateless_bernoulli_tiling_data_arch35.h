/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef STATELESS_BERNOULLI_TILING_DATA_ARCH35_H
#define STATELESS_BERNOULLI_TILING_DATA_ARCH35_H

#include <sstream>
// 基类头文件按编译上下文选择可解析路径：host/UT 从源码树解析（三级路径），
// kernel 二进制构建从 staging 目录解析（二级路径，源码平铺于 <build>/impl/<op>/）
#if __has_include("../../../random_common/op_kernel/arch35/random_simd_tiling_data_arch35.h")
#include "../../../random_common/op_kernel/arch35/random_simd_tiling_data_arch35.h"
#else
#include "../../random_common/arch35/random_simd_tiling_data_arch35.h"
#endif

// StatelessBernoulli SIMD tiling data：基础调度字段全部由 RandomSimdTilingDataBase 承担
// （标量语义大 tensor 走 split 分块，块表不随 tiling data 下发、由 kernel 重算），
// 派生类仅保留张量语义的 prob 广播段表（外→内序、左对齐紧凑写入）。
// 标量语义（tilingKey=100）不消费段表，保持全 0；语义模式由 tilingKey 编码
// （100=标量交织 / 101=张量非广播 / 102=张量广播），不落独立字段。
// seed/offset/prob 值均由 kernel 侧从 GM 读取，tiling 仅做校验。
class StatelessBernoulliSimdTilingData : public RandomSimdTilingDataBase {
public:
    static constexpr int32_t MAX_BROADCAST_DIMS = 8; // probSizes/probStrides 定长

    int64_t probDims = 0;                          // 段数（合并连续轴后，外→内序）
    int64_t probSizes[MAX_BROADCAST_DIMS] = {0};   // 各段元素数（输出域坐标）
    int64_t probStrides[MAX_BROADCAST_DIMS] = {0}; // 各段 prob 元素步长（广播段为 0）

    std::string DumpTilingInfo() const
    {
        std::ostringstream info;
        info << RandomSimdTilingDataBase::DumpTilingInfo() << ", probDims: " << probDims << ", probSizes: [";
        for (int32_t i = 0; i < MAX_BROADCAST_DIMS; ++i) {
            info << probSizes[i];
            if (i < MAX_BROADCAST_DIMS - 1) {
                info << ", ";
            }
        }
        info << "], probStrides: [";
        for (int32_t i = 0; i < MAX_BROADCAST_DIMS; ++i) {
            info << probStrides[i];
            if (i < MAX_BROADCAST_DIMS - 1) {
                info << ", ";
            }
        }
        info << "]";
        return info.str();
    }
};

#endif // STATELESS_BERNOULLI_TILING_DATA_ARCH35_H
