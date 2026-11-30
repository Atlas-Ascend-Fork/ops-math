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
 * \file test_sort_with_index_tiling_arch22.cpp
 * \brief SortWithIndex 算子 arch22(A2/A3) Tiling 测试用例。
 *
 * 覆盖 UB 内短行和整行归并、GM 协作归并、单核四段流式归并、四核分窗归并、
 * 三核前缀和长尾归并以及多块基数排序。校验 tilingKey 和算法 workspace。
 */

#include "../../../../op_host/arch22/sort_with_index_tiling_arch22.h"

#include <iostream>
#include <vector>

#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using ge::DT_BF16;
using ge::DT_FLOAT16;
using ge::DT_INT32;
using ge::FORMAT_ND;

namespace {
constexpr uint64_t A2_VECTOR_CORES = 40;
constexpr uint64_t A2_UB_BYTES = 196352;

class SortWithIndexTilingArch22Test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SortWithIndexTilingArch22Test SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "SortWithIndexTilingArch22Test TearDown" << std::endl; }

    // 构造末轴稳定排序的 arch22 tiling 上下文。
    static gert::TilingContextPara MakePara(int64_t rows, int64_t cols, ge::DataType dtype, bool descending,
                                            optiling::SortWithIndexCompileInfoA2* compileInfo)
    {
        compileInfo->core_num = static_cast<uint32_t>(A2_VECTOR_CORES);
        compileInfo->ub_size = A2_UB_BYTES;
        compileInfo->sys_workspace_size = 0;
        gert::StorageShape inShape({rows, cols}, {rows, cols});
        gert::StorageShape outShape({rows, cols}, {rows, cols});
        return gert::TilingContextPara("SortWithIndex",
                                       {
                                           {inShape, dtype, FORMAT_ND},
                                           {inShape, DT_INT32, FORMAT_ND},
                                       },
                                       {
                                           {outShape, dtype, FORMAT_ND},
                                           {outShape, DT_INT32, FORMAT_ND},
                                       },
                                       {
                                           {"axis", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)},
                                           {"descending", Ops::Math::AnyValue::CreateFrom<bool>(descending)},
                                           {"stable", Ops::Math::AnyValue::CreateFrom<bool>(true)},
                                       },
                                       compileInfo, A2_VECTOR_CORES, A2_UB_BYTES,
                                       sizeof(optiling::SortWithIndexTilingDataA2));
    }

    static void CheckTiling(const gert::TilingContextPara& para, int64_t expectedKey, int64_t expectedWorkspace)
    {
        TilingInfo tiling;
        ASSERT_TRUE(ExecuteTiling(para, tiling));
        EXPECT_EQ(tiling.tilingKey, expectedKey);
        EXPECT_EQ(tiling.workspaceSizes, std::vector<int64_t>{expectedWorkspace});
    }
};
} // namespace

// 短行：排序轴不超过 MERGE_AXIS_LIMIT，走 UB 内局部归并。
TEST_F(SortWithIndexTilingArch22Test, tiling_short_row_fp16)
{
    optiling::SortWithIndexCompileInfoA2 compileInfo;
    auto para = MakePara(4, 128, DT_FLOAT16, false, &compileInfo);
    CheckTiling(para, 4, 0);
}

// UB 内整行排序（Sort32 + 归并），多行批处理。
TEST_F(SortWithIndexTilingArch22Test, tiling_whole_row_fp16)
{
    optiling::SortWithIndexCompileInfoA2 compileInfo;
    auto para = MakePara(8, 4096, DT_FLOAT16, true, &compileInfo);
    CheckTiling(para, 6, 0);
}

// 两核协作处理一行，使用 Key 8 GM 归并。
TEST_F(SortWithIndexTilingArch22Test, tiling_gm_merge_bf16)
{
    optiling::SortWithIndexCompileInfoA2 compileInfo;
    auto para = MakePara(14, 12288, DT_BF16, false, &compileInfo);
    CheckTiling(para, 8, 2752512);
}

// 三核分别对三个段排序，再归并前缀和长尾。
TEST_F(SortWithIndexTilingArch22Test, tiling_three_prefix_bf16)
{
    optiling::SortWithIndexCompileInfoA2 compileInfo;
    auto para = MakePara(9, 12288, DT_BF16, false, &compileInfo);
    CheckTiling(para, 11, 1769472);
}

// 13 个三核协作组使用 39 核。
TEST_F(SortWithIndexTilingArch22Test, tiling_three_prefix_13rows_bf16)
{
    optiling::SortWithIndexCompileInfoA2 compileInfo;
    auto para = MakePara(13, 12288, DT_BF16, true, &compileInfo);
    CheckTiling(para, 11, 2555904);
}

// 每行分配一核，由单核完成四段流式归并。
TEST_F(SortWithIndexTilingArch22Test, tiling_stream_15360_fp16)
{
    optiling::SortWithIndexCompileInfoA2 compileInfo;
    auto para = MakePara(21, 15360, DT_FLOAT16, false, &compileInfo);
    CheckTiling(para, 9, 3870720);
}

// 四核各排一段，末级四路分窗归并。
TEST_F(SortWithIndexTilingArch22Test, tiling_four_window_fp16)
{
    optiling::SortWithIndexCompileInfoA2 compileInfo;
    auto para = MakePara(9, 16384, DT_FLOAT16, false, &compileInfo);
    CheckTiling(para, 10, 2359296);
}

// 大排序轴：触发基数排序多块路径，需要 workspace。
TEST_F(SortWithIndexTilingArch22Test, tiling_radix_large_axis_fp16)
{
    optiling::SortWithIndexCompileInfoA2 compileInfo;
    auto para = MakePara(1, 40000, DT_FLOAT16, false, &compileInfo);
    CheckTiling(para, 2, 240640);
}

// 多行大排序轴：基数排序多核、多块，workspace 随行数增长。
TEST_F(SortWithIndexTilingArch22Test, tiling_radix_large_axis_multi_row_fp16)
{
    optiling::SortWithIndexCompileInfoA2 compileInfo;
    auto para = MakePara(16, 600000, DT_FLOAT16, true, &compileInfo);
    CheckTiling(para, 2, 28835584);
}
