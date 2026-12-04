/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring>
#include <gtest/gtest.h>
#include "tiling_case_executor.h"
#include "../../../../op_kernel/arch35/sinh_tiling_data.h"

namespace {
// 当前手写 tiling 不读取编译信息，仅需 ComputeNodeInfo 非空。
struct CompileInfo {};
CompileInfo compileInfo;

// 手写 kernel 假定 VECTOR_REG_WIDTH=256B（sinh_tiling.cpp 校验 GetVecRegLen()==256）。
// 公共执行器的默认平台信息未声明 AICoreSpec.vector_reg_width，GetVecRegLen() 返回 0，
// 因此在执行 tiling 前补齐该字段。
bool RunSinhTiling(const gert::TilingContextPara& para, TilingInfo& info)
{
    auto bundle = BuildTilingContext(para);
    std::map<std::string, std::string> aicoreSpec = {{"vector_reg_width", "256"},
                                                     {"ub_size", std::to_string(para.ubSize_)}};
    bundle.context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    if (RunTiling(bundle, para) != ge::GRAPH_SUCCESS) {
        return false;
    }
    auto* context = bundle.context;
    info.tilingKey = context->GetTilingKey();
    info.blockNum = context->GetBlockDim();
    size_t workspaceCount = context->GetWorkspaceNum();
    if (workspaceCount > 0) {
        auto workspaceSizes = context->GetWorkspaceSizes(workspaceCount);
        for (size_t i = 0; i < workspaceCount; i++) {
            info.workspaceSizes.push_back(workspaceSizes[i]);
        }
    }
    auto rawTilingData = context->GetRawTilingData();
    info.tilingData = std::make_unique<uint8_t[]>(rawTilingData->GetDataSize());
    info.tilingDataSize = rawTilingData->GetDataSize();
    std::memcpy(info.tilingData.get(), rawTilingData->GetData(), info.tilingDataSize);
    return true;
}

gert::TilingContextPara MakeContext(const gert::StorageShape& shape, ge::DataType dtype = ge::DT_FLOAT,
                                    ge::Format format = ge::FORMAT_ND, uint64_t coreNum = 64, uint64_t ubSize = 262144)
{
    return {"Sinh", {{shape, dtype, format}}, {{shape, dtype, format}}, &compileInfo, coreNum, ubSize};
}

SinhTilingData ReadTilingData(const TilingInfo& info)
{
    EXPECT_EQ(info.tilingDataSize, sizeof(SinhTilingData));
    SinhTilingData data{};
    std::memcpy(&data, info.tilingData.get(), sizeof(data));
    return data;
}

void CheckEmptyTiling(const gert::StorageShape& shape)
{
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT}) {
        SCOPED_TRACE(static_cast<int>(dtype));
        TilingInfo info;
        ASSERT_TRUE(RunSinhTiling(MakeContext(shape, dtype), info));
        EXPECT_EQ(info.tilingKey, 0U);
        EXPECT_EQ(info.blockNum, 1U);
        EXPECT_EQ(info.workspaceSizes, std::vector<int64_t>({0}));
        const SinhTilingData data = ReadTilingData(info);
        EXPECT_EQ(data.totalLength, 0U);
        EXPECT_EQ(data.blockLength, 0U);
        EXPECT_EQ(data.tileLength, 0U);
    }
}
} // namespace

TEST(SinhEmptyTilingTest, ZeroLengthVector) { CheckEmptyTiling({{0}, {0}}); }

TEST(SinhEmptyTilingTest, ZeroOnFirstAxis) { CheckEmptyTiling({{0, 2, 3}, {0, 2, 3}}); }

TEST(SinhEmptyTilingTest, ZeroOnMiddleAxis) { CheckEmptyTiling({{2, 0, 3}, {2, 0, 3}}); }

TEST(SinhEmptyTilingTest, ZeroOnLastAxis) { CheckEmptyTiling({{2, 3, 0}, {2, 3, 0}}); }

TEST(SinhEmptyTilingTest, MultipleZeroAxes) { CheckEmptyTiling({{0, 0, 0}, {0, 0, 0}}); }

TEST(SinhEmptyTilingTest, EmptyInputWithNonEmptyOutputFails)
{
    gert::TilingContextPara context{"Sinh",
                                    {{{{2, 0, 3}, {2, 0, 3}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                    {{{{2, 1, 3}, {2, 1, 3}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                    &compileInfo};
    TilingInfo info;
    EXPECT_FALSE(RunSinhTiling(context, info));
}

TEST(SinhEmptyTilingTest, ScalarStillContainsOneElement)
{
    TilingInfo info;
    ASSERT_TRUE(RunSinhTiling(MakeContext({{}, {}}), info));
    const SinhTilingData data = ReadTilingData(info);
    EXPECT_EQ(data.totalLength, 1U);
    EXPECT_GE(data.blockLength, 1U);
    EXPECT_GE(data.tileLength, 1U);
    EXPECT_GE(info.blockNum, 1U);
    EXPECT_EQ(info.tilingKey, 0U);
    EXPECT_EQ(info.workspaceSizes, std::vector<int64_t>({0}));
}

TEST(SinhEmptyTilingTest, RankEightAccepted)
{
    gert::StorageShape shape = {{1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1}};
    TilingInfo info;
    ASSERT_TRUE(RunSinhTiling(MakeContext(shape), info));
    EXPECT_EQ(ReadTilingData(info).totalLength, 1U);
}

TEST(SinhEmptyTilingTest, RankNineRejected)
{
    gert::StorageShape shape = {{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}};
    TilingInfo info;
    EXPECT_FALSE(RunSinhTiling(MakeContext(shape), info));
}

TEST(SinhEmptyTilingTest, NchwStorageFormatAccepted)
{
    // P1-2 回归锁：tiling 不再拦截非 ND 公有存储格式，连续 NCHW 按平展长度计算。
    gert::StorageShape shape = {{2, 3, 4, 5}, {2, 3, 4, 5}};
    TilingInfo info;
    ASSERT_TRUE(RunSinhTiling(MakeContext(shape, ge::DT_FLOAT, ge::FORMAT_NCHW), info));
    EXPECT_EQ(ReadTilingData(info).totalLength, 120U);
    EXPECT_EQ(info.tilingKey, 0U);
    EXPECT_EQ(info.workspaceSizes, std::vector<int64_t>({0}));
}

TEST(SinhEmptyTilingTest, FourGigElementBoundaryNoOverflow)
{
    // P2-35b host 侧验证：uint64 平展乘积与切分计算在 4G(2^32) 元素界点不溢出。
    // 2GB+ 用例已按 GPU 参考不可回传移出比对范围，界点数学由本 UT 承担。
    for (uint64_t elements : {uint64_t(4294967295ULL), uint64_t(4294967296ULL), uint64_t(4294967297ULL)}) {
        SCOPED_TRACE(static_cast<unsigned long long>(elements));
        gert::StorageShape shape = {{static_cast<int64_t>(elements)}, {static_cast<int64_t>(elements)}};
        TilingInfo info;
        ASSERT_TRUE(RunSinhTiling(MakeContext(shape, ge::DT_FLOAT16, ge::FORMAT_ND, 128U), info));
        const SinhTilingData data = ReadTilingData(info);
        EXPECT_EQ(data.totalLength, elements);
        EXPECT_GE(data.blockLength * info.blockNum, elements);
        EXPECT_LE(info.blockNum, 128U);
        EXPECT_EQ(info.workspaceSizes, std::vector<int64_t>({0}));
    }
}
