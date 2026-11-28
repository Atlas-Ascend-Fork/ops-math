/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "tiling_case_executor.h"
#include "../../../op_kernel/reduce_sum_v2_tiling_data.h"

namespace optiling {
struct ReduceSumV2CompileInfo {};
} // namespace optiling

namespace {
gert::TilingContextPara MakeContext(int64_t axis, int64_t outputs, ge::DataType dtype,
                                    optiling::ReduceSumV2CompileInfo& compileInfo)
{
    const int64_t rows = axis == 1 ? outputs : 8;
    const int64_t cols = axis == 0 ? outputs : 8;
    const int64_t outRows = axis == 1 ? outputs : 1;
    const int64_t outCols = axis == 0 ? outputs : 1;
    return gert::TilingContextPara("ReduceSumV2", {{{{rows, cols}, {rows, cols}}, dtype, ge::FORMAT_ND}},
                                   {{{{outRows, outCols}, {outRows, outCols}}, dtype, ge::FORMAT_ND}},
                                   {{"axes", Ops::Math::AnyValue::CreateFrom<int64_t>(axis)},
                                    {"keepdims", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}},
                                   &compileInfo, 40, 192 * 1024, 4096);
}

TEST(ReduceSumV2Tiling, ShrinksTileForLargeSingleAxisOutput)
{
    optiling::ReduceSumV2CompileInfo compileInfo;
    for (int64_t axis : {0, 1}) {
        for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16}) {
            SCOPED_TRACE(testing::Message() << "axis=" << axis << ", dtype=" << dtype);
            auto ctx = MakeContext(axis, 2304, dtype, compileInfo);
            auto bundle = BuildTilingContext(ctx);
            ASSERT_EQ(RunTiling(bundle, ctx), ge::GRAPH_SUCCESS);
            const auto* data = bundle.context->GetTilingData<ReduceSumV2TilingData>();
            ASSERT_NE(data, nullptr);
            // The two input queues and float conversion buffer must fit alongside the per-output buffers.
            const uint32_t inputBytes = dtype == ge::DT_FLOAT ? sizeof(float) : sizeof(uint16_t);
            constexpr uint32_t remainingBytes = 192 * 1024 - 2304 * (64 + sizeof(float)) - 64 * sizeof(float);
            EXPECT_GT(data->tileDataNum, 0U);
            EXPECT_LE(data->tileDataNum, remainingBytes / (2 * inputBytes + sizeof(float)));
        }
    }
}

TEST(ReduceSumV2Tiling, RejectsOutputExceedingUb)
{
    optiling::ReduceSumV2CompileInfo compileInfo;
    for (int64_t axis : {0, 1}) {
        auto ctx = MakeContext(axis, 4096, ge::DT_FLOAT, compileInfo);
        auto bundle = BuildTilingContext(ctx);
        EXPECT_EQ(RunTiling(bundle, ctx), ge::GRAPH_FAILED) << "axis=" << axis;
    }
}
} // namespace
