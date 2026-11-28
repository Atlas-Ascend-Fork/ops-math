/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "gtest/gtest.h"
#include "tiling_case_executor.h"
#include "tiling_context_faker.h"

namespace {
void CheckCapacity(int64_t outputNum, int64_t axis, ge::DataType dtype, uint64_t ubSize, ge::graphStatus expected,
                   int64_t keepdims = 1)
{
    const int64_t rows = axis == 0 ? 8 : outputNum;
    const int64_t cols = axis == 0 ? outputNum : 8;
    const gert::StorageShape inputShape({rows, cols}, {rows, cols});
    const gert::StorageShape outputShape = keepdims == 1 ?
                                               gert::StorageShape({axis == 0 ? 1 : rows, axis == 0 ? cols : 1},
                                                                  {axis == 0 ? 1 : rows, axis == 0 ? cols : 1}) :
                                               gert::StorageShape({outputNum}, {outputNum});
    struct CompileInfo {
    } compileInfo;
    gert::TilingContextPara para("ReduceProdV2", {{inputShape, dtype, ge::FORMAT_ND}},
                                 {{outputShape, dtype, ge::FORMAT_ND}},
                                 {{"axes", Ops::Math::AnyValue::CreateFrom<int64_t>(axis)},
                                  {"keepdims", Ops::Math::AnyValue::CreateFrom<int64_t>(keepdims)}},
                                 &compileInfo, 40, ubSize);
    auto bundle = BuildTilingContext(para);
    ASSERT_NE(bundle.context, nullptr);
    EXPECT_EQ(RunTiling(bundle, para), expected);
}
} // namespace

TEST(ReduceProdV2UbCapacity, SmallOutputsRemainSupported)
{
    for (int64_t axis : {0, 1}) {
        for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16}) {
            for (int64_t keepdims : {0, 1}) {
                CheckCapacity(1024, axis, dtype, 196608, ge::GRAPH_SUCCESS, keepdims);
            }
        }
    }
}

TEST(ReduceProdV2UbCapacity, LargeOutputsFailBeforeKernelLaunch)
{
    for (int64_t axis : {0, 1}) {
        for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16}) {
            for (int64_t keepdims : {0, 1}) {
                CheckCapacity(4096, axis, dtype, 196608, ge::GRAPH_FAILED, keepdims);
            }
        }
    }
}

TEST(ReduceProdV2UbCapacity, PlatformCapacityChangesSupport)
{
    for (int64_t axis : {0, 1}) {
        CheckCapacity(2049, axis, ge::DT_FLOAT, 196608, ge::GRAPH_SUCCESS);
        CheckCapacity(2049, axis, ge::DT_FLOAT, 131072, ge::GRAPH_FAILED);
    }
}

TEST(ReduceProdV2UbCapacity, AlignedFloat32Boundary)
{
    // PlatformAscendC reserves 256 bytes; the kernel budget here is 196608 bytes.
    for (int64_t axis : {0, 1}) {
        CheckCapacity(2385, axis, ge::DT_FLOAT, 196608 + 256, ge::GRAPH_SUCCESS);
        CheckCapacity(2386, axis, ge::DT_FLOAT, 196608 + 256, ge::GRAPH_FAILED);
    }
}

TEST(ReduceProdV2UbCapacity, HalfUsesItsOwnBufferBudget)
{
    for (int64_t axis : {0, 1}) {
        CheckCapacity(2049, axis, ge::DT_FLOAT16, 196608, ge::GRAPH_SUCCESS);
    }
}

TEST(ReduceProdV2UbCapacity, FullReductionHasOnlyOneOutputSlot)
{
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16}) {
        struct CompileInfo {
        } compileInfo;
        gert::TilingContextPara para("ReduceProdV2", {{{{4096, 8}, {4096, 8}}, dtype, ge::FORMAT_ND}},
                                     {{{{1, 1}, {1, 1}}, dtype, ge::FORMAT_ND}},
                                     {{"axes", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)},
                                      {"keepdims", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}},
                                     &compileInfo, 40, 196608);
        auto bundle = BuildTilingContext(para);
        ASSERT_NE(bundle.context, nullptr);
        EXPECT_EQ(RunTiling(bundle, para), ge::GRAPH_SUCCESS);
    }
}
