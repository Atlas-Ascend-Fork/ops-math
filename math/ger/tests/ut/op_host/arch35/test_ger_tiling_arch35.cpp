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
#include "atvoss/broadcast/broadcast_tiling_base.h"
#include "exe_graph/runtime/kernel_run_context.h"

namespace {

constexpr size_t X1_SHAPE_INDEX = 0;
constexpr size_t X2_SHAPE_INDEX = 1;
constexpr size_t Y_SHAPE_INDEX = 2;

void ExecuteNullShapeTestCase(size_t shapeIndex)
{
    gert::StorageShape x1({4}, {4});
    gert::StorageShape x2({3}, {3});
    gert::StorageShape y({4, 3}, {4, 3});
    Ops::Base::BroadcastCompileInfo compileInfo{};
    compileInfo.coreNum = 64;
    gert::TilingContextPara params("Ger", {{x1, ge::DT_FLOAT, ge::FORMAT_ND}, {x2, ge::DT_FLOAT, ge::FORMAT_ND}},
                                   {{y, ge::DT_FLOAT, ge::FORMAT_ND}}, &compileInfo, 64);
    auto bundle = BuildTilingContext(params);
    ASSERT_NE(bundle.context, nullptr);
    auto* kernelCtx = reinterpret_cast<KernelRunContext*>(bundle.context);
    kernelCtx->values[shapeIndex]->data.pointer = nullptr;
    EXPECT_EQ(RunTiling(bundle, params), ge::GRAPH_FAILED);
}

} // namespace

TEST(GerTiling, zero_ub_returns_failure)
{
    gert::StorageShape x1({4}, {4});
    gert::StorageShape x2({3}, {3});
    gert::StorageShape y({4, 3}, {4, 3});
    Ops::Base::BroadcastCompileInfo compileInfo{};
    compileInfo.coreNum = 64;
    gert::TilingContextPara params("Ger", {{x1, ge::DT_FLOAT, ge::FORMAT_ND}, {x2, ge::DT_FLOAT, ge::FORMAT_ND}},
                                   {{y, ge::DT_FLOAT, ge::FORMAT_ND}}, &compileInfo, 64, 0);
    ExecuteTestCase(params, ge::GRAPH_FAILED);
}

TEST(GerTiling, missing_x1_shape_returns_failure) { ExecuteNullShapeTestCase(X1_SHAPE_INDEX); }

TEST(GerTiling, missing_x2_shape_returns_failure) { ExecuteNullShapeTestCase(X2_SHAPE_INDEX); }

TEST(GerTiling, missing_y_shape_returns_failure) { ExecuteNullShapeTestCase(Y_SHAPE_INDEX); }
