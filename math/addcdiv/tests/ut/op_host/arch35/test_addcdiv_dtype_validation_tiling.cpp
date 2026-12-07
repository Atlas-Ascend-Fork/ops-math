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
#include "../../../../op_host/arch35/addcdiv_tiling_arch35.h"

TEST(AddcdivDtypeValidation, mixed_value_requires_matching_tensor_dtypes)
{
    gert::StorageShape shape({8}, {8});
    gert::StorageShape scalar({1}, {1});
    optiling::AddcdivCompileInfo compileInfo{64, 245760};
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        for (int mismatch = -1; mismatch < 3; ++mismatch) {
            auto x1 = mismatch == 0 ? ge::DT_FLOAT : dtype;
            auto x2 = mismatch == 1 ? ge::DT_FLOAT : dtype;
            auto out = mismatch == 2 ? ge::DT_FLOAT : dtype;
            gert::TilingContextPara params("Addcdiv",
                                           {{shape, dtype, ge::FORMAT_ND},
                                            {shape, x1, ge::FORMAT_ND},
                                            {shape, x2, ge::FORMAT_ND},
                                            {scalar, ge::DT_FLOAT, ge::FORMAT_ND}},
                                           {{shape, out, ge::FORMAT_ND}}, &compileInfo);
            auto bundle = BuildTilingContext(params);
            EXPECT_EQ(RunTiling(bundle, params), mismatch < 0 ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED);
        }
    }
}

TEST(AddcdivDtypeValidation, broadcast_failure_is_propagated)
{
    gert::StorageShape shape({8}, {8});
    gert::StorageShape incompatible({3}, {3});
    optiling::AddcdivCompileInfo compileInfo{64, 245760};
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT}) {
        for (auto valueDtype : {dtype, ge::DT_FLOAT}) {
            gert::TilingContextPara params("Addcdiv",
                                           {{shape, dtype, ge::FORMAT_ND},
                                            {incompatible, dtype, ge::FORMAT_ND},
                                            {shape, dtype, ge::FORMAT_ND},
                                            {shape, valueDtype, ge::FORMAT_ND}},
                                           {{shape, dtype, ge::FORMAT_ND}}, &compileInfo);
            auto bundle = BuildTilingContext(params);
            testing::internal::CaptureStdout();
            const auto status = RunTiling(bundle, params);
            const auto log = testing::internal::GetCapturedStdout();
            EXPECT_EQ(status, ge::GRAPH_FAILED);
            EXPECT_EQ(log.find("ASCENDC_TPL_UINT_SEL schMode"), std::string::npos) << log;
        }
    }
}
