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
#include "graph/utils/type_utils.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "../../../../op_host/arch35/pow_tiling_arch35.h"

TEST(PowErrorCodeTiling, zero_ub_returns_failure)
{
    gert::StorageShape shape({2, 4}, {2, 4});
    optiling::PowCompileInfo compileInfo{64, 0, true, 256, 32};
    gert::TilingContextPara params("Pow", {{shape, ge::DT_FLOAT, ge::FORMAT_ND}, {shape, ge::DT_FLOAT, ge::FORMAT_ND}},
                                   {{shape, ge::DT_FLOAT, ge::FORMAT_ND}}, &compileInfo, 64, 0);
    ExecuteTestCase(params, ge::GRAPH_FAILED);
}

TEST(PowErrorCodeTiling, both_templates_reject_mismatched_input_and_output_dtypes)
{
    gert::StorageShape base({2, 3}, {2, 3});
    for (const auto& exponent : {gert::StorageShape({1}, {1}), gert::StorageShape({2, 3}, {2, 3})}) {
        for (auto dtype :
             {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_UINT8, ge::DT_INT8, ge::DT_INT16, ge::DT_INT32}) {
            SCOPED_TRACE(testing::Message()
                         << "dtype=" << dtype << ", exponent size=" << exponent.GetStorageShape().GetShapeSize());
            optiling::PowCompileInfo compileInfo{64, 253952, true, 256, 32};
            auto otherDtype = dtype == ge::DT_FLOAT ? ge::DT_INT32 : ge::DT_FLOAT;
            gert::TilingContextPara mixedInput("Pow",
                                               {{base, dtype, ge::FORMAT_ND}, {exponent, otherDtype, ge::FORMAT_ND}},
                                               {{base, dtype, ge::FORMAT_ND}}, &compileInfo, 64, 0);
            ExecuteTestCase(mixedInput, ge::GRAPH_FAILED);

            gert::TilingContextPara mixedOutput("Pow", {{base, dtype, ge::FORMAT_ND}, {exponent, dtype, ge::FORMAT_ND}},
                                                {{base, otherDtype, ge::FORMAT_ND}}, &compileInfo, 64, 0);
            ExecuteTestCase(mixedOutput, ge::GRAPH_FAILED);
        }
    }
}

TEST(PowErrorCodeTiling, scalar_dtype_mismatch_reports_one_parameter_error)
{
    auto& errors = ErrorManager::GetInstance();
    ASSERT_EQ(errors.Init(), 0);
    gert::StorageShape base({2, 3}, {2, 3});
    gert::StorageShape exponent({1}, {1});
    optiling::PowCompileInfo compileInfo{64, 253952, true, 256, 32};
    for (bool mixedOutput : {false, true}) {
        SCOPED_TRACE(testing::Message() << "mixedOutput=" << mixedOutput);
        auto expDtype = mixedOutput ? ge::DT_FLOAT : ge::DT_INT32;
        auto outputDtype = mixedOutput ? ge::DT_INT32 : ge::DT_FLOAT;
        gert::TilingContextPara params("Pow",
                                       {{base, ge::DT_FLOAT, ge::FORMAT_ND}, {exponent, expDtype, ge::FORMAT_ND}},
                                       {{base, outputDtype, ge::FORMAT_ND}}, &compileInfo, 64, 0);
        auto bundle = BuildTilingContext(params);
        (void)errors.GetRawErrorMessages();
        EXPECT_EQ(RunTiling(bundle, params), ge::GRAPH_FAILED);
        const auto reports = errors.GetRawErrorMessages();
        ASSERT_EQ(reports.size(), 1U);
        EXPECT_EQ(reports[0].error_id, "EZ0021");
        const auto& args = reports[0].args_map;
        ASSERT_EQ(args.size(), 4U);
        EXPECT_EQ(args.at("param_names"), "x1, x2 and y");
        EXPECT_EQ(args.at("op_name"), bundle.context->GetNodeName());
        const std::string expectedDtypes = ge::TypeUtils::DataTypeToSerialString(ge::DT_FLOAT) + ", " +
                                           ge::TypeUtils::DataTypeToSerialString(expDtype) + " and " +
                                           ge::TypeUtils::DataTypeToSerialString(outputDtype);
        EXPECT_EQ(args.at("incorrect_dtypes"), expectedDtypes);
        EXPECT_NE(args.at("reason").find("must be the same"), std::string::npos);
        EXPECT_NE(args.at("reason").find("float16, bfloat16, float32, uint8, int8, int16 or int32"), std::string::npos);
    }
}
