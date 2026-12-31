/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "base/err_mgr.h"
#include "base/err_msg.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "atvoss/reduce/reduce_tiling_data.h"
#include "../../../../op_host/arch35/reduce_any_tiling_arch35.h"

namespace {
// The host UT executable can run without the NNOPBASE library that registers this code.
constexpr char TILING_ERROR[] = R"json({"error_info_list":[
    {"errClass":"Nnopbase Errors","errTitle":"Execution_Error",
     "ErrCode":"EZ1008","ErrMessage":"Failed to execute operator %s. Reason: %s.",
     "Arglist":"opName, reason",
     "suggestion":{"Possible Cause":"N/A","Solution":"Check whether the operator supports the input dtype."}}
]})json";

class ReduceAnyTiling : public testing::Test {
protected:
    void SetUp() override
    {
        ASSERT_EQ(error_message::RegisterFormatErrorMessage(TILING_ERROR, sizeof(TILING_ERROR) - 1), 0);
        ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
        (void)error_message::GetErrMgrRawErrorMessages();
    }

    gert::TilingContextPara MakeParams(ge::DataType dtype,
                                       const gert::StorageShape& outputShape = gert::StorageShape({2}, {2}))
    {
        gert::StorageShape inputShape = {{2, 3}, {2, 3}};
        const int64_t count = axes_.size();
        gert::StorageShape axesShape = {{count}, {count}};
        return gert::TilingContextPara(
            "ReduceAny",
            {{inputShape, dtype, ge::FORMAT_ND}, {axesShape, ge::DT_INT32, ge::FORMAT_ND, true, axes_.data()}},
            {{outputShape, ge::DT_BOOL, ge::FORMAT_ND}},
            {gert::TilingContextPara::OpAttr("keep_dims", Ops::Math::AnyValue::CreateFrom<bool>(false))},
            &compileInfo_);
    }

    void ExpectSingleReport(const std::string& code, const std::map<std::string, std::string>& expected)
    {
        const auto reports = error_message::GetErrMgrRawErrorMessages();
        ASSERT_EQ(reports.size(), 1U);
        const auto& report = reports.front();
        ASSERT_NE(report.error_id, nullptr);
        EXPECT_EQ(std::string(report.error_id.get()), code);
        ASSERT_EQ(report.args_key.size(), expected.size());
        ASSERT_EQ(report.args_value.size(), expected.size());
        std::map<std::string, std::string> actual;
        for (size_t i = 0; i < report.args_key.size(); ++i) {
            ASSERT_NE(report.args_key[i], nullptr);
            ASSERT_NE(report.args_value[i], nullptr);
            actual.emplace(report.args_key[i].get(), report.args_value[i].get());
        }
        EXPECT_EQ(actual, expected);
    }

    Ops::Base::ReduceOpCompileInfo compileInfo_{};
    std::vector<int32_t> axes_{1};
};

TEST_F(ReduceAnyTiling, RejectsUnsupportedInputDtype)
{
    auto params = MakeParams(ge::DT_INT8);
    auto bundle = BuildTilingContext(params);
    EXPECT_EQ(RunTiling(bundle, params), ge::GRAPH_FAILED);
    ExpectSingleReport("EZ0019", {{"op_name", bundle.context->GetNodeName()},
                                  {"param_name", "x"},
                                  {"incorrect_dtype", "DT_INT8"},
                                  {"correct_dtype", "bool, fp32, bf16"}});
}

TEST_F(ReduceAnyTiling, ReportsOutOfRangeAxisOnceThroughFallback)
{
    axes_ = {2};
    auto params = MakeParams(ge::DT_FLOAT);
    auto bundle = BuildTilingContext(params);
    EXPECT_EQ(RunTiling(bundle, params), ge::GRAPH_FAILED);
    ExpectSingleReport("EZ0026", {{"op_name", bundle.context->GetNodeName()},
                                  {"param_name", "axes"},
                                  {"incorrect_value", "2"},
                                  {"reason", "The reduction axis must be in [-2, 1]."}});
}

TEST_F(ReduceAnyTiling, DeduplicatesRepeatedAxes)
{
    axes_ = {0, 1, 0};
    auto dupAllParams = MakeParams(ge::DT_BOOL, gert::StorageShape({}, {}));
    auto dupAllBundle = BuildTilingContext(dupAllParams);
    EXPECT_EQ(RunTiling(dupAllBundle, dupAllParams), ge::GRAPH_SUCCESS);

    axes_ = {0, 0, 0};
    auto dupSingleParams = MakeParams(ge::DT_BOOL, gert::StorageShape({3}, {3}));
    auto dupSingleBundle = BuildTilingContext(dupSingleParams);
    EXPECT_EQ(RunTiling(dupSingleBundle, dupSingleParams), ge::GRAPH_SUCCESS);

    axes_ = {0, -2, 0};
    auto dupNegParams = MakeParams(ge::DT_BOOL, gert::StorageShape({3}, {3}));
    auto dupNegBundle = BuildTilingContext(dupNegParams);
    EXPECT_EQ(RunTiling(dupNegBundle, dupNegParams), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dupNegBundle.context->GetTilingKey(), dupSingleBundle.context->GetTilingKey());
    EXPECT_EQ(dupNegBundle.context->GetBlockDim(), dupSingleBundle.context->GetBlockDim());

    Ops::Base::ReduceOpInputParam fallbackInput;
    fallbackInput.inputDtype = ge::DT_BOOL;
    fallbackInput.shape = {2, 3};
    fallbackInput.axes = {0, -2, 0};
    Ops::Base::ReduceTilingKey fallbackKey;
    int calls = 0;
    auto checkDedup = [&](gert::TilingContext*, const Ops::Base::ReduceOpInputParam& param,
                          Ops::Base::ReduceTilingKey&) {
        ++calls;
        EXPECT_EQ(param.axes, (std::vector<int64_t>{0}));
        return ge::GRAPH_SUCCESS;
    };
    EXPECT_EQ(NsReduceAny::DoTiling(dupNegBundle.context, fallbackInput, fallbackKey, checkDedup), ge::GRAPH_SUCCESS);
    EXPECT_EQ(calls, 1);
}

TEST_F(ReduceAnyTiling, AcceptsScalarExplicitAxes)
{
    auto params = MakeParams(ge::DT_FLOAT);
    auto bundle = BuildTilingContext(params);
    Ops::Base::ReduceOpInputParam scalarInput;
    scalarInput.inputDtype = ge::DT_FLOAT;
    scalarInput.shape = {};
    scalarInput.axes = {-1, 0};
    Ops::Base::ReduceTilingKey scalarKey;
    int calls = 0;
    auto checkScalar = [&](gert::TilingContext*, const Ops::Base::ReduceOpInputParam& param,
                           Ops::Base::ReduceTilingKey&) {
        ++calls;
        EXPECT_EQ(param.axes, (std::vector<int64_t>{0}));
        return ge::GRAPH_SUCCESS;
    };
    EXPECT_EQ(NsReduceAny::DoTiling(bundle.context, scalarInput, scalarKey, checkScalar), ge::GRAPH_SUCCESS);
    EXPECT_EQ(calls, 1);

    Ops::Base::ReduceOpInputParam invalidScalarInput;
    invalidScalarInput.inputDtype = ge::DT_FLOAT;
    invalidScalarInput.shape = {};
    invalidScalarInput.axes = {1};
    EXPECT_EQ(NsReduceAny::DoTiling(bundle.context, invalidScalarInput, scalarKey, checkScalar), ge::GRAPH_FAILED);
    EXPECT_EQ(calls, 1);
    ExpectSingleReport("EZ0026", {{"op_name", bundle.context->GetNodeName()},
                                  {"param_name", "axes"},
                                  {"incorrect_value", "1"},
                                  {"reason", "The reduction axis must be in [-1, 0]."}});
}

TEST_F(ReduceAnyTiling, ReportsSchedulerFailureOnceForSupportedDtype)
{
    auto params = MakeParams(ge::DT_FLOAT);
    auto bundle = BuildTilingContext(params);
    Ops::Base::ReduceOpInputParam input;
    input.inputDtype = ge::DT_FLOAT;
    input.shape = {2, 3};
    input.axes = {1};
    Ops::Base::ReduceTilingKey key;
    int calls = 0;
    // Start at the generic fallback so fast tiling cannot consume the valid input.
    auto failScheduler = [&](gert::TilingContext* context, const Ops::Base::ReduceOpInputParam& param,
                             Ops::Base::ReduceTilingKey&) {
        ++calls;
        EXPECT_EQ(context, bundle.context);
        EXPECT_EQ(param.inputDtype, ge::DT_FLOAT);
        EXPECT_EQ(param.axes, (std::vector<int64_t>{1}));
        return ge::GRAPH_FAILED;
    };
    EXPECT_EQ(NsReduceAny::DoTiling(bundle.context, input, key, failScheduler), ge::GRAPH_FAILED);
    EXPECT_EQ(calls, 1);
    ExpectSingleReport("EZ1008", {{"opName", bundle.context->GetNodeName()},
                                  {"reason", "stage=DoTiling callee=Tiling4ReduceOp failed; status=" +
                                                 std::to_string(static_cast<int32_t>(ge::GRAPH_FAILED)) +
                                                 ", inputRank=2, axesCount=1."}});
}
} // namespace
