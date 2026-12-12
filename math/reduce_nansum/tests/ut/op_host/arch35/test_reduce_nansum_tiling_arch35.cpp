/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <string>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "atvoss/reduce/reduce_tiling_data.h"
#include "atvoss/reduce/reduce_tiling.h"
#include "base/err_msg.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"

using namespace std;
using namespace ge;

class ReduceNansumTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ReduceNansumTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "ReduceNansumTiling TearDown" << std::endl; }
};

namespace {
constexpr const char kEz1008ErrorMessage[] = R"json({"error_info_list":[
    {"errClass":"Nnopbase Errors","errTitle":"Execution_Error",
     "ErrCode":"EZ1008",
     "ErrMessage":"Failed to execute operator %s. Reason: %s.",
     "Arglist":"opName, reason",
     "suggestion":{"Possible Cause":"N/A","Solution":"Check whether the operator supports the input dtype."}}
]})json";
} // namespace

// 不支持的 dtype（int8）应走 DoTiling 的 dtype 错误分支，且日志带出实际 dtype 与合法取值 float32
TEST_F(ReduceNansumTiling, reduce_nansum_tiling_unsupported_dtype_reports_actual_dtype)
{
    ASSERT_EQ(error_message::RegisterFormatErrorMessage(kEz1008ErrorMessage, sizeof(kEz1008ErrorMessage) - 1), 0);
    auto& errors = ErrorManager::GetInstance();
    ASSERT_EQ(errors.Init(), 0);
    (void)errors.GetRawErrorMessages();

    Ops::Base::ReduceOpCompileInfo compileInfo;
    gert::StorageShape inputShape = {{2048, 127}, {2048, 127}};
    gert::StorageShape axesShape = {{1}, {1}};
    std::vector<int64_t> axesValue = {1};
    gert::StorageShape yShape = {{2048}, {2048}};
    gert::TilingContextPara::TensorDescription input(inputShape, ge::DT_INT8, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription axes(axesShape, ge::DT_INT32, ge::FORMAT_ND, true, axesValue.data());
    gert::TilingContextPara::TensorDescription y(yShape, ge::DT_INT8, ge::FORMAT_ND);
    gert::TilingContextPara tilingContextPara(
        "ReduceNansum", {input, axes}, {y},
        {gert::TilingContextPara::OpAttr("keep_dims", Ops::Math::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("noop_with_empty_axes", Ops::Math::AnyValue::CreateFrom<bool>(true))},
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);

    bool found = false;
    for (const auto& report : errors.GetRawErrorMessages()) {
        if (report.error_id == "EZ1008" &&
            report.error_message.find(
                "ReduceOp Tiling failed; dtype=DT_INT8, must be one of (bfloat16/float16/float32).") !=
                std::string::npos) {
            found = true;
            break;
        }
    }
    EXPECT_TRUE(found);
}
