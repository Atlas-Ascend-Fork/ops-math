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
#include <gtest/gtest.h>

#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"

#include "../../../op_graph/sign_bits_pack_graph_infer.cpp"

TEST(SignBitsPackGraphInferTest, null_context_fails)
{
    const auto inferDataType = ops::InferDataType4SignBitsPack;
    ASSERT_NE(inferDataType, nullptr);
    auto& errors = ErrorManager::GetInstance();
    ASSERT_EQ(errors.Init(), 0);
    (void)errors.GetRawErrorMessages();
    EXPECT_EQ(inferDataType(nullptr), ge::GRAPH_FAILED);
    const auto reports = errors.GetRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    EXPECT_EQ(reports[0].error_id, "EZ0026");
    auto args = reports[0].args_map;
    EXPECT_EQ(args["op_name"], "SignBitsPack");
    EXPECT_NE(args["reason"].find("InferDataTypeContext is null"), std::string::npos);
    EXPECT_EQ(args["param_name"], "context");
    EXPECT_EQ(args["incorrect_value"], "null");
    EXPECT_EQ(args["reason"].find("size"), std::string::npos);
}

TEST(SignBitsPackGraphInferTest, missing_output_slot_reports_set_failure_once)
{
    const auto inferDataType = ops::InferDataType4SignBitsPack;
    ASSERT_NE(inferDataType, nullptr);
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("SignBitsPack").OpName("sign_bits_pack_missing_output").IONum(1, 1);
    builder.InputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    auto* kernelContext = reinterpret_cast<gert::KernelContext*>(context);
    kernelContext->GetContext()->output_size = 0;
    auto& errors = ErrorManager::GetInstance();
    ASSERT_EQ(errors.Init(), 0);
    (void)errors.GetRawErrorMessages();
    EXPECT_EQ(inferDataType(context), ge::GRAPH_FAILED);
    const auto reports = errors.GetRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    EXPECT_EQ(reports[0].error_id, "EZ9999");
    EXPECT_NE(reports[0].error_message.find("InferDataType: SetOutputDataType(0, DT_UINT8) failed with rc="),
              std::string::npos);
}

TEST(SignBitsPackGraphInferTest, sets_uint8_output)
{
    const auto inferDataType = ops::InferDataType4SignBitsPack;
    ASSERT_NE(inferDataType, nullptr);

    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("SignBitsPack").OpName("sign_bits_pack_dtype").IONum(1, 1);
    builder.InputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->SetOutputDataType(0, ge::DT_UNDEFINED), ge::GRAPH_SUCCESS);

    EXPECT_EQ(inferDataType(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_UINT8);
}
