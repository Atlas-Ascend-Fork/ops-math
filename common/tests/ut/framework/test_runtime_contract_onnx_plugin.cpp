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
#include <limits>
#include "../../../../conversion/depth_to_space/framework/depth_to_space_onnx_plugin.cpp"
#include "../../../../conversion/space_to_depth/framework/space_to_depth_onnx_plugin.cpp"
#include "../../../src/framework/deformable_offsets_onnx_plugin.cpp"

TEST(OnnxRuntimeContract, RegisteredPortsAllowFormatUpdates)
{
    ge::Operator source("source", "TestOp");
    source.SetAttr("attribute", ge::AscendString(R"({"attribute":[{"name":"blocksize","type":2,"i":2}]})"));
    for (const auto parse : {domi::ParseParamsDepthToSpace, domi::ParseParamsSpaceToDepth}) {
        ge::Operator dest("dest", "TestOp");
        dest.DynamicInputRegister("x", 1);
        dest.DynamicOutputRegister("y", 1);
        EXPECT_EQ(parse(source, dest), domi::SUCCESS);
        int block = 0;
        EXPECT_EQ(dest.GetAttr("block_size", block), ge::GRAPH_SUCCESS);
        EXPECT_EQ(block, 2);
        EXPECT_EQ(dest.GetInputDesc(0).GetFormat(), ge::FORMAT_NCHW);
    }
    ge::Operator dest("deform", "TestOp");
    dest.DynamicInputRegister("x", 2);
    dest.DynamicOutputRegister("y", 1);
    EXPECT_EQ(domi::ParseParamsDeformableOffsets(source, dest), domi::SUCCESS);
}

TEST(OnnxRuntimeContract, MissingPortsCannotBeUpdated)
{
    ge::Operator dest("dest", "TestOp");
    EXPECT_NE(domi::ChangeFormatFromOnnx(dest, 0, ge::FORMAT_NCHW, true), domi::SUCCESS);
}

TEST(OnnxRuntimeContract, ParsersRejectMissingInputOrOutputPorts)
{
    ge::Operator source("source", "TestOp");
    source.SetAttr("attribute", ge::AscendString(R"({"attribute":[{"name":"blocksize","type":2,"i":2}]})"));
    for (const auto parse : {domi::ParseParamsDepthToSpace, domi::ParseParamsSpaceToDepth}) {
        ge::Operator noInput("no_input", "TestOp");
        noInput.DynamicOutputRegister("y", 1);
        EXPECT_EQ(parse(source, noInput), domi::FAILED);
        ge::Operator noOutput("no_output", "TestOp");
        noOutput.DynamicInputRegister("x", 1);
        EXPECT_EQ(parse(source, noOutput), domi::FAILED);
    }
    for (uint32_t inputCount = 0; inputCount < 2; ++inputCount) {
        ge::Operator missingInput("missing_input", "TestOp");
        missingInput.DynamicInputRegister("x", inputCount);
        missingInput.DynamicOutputRegister("y", 1);
        EXPECT_EQ(domi::ParseParamsDeformableOffsets(source, missingInput), domi::FAILED);
    }
    ge::Operator noOutput("deform_no_output", "TestOp");
    noOutput.DynamicInputRegister("x", 2);
    EXPECT_EQ(domi::ParseParamsDeformableOffsets(source, noOutput), domi::FAILED);
}

TEST(OnnxRuntimeContract, IntegerAttributeReadsUseGeConversions)
{
    ge::Operator dest("dest", "TestOp");
    dest.SetAttr("N", uint32_t{4});
    int32_t signed_value = -1;
    int64_t wide_value = -1;
    EXPECT_EQ(dest.GetAttr("N", signed_value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dest.GetAttr("N", wide_value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(signed_value, 4);
    EXPECT_EQ(wide_value, 4);
}

TEST(OnnxRuntimeContract, LegacyClipLiteralIsNotFloatMax)
{
    EXPECT_NE(static_cast<float>(3.402823e+38), std::numeric_limits<float>::max());
}
