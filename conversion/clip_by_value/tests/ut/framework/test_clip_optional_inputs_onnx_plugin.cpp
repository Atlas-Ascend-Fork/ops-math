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
#include "../../../framework/clip_onnx_plugin.cpp"

TEST(OnnxClipOptionalInputs, PreservesEmptyNamesFromParser)
{
    for (const auto& names :
         std::vector<std::vector<std::string>>{{"x", "", "max"}, {"x", "min", ""}, {"x", "min"}, {"x", "min", "max"}}) {
        ge::Operator source("src", "Clip");
        source.SetAttr("input", names);
        ge::Operator dest("dest", "PartitionedCall");
        ASSERT_EQ(domi::ParseParamsClipV11(source, dest), domi::SUCCESS);
        bool no_min = false;
        bool no_max = false;
        ASSERT_EQ(dest.GetAttr("no_min", no_min), ge::GRAPH_SUCCESS);
        ASSERT_EQ(dest.GetAttr("no_max", no_max), ge::GRAPH_SUCCESS);
        EXPECT_EQ(no_min, names[1].empty());
        EXPECT_EQ(no_max, names.size() == 2 || names[2].empty());
    }
}

TEST(OnnxClipOptionalInputs, RejectsBothMissingBounds)
{
    for (const auto& names : std::vector<std::vector<std::string>>{{"x", "", ""}, {"x", ""}, {"x"}}) {
        ge::Operator source("src", "Clip");
        source.SetAttr("input", names);
        ge::Operator dest("dest", "PartitionedCall");
        EXPECT_EQ(domi::ParseParamsClipV11(source, dest), domi::FAILED);
    }
}
