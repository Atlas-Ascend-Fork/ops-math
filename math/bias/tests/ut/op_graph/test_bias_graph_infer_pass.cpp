/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * This program is free software and you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

#include <gtest/gtest.h>
#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "exe_graph/runtime/storage_shape.h"
#include "graph/utils/type_utils.h"

namespace ops {
ge::graphStatus InferDataTypeBias(gert::InferDataTypeContext* context);
} // namespace ops

namespace {
ge::graphStatus RunInferDataType(ge::DataType xDtype, ge::DataType biasDtype, ge::DataType& outDtype)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("Bias").OpName("bias_dtype").IONum(2, 1);
    builder.InputTensorDesc(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, biasDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    EXPECT_NE(holder.GetContext(), nullptr);
    auto ret = ops::InferDataTypeBias(holder.GetContext());
    outDtype = holder.GetContext()->GetOutputDataType(0);
    return ret;
}
} // namespace

class BiasInferDataTypeTest : public testing::TestWithParam<ge::DataType> {};

TEST_P(BiasInferDataTypeTest, bias_inferdatatype_supported)
{
    ge::DataType outDtype = ge::DT_UNDEFINED;
    EXPECT_EQ(RunInferDataType(GetParam(), GetParam(), outDtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(outDtype, GetParam());
}

INSTANTIATE_TEST_SUITE_P(BiasInferDataTypeSupportedSuite, BiasInferDataTypeTest,
                         testing::Values(ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16));

TEST(BiasInferDataTypeRejectTest, bias_inferdatatype_unsupported_x_dtype)
{
    for (auto dtype : {ge::DT_BOOL, ge::DT_INT32, ge::DT_DOUBLE, ge::DT_COMPLEX128}) {
        ge::DataType outDtype = ge::DT_UNDEFINED;
        EXPECT_EQ(RunInferDataType(dtype, dtype, outDtype), ge::GRAPH_FAILED) << dtype;
    }
}

TEST(BiasInferDataTypeRejectTest, bias_inferdatatype_mixed_dtype)
{
    ge::DataType outDtype = ge::DT_UNDEFINED;
    EXPECT_EQ(RunInferDataType(ge::DT_FLOAT16, ge::DT_INT32, outDtype), ge::GRAPH_FAILED);
    EXPECT_EQ(RunInferDataType(ge::DT_FLOAT16, ge::DT_FLOAT, outDtype), ge::GRAPH_FAILED);
    EXPECT_EQ(RunInferDataType(ge::DT_FLOAT, ge::DT_BF16, outDtype), ge::GRAPH_FAILED);
}
