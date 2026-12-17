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
#include <iostream>
#include <limits>
#include "base/registry/op_impl_space_registry_v2.h"
#include "exe_graph/runtime/kernel_run_context.h"
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class Pad : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        setenv("ASCEND_SLOG_PRINT_TO_STDOUT", "1", true);
        std::cout << "Pad SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        unsetenv("ASCEND_SLOG_PRINT_TO_STDOUT");
        std::cout << "Pad TearDown" << std::endl;
    }
};

using namespace ge;

TEST_F(Pad, Pad_const_infer_1)
{
    std::vector<int32_t> values = {1, 1, 2, 2};
    gert::InfershapeContextPara infershapeContextPara(
        "Pad",
        {{{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, values.data()}},
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{5, 9}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(Pad, Pad_const_infer_2_error_paddings_num)
{
    std::vector<int32_t> values = {1, 1, 2, 2, 0, 0};
    gert::InfershapeContextPara infershapeContextPara(
        "Pad",
        {{{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3, 2}, {3, 2}}, ge::DT_INT64, ge::FORMAT_ND, true, values.data()}},
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{5, 9}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(Pad, Pad_const_infer_3_error_paddings_dtype)
{
    std::vector<int32_t> values = {1, 1, 2, 2};
    gert::InfershapeContextPara infershapeContextPara(
        "Pad",
        {{{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{2, 2}, {2, 2}}, ge::DT_UINT64, ge::FORMAT_ND, true, values.data()}},
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{5, 9}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(Pad, Pad_const_infer_4_error_paddings_num)
{
    std::vector<int32_t> values = {1, 1, 2, 2, 0, 0};
    gert::InfershapeContextPara infershapeContextPara(
        "Pad",
        {{{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{3, 2}, {3, 2}}, ge::DT_INT64, ge::FORMAT_ND, true, values.data()}},
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{5, 9}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

// Test scenario: pad with INT64 const paddings and valid shape, expect infershape to succeed with correct output dims
TEST_F(Pad, Pad_const_infer_int64_success)
{
    std::vector<int64_t> values = {1LL, 1LL, 2LL, 2LL};
    gert::InfershapeContextPara infershapeContextPara(
        "Pad",
        {{{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{2, 2}, {2, 2}}, ge::DT_INT64, ge::FORMAT_ND, true, values.data()}},
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{5, 9}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test scenario: pad with INT32 negative paddings causing negative output dimension, expect infershape to fail
TEST_F(Pad, Pad_const_infer_negative_dim_int32)
{
    std::vector<int32_t> values = {-10, -1, 0, 0};
    gert::InfershapeContextPara infershapeContextPara(
        "Pad",
        {{{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, values.data()}},
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

// Test scenario: pad with INT64 negative paddings causing negative output dimension, expect infershape to fail
TEST_F(Pad, Pad_const_infer_negative_dim_int64)
{
    std::vector<int64_t> values = {-10LL, -1LL, 0LL, 0LL};
    gert::InfershapeContextPara infershapeContextPara(
        "Pad",
        {{{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{2, 2}, {2, 2}}, ge::DT_INT64, ge::FORMAT_ND, true, values.data()}},
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

// Test scenario: pad with unknown rank input shape, expect infershape to succeed with unknown rank output
TEST_F(Pad, Pad_infer_unknown_rank)
{
    std::vector<int32_t> values = {1, 1};
    gert::StorageShape xShape = {{-2}, {-2}};
    gert::InfershapeContextPara infershapeContextPara(
        "Pad",
        {{xShape, ge::DT_FLOAT, ge::FORMAT_ND}, {{{1, 2}, {1, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, values.data()}},
        {
            {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test scenario: pad with non-const paddings (dynamic shape), expect infershape to succeed with all unknown dims
TEST_F(Pad, Pad_infer_dynamic_paddings)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Pad", {{{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND}},
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{-1, -1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test scenario: paddings tensor is nullptr (EZ0004), expect infershape to fail
TEST_F(Pad, Pad_infer_null_paddings_tensor)
{
    std::vector<uint32_t> noInstanceNum = {};
    std::vector<size_t> nullInputIndices = {1};
    gert::InfershapeContextPara infershapeContextPara(
        "Pad", {{{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND}},
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        noInstanceNum, {}, nullInputIndices);
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

// Test scenario: x input shape is nullptr, expect infershape to fail
TEST_F(Pad, Pad_infer_null_x_shape)
{
    std::vector<int32_t> values = {1, 1, 2, 2};
    std::vector<size_t> nullInputIndices = {0};
    gert::InfershapeContextPara infershapeContextPara(
        "Pad",
        {{{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, values.data()}},
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {}, {}, nullInputIndices);
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

// Test scenario: y output shape is nullptr, expect infershape to fail
TEST_F(Pad, Pad_infer_null_y_shape)
{
    std::vector<int32_t> values = {1, 1, 2, 2};
    gert::Tensor xTensor(
        {{{3, 5}, {3, 5}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, gert::TensorPlacement::kOnHost, ge::DT_FLOAT, nullptr});
    gert::Tensor paddingsTensor({{{2, 2}, {2, 2}},
                                 {ge::FORMAT_ND, ge::FORMAT_ND, {}},
                                 gert::TensorPlacement::kOnHost,
                                 ge::DT_INT32,
                                 values.data()});
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("Pad")
                      .NodeIoNum(2, 1)
                      .InputTensors({&xTensor, &paddingsTensor})
                      .Build();
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto opImpl = spaceRegistry->GetOpImpl("Pad");
    ASSERT_NE(opImpl, nullptr);
    auto inferShapeFunc = opImpl->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    auto* kernelCtx = reinterpret_cast<KernelRunContext*>(holder.GetContext());
    ASSERT_NE(kernelCtx, nullptr);
    auto* ySlot = kernelCtx->values[kernelCtx->input_size];
    auto* yShapeBackup = ySlot->data.pointer;
    ySlot->data.pointer = nullptr;
    EXPECT_EQ(inferShapeFunc(holder.GetContext()), ge::GRAPH_FAILED);
    ySlot->data.pointer = yShapeBackup;
}

// Test scenario: pad with INT64 const paddings near INT64_MAX overflowing x + padFront + padEnd, expect infershape
// to fail
TEST_F(Pad, Pad_const_infer_overflow_int64)
{
    std::vector<int64_t> values = {std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::max(), 0, 0};
    gert::InfershapeContextPara infershapeContextPara(
        "Pad",
        {{{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{2, 2}, {2, 2}}, ge::DT_INT64, ge::FORMAT_ND, true, values.data()}},
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

// Test scenario: pad with INT64 const paddings whose first add succeeds but the second underflows
// (padFront near INT64_MIN), expect infershape to fail
TEST_F(Pad, Pad_const_infer_overflow_negative_int64)
{
    std::vector<int64_t> values = {std::numeric_limits<int64_t>::min() + 1, -5, 0, 0};
    gert::InfershapeContextPara infershapeContextPara(
        "Pad",
        {{{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{2, 2}, {2, 2}}, ge::DT_INT64, ge::FORMAT_ND, true, values.data()}},
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}
