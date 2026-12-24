/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class bincount : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "bincount SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "bincount TearDown" << std::endl; }
};

static void InfershapeExpectSingleError(gert::InfershapeContextPara& para, const char* errorCode, const char* paramName)
{
    auto& errors = ErrorManager::GetInstance();
    ASSERT_EQ(errors.Init(), 0);
    (void)errors.GetRawErrorMessages();
    ExecuteTestCase(para, ge::GRAPH_FAILED);
    const auto reports = errors.GetRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    EXPECT_EQ(reports[0].error_id, errorCode);
    EXPECT_EQ(reports[0].args_map.at("param_name"), paramName);
}

TEST_F(bincount, bincount_infershape_test1)
{
    gert::InfershapeContextPara infershapeContextPara("Bincount",
                                                      {
                                                          {{{-1}, {-1}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {-1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(bincount, bincount_infershape_test2)
{
    std::vector<int64_t> inputSizeValues = {1};
    gert::InfershapeContextPara infershapeContextPara(
        "Bincount",
        {
            {{{1, 3, 4}, {1, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_INT64, ge::FORMAT_ND, true, inputSizeValues.data()},
        },
        {
            {{{}, {}}, ge::DT_BOOL, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test: int64 size without data at compile time, output dim is unknown
TEST_F(bincount, bincount_infershape_size_int64_without_data)
{
    gert::InfershapeContextPara infershapeContextPara("Bincount",
                                                      {
                                                          {{{1, 3, 4}, {1, 3, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{}, {}}, ge::DT_INT64, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {-1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test: int32 size with data, output dim equals the size value
TEST_F(bincount, bincount_infershape_size_int32_with_data)
{
    std::vector<int32_t> inputSizeValues = {5};
    gert::InfershapeContextPara infershapeContextPara(
        "Bincount",
        {
            {{{1, 3, 4}, {1, 3, 4}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test: int64 size is read as int64, not truncated to 32 bits
TEST_F(bincount, bincount_infershape_size_int64_large_value)
{
    std::vector<int64_t> inputSizeValues = {4294967298LL};
    gert::InfershapeContextPara infershapeContextPara(
        "Bincount",
        {
            {{{1, 3, 4}, {1, 3, 4}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_INT64, ge::FORMAT_ND, true, inputSizeValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{4294967298LL}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test: uint32 size with data, output dim equals the size value (uint behavior kept as before)
TEST_F(bincount, bincount_infershape_size_uint32_with_data)
{
    std::vector<uint32_t> inputSizeValues = {7};
    gert::InfershapeContextPara infershapeContextPara(
        "Bincount",
        {
            {{{1, 3, 4}, {1, 3, 4}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_UINT32, ge::FORMAT_ND, true, inputSizeValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{7}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test: uint64 size with data, output dim equals the size value (uint behavior kept as before)
TEST_F(bincount, bincount_infershape_size_uint64_with_data)
{
    std::vector<uint64_t> inputSizeValues = {9};
    gert::InfershapeContextPara infershapeContextPara(
        "Bincount",
        {
            {{{1, 3, 4}, {1, 3, 4}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_UINT64, ge::FORMAT_ND, true, inputSizeValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{9}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test: uint32 size without data at compile time, output dim is unknown without error log
TEST_F(bincount, bincount_infershape_size_uint32_without_data)
{
    gert::InfershapeContextPara infershapeContextPara("Bincount",
                                                      {
                                                          {{{1, 3, 4}, {1, 3, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{}, {}}, ge::DT_UINT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {-1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test: size input with non-scalar rank reports a single EZ0011 carrying the parameter name
TEST_F(bincount, bincount_infershape_size_not_scalar_failed)
{
    gert::InfershapeContextPara infershapeContextPara("Bincount",
                                                      {
                                                          {{{1, 3, 4}, {1, 3, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{1, 1}, {1, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      });
    InfershapeExpectSingleError(infershapeContextPara, "EZ0011", "size");
}
