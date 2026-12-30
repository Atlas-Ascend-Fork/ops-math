/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <memory>
#include "gtest/gtest.h"
#ifndef private
#define private public
#define protected public
#endif
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"
#undef private
#undef protected
#include "Eigen/Core"

using namespace std;
using namespace aicpu;

class TEST_MASKED_SELECT_UT : public testing::Test {};

#define CREATE_NODEDEF(shapes, data_types, datas)                    \
    auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef(); \
    NodeDefBuilder(node_def.get(), "MaskedSelect", "MaskedSelect")   \
        .Input({"x", data_types[0], shapes[0], datas[0]})            \
        .Input({"mask", data_types[1], shapes[1], datas[1]})         \
        .Output({"y", data_types[2], shapes[2], datas[2]})

#define ADD_CASE(base_type, aicpu_type)                                                                          \
    TEST_F(TEST_MASKED_SELECT_UT, TestMaskedSelect_##aicpu_type)                                                 \
    {                                                                                                            \
        vector<DataType> data_types = {aicpu_type, DT_BOOL, aicpu_type};                                         \
        vector<vector<int64_t>> shapes = {{2, 2}, {2, 2}, {2}};                                                  \
        base_type input[4] = {base_type(1), base_type(2), base_type(3), base_type(4)};                           \
        bool mask[4] = {0, 1, 0, 1};                                                                             \
        base_type output[2];                                                                                     \
        vector<void*> datas = {static_cast<void*>(input), static_cast<void*>(mask), static_cast<void*>(output)}; \
        CREATE_NODEDEF(shapes, data_types, datas);                                                               \
        RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);                                                            \
        EXPECT_EQ(output[0], base_type(2));                                                                      \
        EXPECT_EQ(output[1], base_type(4));                                                                      \
    }

TEST_F(TEST_MASKED_SELECT_UT, TestMaskedSelect_SCALAR_TRUE)
{
    vector<vector<int64_t>> shapes = {{}, {}, {1}};
    vector<DataType> data_types = {DT_INT32, DT_BOOL, DT_INT32};
    int32_t input1[1] = {1};
    bool input2[1] = {1};
    int32_t output[1] = {0};
    vector<void*> datas = {static_cast<void*>(input1), static_cast<void*>(input2), static_cast<void*>(output)};
    CREATE_NODEDEF(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
}

TEST_F(TEST_MASKED_SELECT_UT, TestMaskedSelect_SCALAR_FALSE)
{
    vector<vector<int64_t>> shapes = {{}, {}, {0}};
    vector<DataType> data_types = {DT_INT32, DT_BOOL, DT_INT32};
    int32_t input1[1] = {1};
    bool input2[1] = {0};
    int32_t output[1] = {0};
    vector<void*> datas = {static_cast<void*>(input1), static_cast<void*>(input2), static_cast<void*>(output)};
    CREATE_NODEDEF(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
}

TEST_F(TEST_MASKED_SELECT_UT, UNDEFINED_DTYPE_EXCEPTION)
{
    vector<vector<int64_t>> shapes = {{}, {}, {}};
    vector<DataType> data_types = {DT_UNDEFINED, DT_UNDEFINED, DT_UNDEFINED};
    vector<int32_t> input1 = {1};
    vector<int32_t> input2 = {1};
    vector<int32_t> output = {0};
    vector<void*> datas = {static_cast<void*>(input1.data()), static_cast<void*>(input2.data()),
                           static_cast<void*>(output.data())};
    CREATE_NODEDEF(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_MASKED_SELECT_UT, INPUT_DTYPE_ERROR)
{
    vector<vector<int64_t>> shapes = {{}, {}, {}};
    vector<DataType> data_types = {DT_FLOAT, DT_DOUBLE, DT_DOUBLE};
    float input1[1] = {1.0F};
    double input2[1] = {1.0};
    double output[1] = {0.0};
    vector<void*> datas = {static_cast<void*>(input1), static_cast<void*>(input2), static_cast<void*>(output)};
    CREATE_NODEDEF(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_MASKED_SELECT_UT, INPUT_DTYPE_DISMATCH)
{
    vector<vector<int64_t>> shapes = {{}, {}, {}};
    vector<DataType> data_types = {DT_FLOAT, DT_BOOL, DT_DOUBLE};
    float input1[1] = {1.0F};
    bool input2[1] = {1};
    double output[1] = {0.0};
    vector<void*> datas = {static_cast<void*>(input1), static_cast<void*>(input2), static_cast<void*>(output)};
    CREATE_NODEDEF(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_MASKED_SELECT_UT, INPUT_DTYPE_UNSUPPORT)
{
    vector<vector<int64_t>> shapes = {{}, {}, {}};
    vector<DataType> data_types = {DT_STRING, DT_BOOL, DT_STRING};
    float input1[1] = {1.0F};
    bool input2[1] = {1};
    double output[1] = {0.0};
    vector<void*> datas = {static_cast<void*>(input1), static_cast<void*>(input2), static_cast<void*>(output)};
    CREATE_NODEDEF(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_MASKED_SELECT_UT, BROADCAST_NOT_SUPPORT)
{
    vector<vector<int64_t>> shapes = {{1, 2}, {1, 3}, {1, 3}};
    vector<DataType> data_types = {DT_FLOAT, DT_BOOL, DT_FLOAT};
    float input1[2] = {1.0F};
    bool input2[3] = {1};
    float output[3] = {0.0F};
    vector<void*> datas = {static_cast<void*>(input1), static_cast<void*>(input2), static_cast<void*>(output)};
    CREATE_NODEDEF(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_MASKED_SELECT_UT, BROADCAST_NOT_SAME_LENGTHS)
{
    vector<vector<int64_t>> shapes = {{2, 2}, {2}, {4}};
    vector<DataType> data_types = {DT_FLOAT, DT_BOOL, DT_FLOAT};
    float input1[4] = {1.0F, 1.0F, 1.0F, 1.0F};
    bool input2[2] = {1, 1};
    float output[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    vector<void*> datas = {static_cast<void*>(input1), static_cast<void*>(input2), static_cast<void*>(output)};
    CREATE_NODEDEF(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
}

ADD_CASE(Eigen::half, DT_FLOAT16)

ADD_CASE(Eigen::bfloat16, DT_BFLOAT16)

ADD_CASE(float, DT_FLOAT)

ADD_CASE(double, DT_DOUBLE)

ADD_CASE(int8_t, DT_INT8)

ADD_CASE(int16_t, DT_INT16)

ADD_CASE(int32_t, DT_INT32)

ADD_CASE(int64_t, DT_INT64)

ADD_CASE(uint8_t, DT_UINT8)

ADD_CASE(uint16_t, DT_UINT16)

ADD_CASE(uint32_t, DT_UINT32)

ADD_CASE(uint64_t, DT_UINT64)

ADD_CASE(bool, DT_BOOL)

TEST_F(TEST_MASKED_SELECT_UT, ParallelCompactionPreservesOrder)
{
    constexpr int64_t size = 40001;
    vector<double> input(size);
    vector<double> output(size, -1);
    vector<double> expected;
    auto mask = std::make_unique<bool[]>(size);
    for (int64_t i = 0; i < size; ++i) {
        input[i] = static_cast<double>(i);
        mask[i] = i % 3 != 0;
        if (mask[i]) {
            expected.push_back(input[i]);
        }
    }
    vector<vector<int64_t>> shapes = {{size}, {size}, {size}};
    vector<DataType> data_types = {DT_DOUBLE, DT_BOOL, DT_DOUBLE};
    vector<void*> datas = {input.data(), mask.get(), output.data()};
    CREATE_NODEDEF(shapes, data_types, datas);
    CpuKernelContext ctx(HOST);
    ASSERT_EQ(ctx.Init(node_def.get()), KERNEL_STATUS_OK);
    ASSERT_EQ(CpuKernelRegister::Instance().RunCpuKernel(ctx), KERNEL_STATUS_OK);
    ASSERT_EQ(ctx.Output(0)->NumElements(), static_cast<int64_t>(expected.size()));
    output.resize(expected.size());
    EXPECT_EQ(output, expected);
}

TEST_F(TEST_MASKED_SELECT_UT, BidirectionalBroadcast)
{
    vector<vector<int64_t>> shapes = {{2, 1}, {1, 3}, {6}};
    vector<DataType> data_types = {DT_INT32, DT_BOOL, DT_INT32};
    int32_t input[] = {7, 9};
    bool mask[] = {true, false, true};
    vector<int32_t> output(6, -1);
    vector<void*> datas = {input, mask, output.data()};
    CREATE_NODEDEF(shapes, data_types, datas);
    CpuKernelContext ctx(HOST);
    ASSERT_EQ(ctx.Init(node_def.get()), KERNEL_STATUS_OK);
    ASSERT_EQ(CpuKernelRegister::Instance().RunCpuKernel(ctx), KERNEL_STATUS_OK);
    EXPECT_EQ(ctx.Output(0)->NumElements(), 4);
    EXPECT_EQ((vector<int32_t>(output.begin(), output.begin() + 4)), (vector<int32_t>{7, 7, 9, 9}));
}
