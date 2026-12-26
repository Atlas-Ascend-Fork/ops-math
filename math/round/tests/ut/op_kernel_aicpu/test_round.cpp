/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "Eigen/Core"
#include "gtest/gtest.h"
#include <limits>
#ifndef private
#define private public
#define protected public
#endif
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"
#include <cmath>
#undef private
#undef protected

using namespace std;
using namespace aicpu;

class TEST_ROUND_UT : public testing::Test {};

template <typename T>
void CalcExpectFunc(const NodeDef& node_def, T expect_out[])
{
    auto input0 = node_def.MutableInputs(0);
    T* input0_data = (T*)input0->GetData();
    int64_t input0_num = input0->NumElements();
    for (int64_t i = 0; i < input0_num; ++i) {
        expect_out[i] = std::round(input0_data[i]);
    }
}

#define CREATE_NODEDEF(shapes, data_types, datas, decimals)          \
    auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef(); \
    NodeDefBuilder(node_def.get(), "Round", "Round")                 \
        .Input({"input", data_types[0], shapes[0], datas[0]})        \
        .Output({"output", data_types[1], shapes[1], datas[1]})      \
        .Attr("decimals", decimals);

#define ADD_CASE(base_type, aicpu_type)                         \
    TEST_F(TEST_ROUND_UT, TestRound_##aicpu_type)               \
    {                                                           \
        vector<DataType> data_types = {aicpu_type, aicpu_type}; \
        vector<vector<int64_t>> shapes = {{4}, {4}};            \
        base_type input[4];                                     \
        SetRandomValue<base_type>(input, 4);                    \
        base_type output[4] = {(base_type)0};                   \
        vector<void*> datas = {(void*)input, (void*)output};    \
        int64_t decimals = 0;                                   \
        CREATE_NODEDEF(shapes, data_types, datas, decimals);    \
        RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);           \
        base_type expect_out[4] = {(base_type)0};               \
        CalcExpectFunc(*node_def.get(), expect_out);            \
        CompareResult<base_type>(output, expect_out, 4);        \
    }

ADD_CASE(float, DT_FLOAT)

ADD_CASE(double, DT_DOUBLE)

ADD_CASE(int32_t, DT_INT32)

ADD_CASE(int64_t, DT_INT64)

TEST_F(TEST_ROUND_UT, Input_DT_UINT64_Error)
{
    vector<DataType> data_types = {DT_UINT64, DT_UINT64};
    vector<vector<int64_t>> shapes = {{4}, {4}};
    uint64_t input[4];
    SetRandomValue<uint64_t>(input, 4);
    uint64_t output[4] = {(uint64_t)0};
    vector<void*> datas = {(void*)input, (void*)output};
    int64_t decimals = 0;
    CREATE_NODEDEF(shapes, data_types, datas, decimals);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

template <typename T1, typename T2>
void RunRoundKernel(vector<DataType> data_types, vector<vector<int64_t>>& shapes, int64_t decimals,
                    const T1* input1_data, const T2* output_exp_data, bool check_zero_sign = false)
{
    uint64_t input1_size = CalTotalElements(shapes, 0);
    T1* input1 = new T1[input1_size];

    for (uint64_t i = 0; i < input1_size; ++i) {
        input1[i] = input1_data[i];
    }

    uint64_t output_size = CalTotalElements(shapes, 1);
    T2* output = new T2[output_size];
    vector<void*> datas = {(void*)input1, (void*)output};

    CREATE_NODEDEF(shapes, data_types, datas, decimals);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);

    T2* output_exp = new T2[output_size];
    for (uint64_t i = 0; i < output_size; ++i) {
        output_exp[i] = output_exp_data[i];
    }

    bool compare = CompareResult(output, output_exp, output_size);
    EXPECT_EQ(compare, true);
    if (check_zero_sign) {
        for (uint64_t i = 0; i < output_size; ++i) {
            if (output_exp[i] == T2(0)) {
                EXPECT_EQ(output[i], T2(0)) << "index " << i;
                EXPECT_EQ(std::signbit(output[i]), std::signbit(output_exp[i])) << "index " << i;
            }
        }
    }
    delete[] input1;
    delete[] output;
    delete[] output_exp;
}

TEST_F(TEST_ROUND_UT, Int32RoundToTens)
{
    vector<vector<int64_t>> shapes = {{10}, {10}};
    const int32_t input[] = {15, -15, 25, -25, 150, 1234567, -6, -5, 5, 6};
    const int32_t expected[] = {20, -20, 20, -20, 150, 1234570, -10, 0, 0, 10};
    RunRoundKernel({DT_INT32, DT_INT32}, shapes, -1, input, expected);
}

TEST_F(TEST_ROUND_UT, Int32RoundToHundreds)
{
    vector<vector<int64_t>> shapes = {{6}, {6}};
    const int32_t input[] = {-250, -150, -51, 51, 150, 250};
    const int32_t expected[] = {-200, -200, -100, 100, 200, 200};
    RunRoundKernel({DT_INT32, DT_INT32}, shapes, -2, input, expected);
}

TEST_F(TEST_ROUND_UT, Int32ScaleBoundaries)
{
    vector<vector<int64_t>> shapes = {{4}, {4}};
    constexpr int32_t lo = std::numeric_limits<int32_t>::min();
    constexpr int32_t hi = std::numeric_limits<int32_t>::max();
    const int32_t input[] = {lo, hi, 2147483645, -2147483645};
    const int32_t tens[] = {lo, lo, 2147483640, -2147483640};
    const int32_t billions[] = {-2000000000, 2000000000, 2000000000, -2000000000};
    const int32_t zeros[] = {0, 0, 0, 0};
    RunRoundKernel({DT_INT32, DT_INT32}, shapes, -1, input, tens);
    RunRoundKernel({DT_INT32, DT_INT32}, shapes, -9, input, billions);
    RunRoundKernel({DT_INT32, DT_INT32}, shapes, -10, input, zeros);
    RunRoundKernel({DT_INT32, DT_INT32}, shapes, std::numeric_limits<int64_t>::min(), input, zeros);
    RunRoundKernel({DT_INT32, DT_INT32}, shapes, 0, input, input);
    RunRoundKernel({DT_INT32, DT_INT32}, shapes, 2, input, input);
}

TEST_F(TEST_ROUND_UT, Int64HalfToEven)
{
    vector<vector<int64_t>> shapes = {{6}, {6}};
    const int64_t input[] = {-5, -15, -25, 5, 15, 25};
    const int64_t expected[] = {0, -20, -20, 0, 20, 20};
    RunRoundKernel({DT_INT64, DT_INT64}, shapes, -1, input, expected);
}

TEST_F(TEST_ROUND_UT, Int64RoundToTens)
{
    vector<vector<int64_t>> shapes = {{10}, {10}};
    const int64_t input[] = {-35, -16, -9, -6, 0, 6, 10, 11, 35, 1234567};
    const int64_t expected[] = {-40, -20, -10, -10, 0, 10, 10, 10, 40, 1234570};
    RunRoundKernel({DT_INT64, DT_INT64}, shapes, -1, input, expected);
}

TEST_F(TEST_ROUND_UT, Int64RoundToHundreds)
{
    vector<vector<int64_t>> shapes = {{6}, {6}};
    const int64_t input[] = {-150, -250, -99, -50, 150, 250};
    const int64_t expected[] = {-200, -200, -100, 0, 200, 200};
    RunRoundKernel({DT_INT64, DT_INT64}, shapes, -2, input, expected);
}

TEST_F(TEST_ROUND_UT, Int64BeyondDoublePrecision)
{
    vector<vector<int64_t>> shapes = {{4}, {4}};
    const int64_t input[] = {9007199254740995LL, 9007199254740994LL, -9007199254740995LL, -9007199254740994LL};
    const int64_t expected[] = {9007199254741000LL, 9007199254740990LL, -9007199254741000LL, -9007199254740990LL};
    RunRoundKernel({DT_INT64, DT_INT64}, shapes, -1, input, expected);
}

TEST_F(TEST_ROUND_UT, Int64ScaleBoundaries)
{
    vector<vector<int64_t>> shapes = {{2}, {2}};
    constexpr int64_t lo = std::numeric_limits<int64_t>::min();
    constexpr int64_t hi = std::numeric_limits<int64_t>::max();
    const int64_t input[] = {lo, hi};
    const int64_t bounded[] = {lo / 10 * 10, hi / 10 * 10};
    const int64_t large[] = {-9000000000000000000LL, 9000000000000000000LL};
    const int64_t zeros[] = {0, 0};
    RunRoundKernel({DT_INT64, DT_INT64}, shapes, -1, input, bounded);
    RunRoundKernel({DT_INT64, DT_INT64}, shapes, -18, input, large);
    RunRoundKernel({DT_INT64, DT_INT64}, shapes, -19, input, zeros);
    RunRoundKernel({DT_INT64, DT_INT64}, shapes, lo, input, zeros);
    RunRoundKernel({DT_INT64, DT_INT64}, shapes, 0, input, input);
    RunRoundKernel({DT_INT64, DT_INT64}, shapes, 2, input, input);
    RunRoundKernel({DT_INT64, DT_INT64}, shapes, hi, input, input);
}

TEST_F(TEST_ROUND_UT, Input_DT_FLOAT32_WITH_DECIMALS_1)
{
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    vector<vector<int64_t>> shapes = {{4, 4}, {4, 4}};
    const float input1_data[] = {6.2675395f,  -1.4176291f, 3.4629595f, -5.394341f,   -2.8289938f, -5.5214853f,
                                 -7.9450874f, 2.382679f,   6.640656f,  -0.08286998f, 3.7438624f,  3.4867163f,
                                 -0.7270659f, 0.87583184f, 9.734853f,  4.1450114f};
    const float output_exp_data[] = {6.3f, -1.4f, 3.5f, -5.4f, -2.8f, -5.5f, -7.9f, 2.4f,
                                     6.6f, -0.1f, 3.7f, 3.5f,  -0.7f, 0.9f,  9.7f,  4.1f};

    RunRoundKernel<float, float>(data_types, shapes, 1, input1_data, output_exp_data);
}

TEST_F(TEST_ROUND_UT, Input_DT_FLOAT32_WITH_DECIMALS_3)
{
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    vector<vector<int64_t>> shapes = {{4, 4}, {4, 4}};
    const float input1_data[] = {6.2675395f,  -1.4176291f, 3.4629595f, -5.394341f,   -2.8289938f, -5.5214853f,
                                 -7.9450874f, 2.382679f,   6.640656f,  -0.08286998f, 3.7438624f,  3.4867163f,
                                 -0.7270659f, 0.87583184f, 9.734853f,  4.1450114f};
    const float output_exp_data[] = {10.0f, -0.0f, 0.0f, -10.0f, -0.0f, -10.0f, -10.0f, 0.0f,
                                     10.0f, -0.0f, 0.0f, 0.0f,   -0.0f, 0.0f,   10.0f,  0.0f};

    RunRoundKernel<float, float>(data_types, shapes, -1, input1_data, output_exp_data);
}

TEST_F(TEST_ROUND_UT, Input_DT_FLOAT64_WITH_DECIMALS_1)
{
    vector<DataType> data_types = {DT_DOUBLE, DT_DOUBLE};
    vector<vector<int64_t>> shapes = {{4, 4}, {4, 4}};
    const double input1_data[] = {6.267539549051225,   -1.417629153086562,   3.462959626471891,  -5.394341160937996,
                                  -2.8289938691491923, -5.521485489869223,   -7.945087511045936, 2.382679030305246,
                                  6.64065611902118,    -0.08286997928567885, 3.7438623618393585, 3.4867161584126123,
                                  -0.7270658933236245, 0.8758318294360041,   9.734852974591487,  4.145011300751571};
    const double output_exp_data[] = {6.3, -1.4, 3.5, -5.4, -2.8, -5.5, -7.9, 2.4,
                                      6.6, -0.1, 3.7, 3.5,  -0.7, 0.9,  9.7,  4.1};

    RunRoundKernel<double, double>(data_types, shapes, 1, input1_data, output_exp_data);
}

TEST_F(TEST_ROUND_UT, DATA_IS_POINT_FIVE)
{
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    vector<vector<int64_t>> shapes = {{1}, {1}};
    float_t input[1] = {-79.2500};
    float_t output1[1] = {0.0f};
    vector<void*> datas = {(void*)input, (void*)output1};
    CREATE_NODEDEF(shapes, data_types, datas, 1);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
}

TEST_F(TEST_ROUND_UT, FloatValuesAroundHalf)
{
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    vector<vector<int64_t>> shapes = {{6}, {6}};
    const float input[] = {std::nextafter(3.5f, 3.0f),   3.5f,  std::nextafter(3.5f, 4.0f),
                           std::nextafter(-2.5f, -3.0f), -2.5f, std::nextafter(-2.5f, -2.0f)};
    const float expected[] = {3.0f, 4.0f, 4.0f, -3.0f, -2.0f, -2.0f};
    RunRoundKernel<float, float>(data_types, shapes, 0, input, expected);
}

TEST_F(TEST_ROUND_UT, DoubleValuesAroundHalf)
{
    vector<DataType> data_types = {DT_DOUBLE, DT_DOUBLE};
    vector<vector<int64_t>> shapes = {{6}, {6}};
    const double input[] = {std::nextafter(1.5, 1.0),   1.5,  std::nextafter(1.5, 2.0),
                            std::nextafter(-0.5, -1.0), -0.5, std::nextafter(-0.5, 0.0)};
    const double expected[] = {1.0, 2.0, 2.0, -1.0, -0.0, -0.0};
    RunRoundKernel<double, double>(data_types, shapes, 0, input, expected, true);
}

TEST_F(TEST_ROUND_UT, FloatPreservesZeroSign)
{
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    vector<vector<int64_t>> shapes = {{6}, {6}};
    const float input[] = {-0.5f, std::nextafter(-0.5f, 0.0f), -0.0f, 0.0f, 0.25f, 0.5f};
    const float expected[] = {-0.0f, -0.0f, -0.0f, 0.0f, 0.0f, 0.0f};
    RunRoundKernel<float, float>(data_types, shapes, 0, input, expected, true);
}

TEST_F(TEST_ROUND_UT, DoubleValuesAroundHalfAfterScaling)
{
    vector<DataType> data_types = {DT_DOUBLE, DT_DOUBLE};
    vector<vector<int64_t>> positive_shapes = {{1}, {1}};
    const double positive_input[] = {0.00015};
    const double positive_expected[] = {0.0001};
    RunRoundKernel<double, double>(data_types, positive_shapes, 4, positive_input, positive_expected);

    vector<vector<int64_t>> negative_shapes = {{3}, {3}};
    const double negative_input[] = {std::nextafter(15.0, 10.0), 15.0, std::nextafter(15.0, 20.0)};
    const double negative_expected[] = {10.0, 20.0, 20.0};
    RunRoundKernel<double, double>(data_types, negative_shapes, -1, negative_input, negative_expected);
}

TEST_F(TEST_ROUND_UT, HalfAdjacentToTie)
{
    constexpr int64_t count = 5;
    const Eigen::half belowHalf(0.499755859375F);
    const Eigen::half belowOneAndHalf(1.4990234375F);
    const Eigen::half belowNegativeHalf(-0.50048828125F);
    Eigen::half input[count] = {belowHalf, -belowHalf, belowOneAndHalf, -belowOneAndHalf, belowNegativeHalf};
    Eigen::half output[count] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "Round", "Round")
        .Input({"x", DT_FLOAT16, {count}, input})
        .Output({"y", DT_FLOAT16, {count}, output})
        .Attr("decimals", int64_t{0});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(static_cast<float>(output[0]), 0.0F);
    EXPECT_TRUE(std::signbit(static_cast<float>(output[1])));
    EXPECT_EQ(static_cast<float>(output[1]), 0.0F);
    EXPECT_EQ(static_cast<float>(output[2]), 1.0F);
    EXPECT_EQ(static_cast<float>(output[3]), -1.0F);
    EXPECT_EQ(static_cast<float>(output[4]), -1.0F);
}
