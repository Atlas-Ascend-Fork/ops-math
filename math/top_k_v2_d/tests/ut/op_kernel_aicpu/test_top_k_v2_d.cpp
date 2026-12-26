/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"

#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <limits>
#include "Eigen/Core"

using namespace std;
using namespace aicpu;

namespace {
template <typename T>
struct ValueIndex {
    T value;
    int32_t index;
};

template <typename T>
bool CompareDescending(const ValueIndex<T>& one, const ValueIndex<T>& another)
{
    if (one.value == another.value) {
        return one.index < another.index;
    }
    return one.value > another.value;
}

template <typename T>
bool CompareAscending(const ValueIndex<T>& one, const ValueIndex<T>& another)
{
    if (one.value == another.value) {
        return one.index < another.index;
    }
    return one.value < another.value;
}
} // namespace

class TEST_TOPKV2D_UT : public testing::Test {};

#define CREATE_NODEDEF_V2D(shapes, data_types, datas)              \
    auto node_def = CpuKernelUtils::CreateNodeDef();               \
    NodeDefBuilder(node_def.get(), "TopKV2D", "TopKV2D")           \
        .Input({"x", data_types[0], shapes[0], datas[0]})          \
        .Input({"k", data_types[1], shapes[1], datas[1]})          \
        .Input({"assist_seq", data_types[4], shapes[4], datas[4]}) \
        .Output({"values", data_types[2], shapes[2], datas[2]})    \
        .Output({"indices", data_types[3], shapes[3], datas[3]})   \
        .Attr("sorted", true)                                      \
        .Attr("largest", true)                                     \
        .Attr("dim", -1);

#define CREATE_NODEDEF_V2D_SMALLEST(shapes, data_types, datas)     \
    auto node_def = CpuKernelUtils::CreateNodeDef();               \
    NodeDefBuilder(node_def.get(), "TopKV2D", "TopKV2D")           \
        .Input({"x", data_types[0], shapes[0], datas[0]})          \
        .Input({"k", data_types[1], shapes[1], datas[1]})          \
        .Input({"assist_seq", data_types[4], shapes[4], datas[4]}) \
        .Output({"values", data_types[2], shapes[2], datas[2]})    \
        .Output({"indices", data_types[3], shapes[3], datas[3]})   \
        .Attr("sorted", true)                                      \
        .Attr("largest", false)                                    \
        .Attr("dim", -1);

#define CREATE_NODEDEF_V2D_DIM(shapes, data_types, datas, dim_val) \
    auto node_def = CpuKernelUtils::CreateNodeDef();               \
    NodeDefBuilder(node_def.get(), "TopKV2D", "TopKV2D")           \
        .Input({"x", data_types[0], shapes[0], datas[0]})          \
        .Input({"k", data_types[1], shapes[1], datas[1]})          \
        .Input({"assist_seq", data_types[4], shapes[4], datas[4]}) \
        .Output({"values", data_types[2], shapes[2], datas[2]})    \
        .Output({"indices", data_types[3], shapes[3], datas[3]})   \
        .Attr("sorted", true)                                      \
        .Attr("largest", true)                                     \
        .Attr("dim", dim_val);

#define ADD_CASE_V2D(base_type, aicpu_type)                                                                           \
    TEST_F(TEST_TOPKV2D_UT, TestTopKV2D_##aicpu_type##_LARGEST)                                                       \
    {                                                                                                                 \
        vector<DataType> data_types = {aicpu_type, DT_INT32, aicpu_type, DT_INT32, DT_FLOAT16};                       \
        vector<vector<int64_t>> shapes = {{24}, {}, {7}, {7}, {24}};                                                  \
        base_type input[24];                                                                                          \
        SetRandomValue<base_type>(input, 24);                                                                         \
        vector<ValueIndex<base_type>> output_expect(24);                                                              \
        for (int i = 0; i < 24; i++) {                                                                                \
            output_expect[i].index = i;                                                                               \
            output_expect[i].value = input[i];                                                                        \
        }                                                                                                             \
        sort(output_expect.begin(), output_expect.end(), CompareDescending<base_type>);                               \
        int32_t k = 7;                                                                                                \
        base_type output_value[7] = {(base_type)0};                                                                   \
        int32_t output_index[7] = {0};                                                                                \
        Eigen::half assist_seq[24];                                                                                   \
        for (int i = 0; i < 24; i++) {                                                                                \
            assist_seq[i] = Eigen::half(0.0f);                                                                        \
        }                                                                                                             \
        vector<void*> datas = {(void*)input, (void*)&k, (void*)output_value, (void*)output_index, (void*)assist_seq}; \
        CREATE_NODEDEF_V2D(shapes, data_types, datas);                                                                \
        RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);                                                                 \
        for (int i = 0; i < 7; i++) {                                                                                 \
            EXPECT_EQ(output_value[i], output_expect[i].value);                                                       \
            EXPECT_EQ(output_index[i], output_expect[i].index);                                                       \
        }                                                                                                             \
    }                                                                                                                 \
    TEST_F(TEST_TOPKV2D_UT, TestTopKV2D_##aicpu_type##_SMALLEST)                                                      \
    {                                                                                                                 \
        vector<DataType> data_types = {aicpu_type, DT_INT32, aicpu_type, DT_INT32, DT_FLOAT16};                       \
        vector<vector<int64_t>> shapes = {{24}, {}, {7}, {7}, {24}};                                                  \
        base_type input[24];                                                                                          \
        SetRandomValue<base_type>(input, 24);                                                                         \
        vector<ValueIndex<base_type>> output_expect(24);                                                              \
        for (int i = 0; i < 24; i++) {                                                                                \
            output_expect[i].index = i;                                                                               \
            output_expect[i].value = input[i];                                                                        \
        }                                                                                                             \
        sort(output_expect.begin(), output_expect.end(), CompareAscending<base_type>);                                \
        int32_t k = 7;                                                                                                \
        base_type output_value[7] = {(base_type)0};                                                                   \
        int32_t output_index[7] = {0};                                                                                \
        Eigen::half assist_seq[24];                                                                                   \
        for (int i = 0; i < 24; i++) {                                                                                \
            assist_seq[i] = Eigen::half(0.0f);                                                                        \
        }                                                                                                             \
        vector<void*> datas = {(void*)input, (void*)&k, (void*)output_value, (void*)output_index, (void*)assist_seq}; \
        CREATE_NODEDEF_V2D_SMALLEST(shapes, data_types, datas);                                                       \
        RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);                                                                 \
        for (int i = 0; i < 7; i++) {                                                                                 \
            EXPECT_EQ(output_value[i], output_expect[i].value);                                                       \
            EXPECT_EQ(output_index[i], output_expect[i].index);                                                       \
        }                                                                                                             \
    }                                                                                                                 \
    TEST_F(TEST_TOPKV2D_UT, TestTopKV2D_##aicpu_type##_SECOND_LAST_DIM)                                               \
    {                                                                                                                 \
        vector<DataType> data_types = {aicpu_type, DT_INT32, aicpu_type, DT_INT32, DT_FLOAT16};                       \
        vector<vector<int64_t>> shapes = {{2, 3, 4}, {}, {2, 2, 4}, {2, 2, 4}, {2, 3, 4}};                            \
        base_type input[24];                                                                                          \
        for (int i = 0; i < 24; i++) {                                                                                \
            input[i] = base_type(i + 1);                                                                              \
        }                                                                                                             \
        base_type output_value_expect[16] = {base_type(9),  base_type(10), base_type(11), base_type(12),              \
                                             base_type(5),  base_type(6),  base_type(7),  base_type(8),               \
                                             base_type(21), base_type(22), base_type(23), base_type(24),              \
                                             base_type(17), base_type(18), base_type(19), base_type(20)};             \
        int32_t output_index_expect[16] = {2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1};                           \
        int32_t k = 2;                                                                                                \
        base_type output_value[16] = {(base_type)0};                                                                  \
        int32_t output_index[16] = {0};                                                                               \
        Eigen::half assist_seq[24];                                                                                   \
        for (int i = 0; i < 24; i++) {                                                                                \
            assist_seq[i] = Eigen::half(0.0f);                                                                        \
        }                                                                                                             \
        vector<void*> datas = {(void*)input, (void*)&k, (void*)output_value, (void*)output_index, (void*)assist_seq}; \
        CREATE_NODEDEF_V2D_DIM(shapes, data_types, datas, -2);                                                        \
        RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);                                                                 \
        for (int i = 0; i < 16; i++) {                                                                                \
            EXPECT_EQ(output_value[i], output_value_expect[i]);                                                       \
            EXPECT_EQ(output_index[i], output_index_expect[i]);                                                       \
        }                                                                                                             \
    }

TEST_F(TEST_TOPKV2D_UT, TestTopKV2D_KVALUE_EXCEPTION)
{
    vector<DataType> data_types = {DT_INT64, DT_INT32, DT_INT64, DT_INT32, DT_FLOAT16};
    vector<vector<int64_t>> shapes = {{24}, {}, {7}, {7}, {24}};
    int64_t input[24];
    SetRandomValue<int64_t>(input, 24);
    int32_t k = -1;
    int64_t output_value[7] = {(int64_t)0};
    int32_t output_index[7] = {0};
    Eigen::half assist_seq[24];
    for (int i = 0; i < 24; i++) {
        assist_seq[i] = Eigen::half(0.0f);
    }
    vector<void*> datas = {(void*)input, (void*)&k, (void*)output_value, (void*)output_index, (void*)assist_seq};
    CREATE_NODEDEF_V2D(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_TOPKV2D_UT, TestTopKV2D_INPUT_DATADYPE_EXCEPTION)
{
    vector<DataType> data_types = {DT_BOOL, DT_INT32, DT_BOOL, DT_INT32, DT_FLOAT16};
    vector<vector<int64_t>> shapes = {{24}, {}, {7}, {7}, {24}};
    bool input[24];
    SetRandomValue<bool>(input, 24);
    int32_t k = 7;
    bool output_value[7] = {(bool)0};
    int32_t output_index[7] = {0};
    Eigen::half assist_seq[24];
    for (int i = 0; i < 24; i++) {
        assist_seq[i] = Eigen::half(0.0f);
    }
    vector<void*> datas = {(void*)input, (void*)&k, (void*)output_value, (void*)output_index, (void*)assist_seq};
    CREATE_NODEDEF_V2D(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

ADD_CASE_V2D(Eigen::half, DT_FLOAT16)

ADD_CASE_V2D(float, DT_FLOAT)

ADD_CASE_V2D(double, DT_DOUBLE)

ADD_CASE_V2D(int8_t, DT_INT8)

ADD_CASE_V2D(int16_t, DT_INT16)

ADD_CASE_V2D(int32_t, DT_INT32)

ADD_CASE_V2D(int64_t, DT_INT64)

ADD_CASE_V2D(uint8_t, DT_UINT8)

ADD_CASE_V2D(uint16_t, DT_UINT16)

ADD_CASE_V2D(uint32_t, DT_UINT32)

ADD_CASE_V2D(uint64_t, DT_UINT64)

namespace {
template <typename T>
void CheckTopOne(DataType dtype, T first, T second, bool largest, int32_t expected_index)
{
    T input[] = {first, second};
    Eigen::half assist[2]{};
    int32_t k = 1;
    T value{};
    int32_t index = -1;
    auto node_def = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "TopKV2D", "TopKV2D")
        .Input({"x", dtype, {2}, input})
        .Input({"k", DT_INT32, {}, &k})
        .Input({"assist_seq", DT_FLOAT16, {2}, assist})
        .Output({"values", dtype, {1}, &value})
        .Output({"indices", DT_INT32, {1}, &index})
        .Attr("sorted", true)
        .Attr("largest", largest)
        .Attr("dim", -1);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(value, input[expected_index]);
    EXPECT_EQ(index, expected_index);
}

template <typename T>
void CheckFloatingOrder(DataType dtype)
{
    const T one = 1;
    const T inf = std::numeric_limits<T>::infinity();
    const T adjacent = std::nextafter(one, inf);
    CheckTopOne(dtype, one, adjacent, true, 1);
    CheckTopOne(dtype, adjacent, one, false, 1);
    CheckTopOne(dtype, one, inf, true, 1);
    CheckTopOne(dtype, one, -inf, false, 1);
    CheckTopOne(dtype, inf, inf, true, 0);
}
} // namespace

TEST_F(TEST_TOPKV2D_UT, AdjacentValuesAndInfinities)
{
    CheckFloatingOrder<float>(DT_FLOAT);
    CheckFloatingOrder<double>(DT_DOUBLE);
}

namespace {
constexpr int32_t kTopPairSize = 2;

template <std::size_t row_size>
void CheckHalfTopPair(std::array<Eigen::half, row_size>& input, bool largest,
                      const std::array<int32_t, kTopPairSize>& expected_indices)
{
    std::array<Eigen::half, row_size> assist{};
    std::array<Eigen::half, kTopPairSize> values{};
    std::array<int32_t, kTopPairSize> indices{};
    const auto input_size = static_cast<int64_t>(row_size);
    int32_t k = kTopPairSize;
    auto node_def = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "TopKV2D", "TopKV2D")
        .Input({"x", DT_FLOAT16, {input_size}, input.data()})
        .Input({"k", DT_INT32, {}, &k})
        .Input({"assist_seq", DT_FLOAT16, {input_size}, assist.data()})
        .Output({"values", DT_FLOAT16, {kTopPairSize}, values.data()})
        .Output({"indices", DT_INT32, {kTopPairSize}, indices.data()})
        .Attr("sorted", true)
        .Attr("largest", largest)
        .Attr("dim", -1);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(indices, expected_indices);
    for (std::size_t i = 0; i < values.size(); ++i) {
        const float actual = static_cast<float>(values[i]);
        const float expected = static_cast<float>(input[expected_indices[i]]);
        EXPECT_TRUE(std::isnan(expected) ? std::isnan(actual) : expected == actual);
    }
}
} // namespace

TEST_F(TEST_TOPKV2D_UT, HeapSelectsFiniteValueNextToInfinityWithTrailingNaN)
{
    constexpr std::size_t heap_row_size = 65;
    constexpr std::size_t infinity_index = 1;
    constexpr std::size_t second_value_index = 2;
    std::array<Eigen::half, heap_row_size> input{};
    const float infinity = std::numeric_limits<float>::infinity();
    const Eigen::half nan(std::numeric_limits<float>::quiet_NaN());
    for (const bool largest : {true, false}) {
        const float sign = largest ? 1.0F : -1.0F;
        input[0] = Eigen::half(sign);
        input[infinity_index] = Eigen::half(sign * infinity);
        input[second_value_index] = Eigen::half(sign * static_cast<float>(second_value_index));
        input.back() = nan;
        CheckHalfTopPair(input, largest, {infinity_index, second_value_index});
    }
}

TEST_F(TEST_TOPKV2D_UT, LargeMixedHalfRowsKeepCanndevHeapOrder)
{
    constexpr int32_t input_size = 80;
    constexpr int32_t output_size = 21;
    constexpr int32_t finite_cycle = 17;
    constexpr int32_t finite_offset = 8;
    const std::array<int32_t, output_size> largest = {1, 16, 15, 14, 2, 13, 12, 11, 10, 9, 3,
                                                      4, 8,  7,  6,  5, 20, 19, 18, 17, 0};
    const std::array<int32_t, output_size> smallest = {2, 17, 18, 19, 20, 5,  1,  6,  7,  3, 4,
                                                       8, 9,  10, 11, 12, 13, 14, 15, 16, 0};
    const Eigen::half nan(std::numeric_limits<float>::quiet_NaN());
    const float inf = std::numeric_limits<float>::infinity();
    std::array<Eigen::half, input_size> input{};
    for (int32_t i = 0; i < input_size; ++i) {
        input[i] = Eigen::half(static_cast<float>((i % finite_cycle) - finite_offset));
    }
    input[0] = nan;
    input[1] = Eigen::half(inf);
    input[2] = Eigen::half(-inf);
    input[3] = Eigen::half(0.0F);
    input[4] = Eigen::half(-0.0F);
    input.back() = nan;
    std::array<Eigen::half, input_size> assist{};
    int32_t k = output_size;
    for (const bool take_largest : {true, false}) {
        std::array<Eigen::half, output_size> values{};
        std::array<int32_t, output_size> indices{};
        auto node_def = CpuKernelUtils::CreateNodeDef();
        NodeDefBuilder(node_def.get(), "TopKV2D", "TopKV2D")
            .Input({"x", DT_FLOAT16, {input_size}, input.data()})
            .Input({"k", DT_INT32, {}, &k})
            .Input({"assist_seq", DT_FLOAT16, {input_size}, assist.data()})
            .Output({"values", DT_FLOAT16, {output_size}, values.data()})
            .Output({"indices", DT_INT32, {output_size}, indices.data()})
            .Attr("sorted", true)
            .Attr("largest", take_largest)
            .Attr("dim", -1);
        RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
        ASSERT_EQ(indices, take_largest ? largest : smallest);
        for (std::size_t i = 0; i < indices.size(); ++i) {
            const float expected = static_cast<float>(input[indices[i]]);
            const float actual = static_cast<float>(values[i]);
            EXPECT_TRUE(std::isnan(expected) ? std::isnan(actual) : expected == actual);
        }
    }
}
