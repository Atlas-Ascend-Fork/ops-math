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
#include "infershape_context_faker.h"
#include "base/registry/op_impl_space_registry_v2.h"

class RandomUniformIntV2InferShapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "random_uniform_int_v2 SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "random_uniform_int_v2 TearDown" << std::endl; }
};

static std::vector<int64_t> ToVector(const gert::Shape& shape)
{
    size_t shapeSize = shape.GetDimNum();
    std::vector<int64_t> shapeVec(shapeSize, 0);
    for (size_t i = 0; i < shapeSize; i++) {
        shapeVec[i] = shape.GetDim(i);
    }
    return shapeVec;
}

template <typename T>
gert::Tensor* ConstructInputConstTensor(std::unique_ptr<uint8_t[]>& input_tensor_holder,
                                        const std::vector<T>& const_value, ge::DataType const_dtype)
{
    size_t shape_size = const_value.size();
    std::cout << " shape_size:" << shape_size << std::endl;
    auto input_tensor = reinterpret_cast<gert::Tensor*>(input_tensor_holder.get());
    gert::Tensor tensor({{shape_size}, {shape_size}},       // shape
                        {ge::FORMAT_ND, ge::FORMAT_ND, {}}, // format
                        gert::kFollowing,                   // placement
                        const_dtype,                        // dt
                        nullptr);
    std::memcpy(input_tensor, &tensor, sizeof(gert::Tensor));
    auto tensor_data = reinterpret_cast<T*>(input_tensor + 1);
    for (size_t i = 0; i < shape_size; i++) {
        tensor_data[i] = const_value[i];
        std::cout << " const_value:" << const_value[i] << std::endl;
    }

    input_tensor->SetData(gert::TensorData(tensor_data, nullptr));
    return input_tensor;
}

static void ExeTestCase(std::vector<std::vector<int64_t>> expectResults,
                        const std::vector<gert::StorageShape>& inputShapes, // 存储所有输入StorageShape参数
                        const std::vector<ge::DataType>& dtypes,            // 存储所有DataType参数
                        const std::vector<int32_t> input1Values, const std::vector<int64_t> input2Values,
                        const std::vector<int64_t> input3Values, const std::vector<int64_t> input4Values,
                        std::vector<gert::StorageShape*>& outStorageShape,
                        ge::graphStatus testCaseResult = ge::GRAPH_SUCCESS)
{
    // 从vector中取出对应参数（保持原顺序）
    const auto& shapeStorageShape = inputShapes[0];
    const auto& minStorageShape = inputShapes[1];
    const auto& maxStorageShape = inputShapes[2];
    const auto& offsetStorageShape = inputShapes[3];

    ge::DataType input1Dtype = dtypes[0];
    ge::DataType input2Dtype = dtypes[1];
    ge::DataType input3Dtype = dtypes[2];

    auto shape_input_tensor = std::unique_ptr<uint8_t[]>(
        new uint8_t[sizeof(gert::Tensor) + sizeof(int32_t) * input1Values.size()]);
    auto shape_tensor = ConstructInputConstTensor<int32_t>(shape_input_tensor, input1Values, ge::DT_INT32);
    auto min_input_tensor = std::unique_ptr<uint8_t[]>(
        new uint8_t[sizeof(gert::Tensor) + sizeof(int64_t) * input2Values.size()]);
    auto min_tensor = ConstructInputConstTensor<int64_t>(min_input_tensor, input2Values, ge::DT_INT64);
    auto max_input_tensor = std::unique_ptr<uint8_t[]>(
        new uint8_t[sizeof(gert::Tensor) + sizeof(int64_t) * input3Values.size()]);
    auto max_tensor = ConstructInputConstTensor<int64_t>(max_input_tensor, input3Values, ge::DT_INT64);
    auto offset_input_tensor = std::unique_ptr<uint8_t[]>(new uint8_t[sizeof(gert::Tensor) + sizeof(int64_t)]);
    auto offset_tensor = ConstructInputConstTensor<int64_t>(offset_input_tensor, input4Values, ge::DT_INT64);

    /* make infershape context */
    std::vector<gert::Tensor*> inputTensors = {shape_tensor, min_tensor, max_tensor, offset_tensor};

    std::vector<gert::StorageShape*> outputShapes = outStorageShape;
    auto contextHolder = gert::InferShapeContextFaker()
                             .SetOpType("RandomUniformIntV2")
                             .NodeIoNum(4, 2)
                             .NodeInputTd(0, input1Dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, input2Dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(2, input2Dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(3, input3Dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, input2Dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(1, input3Dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputTensors(inputTensors)
                             .OutputShapes(outputShapes)
                             .Build();

    /* get infershape func */
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    auto inferShapeFunc = spaceRegistry->GetOpImpl("RandomUniformIntV2")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    /* do infershape */
    EXPECT_EQ(inferShapeFunc(contextHolder.GetContext()), testCaseResult);
    for (size_t i = 0; i < expectResults.size(); i++) {
        EXPECT_EQ(ToVector(*contextHolder.GetContext()->GetOutputShape(i)), expectResults[i]);
    }
}

TEST_F(RandomUniformIntV2InferShapeTest, random_uniform_int_v2_infershape_case_0)
{
    // 用vector存储同类型参数（顺序与原参数列表一致）
    std::vector<gert::StorageShape> inputShapes = {
        {{32, 512}, {32, 512}},
        {{1}, {1}},
        {{1}, {1}},
        {{1}, {1}},
    };
    std::vector<ge::DataType> dtypes = {ge::DT_INT32, ge::DT_INT64, ge::DT_INT64};

    std::vector<int32_t> input1Values = {32, 512};
    std::vector<int64_t> input2Values = {1};
    std::vector<int64_t> input3Values = {10};
    std::vector<int64_t> input4Values = {0};
    std::vector<std::vector<int64_t>> expectResult = {{32, 512}, {1}};
    std::vector<gert::StorageShape*> outStorageShape = {};

    // 简化后的函数调用
    ExeTestCase(expectResult, inputShapes, dtypes, input1Values, input2Values, input3Values, input4Values,
                outStorageShape, ge::GRAPH_SUCCESS);
}

// 构造任意维度(支持 -1 未知维、-2 未知rank)的 StorageShape
static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape storageShape;
    gert::Shape& storage = storageShape.MutableStorageShape();
    storage.SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        storage.SetDim(i, dims[i]);
    }
    gert::Shape& origin = storageShape.MutableOriginShape();
    origin.SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        origin.SetDim(i, dims[i]);
    }
    return storageShape;
}

// 构造 shape 输入张量；data 为 nullptr 时表示常量数据缺失(GetData 返回 nullptr)
template <typename T>
static gert::Tensor* BuildShapeTensor(std::unique_ptr<uint8_t[]>& holder, const std::vector<int64_t>& dims,
                                      ge::DataType dtype, const std::vector<T>* data)
{
    size_t dataBytes = (data == nullptr) ? 0U : sizeof(T) * data->size();
    holder = std::unique_ptr<uint8_t[]>(new uint8_t[sizeof(gert::Tensor) + dataBytes]);
    auto tensorPtr = reinterpret_cast<gert::Tensor*>(holder.get());
    auto dataPtr = reinterpret_cast<T*>(tensorPtr + 1);
    void* addr = (data != nullptr && !data->empty()) ? static_cast<void*>(dataPtr) : nullptr;
    gert::StorageShape storageShape = MakeStorageShape(dims);
    // kOnHost: GetData 返回 TensorData 中记录的地址；addr 为空时可模拟常量数据缺失(GetData == nullptr)
    gert::Tensor tensor(storageShape, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, gert::kOnHost, dtype, addr);
    std::memcpy(tensorPtr, &tensor, sizeof(gert::Tensor));
    if (addr != nullptr) {
        for (size_t i = 0; i < data->size(); ++i) {
            dataPtr[i] = (*data)[i];
        }
    }
    return tensorPtr;
}

static void RunInferShapeCase(const std::vector<int64_t>& shapeDims, ge::DataType shapeDtype,
                              const std::vector<int32_t>* data32, const std::vector<int64_t>* data64,
                              ge::graphStatus expectStatus, const std::vector<int64_t>& expectOut0,
                              const std::vector<int64_t>& expectOut1, bool checkOut0 = true)
{
    std::unique_ptr<uint8_t[]> shapeHolder;
    gert::Tensor* shapeTensor = nullptr;
    if (shapeDtype == ge::DT_INT64) {
        shapeTensor = BuildShapeTensor<int64_t>(shapeHolder, shapeDims, shapeDtype, data64);
    } else {
        shapeTensor = BuildShapeTensor<int32_t>(shapeHolder, shapeDims, shapeDtype, data32);
    }

    std::vector<int64_t> minValues = {1};
    std::vector<int64_t> maxValues = {10};
    std::vector<int64_t> offsetValues = {0};
    // ConstructInputConstTensor 需要调用方预先分配好 buffer
    std::unique_ptr<uint8_t[]> minHolder(new uint8_t[sizeof(gert::Tensor) + sizeof(int64_t) * minValues.size()]);
    std::unique_ptr<uint8_t[]> maxHolder(new uint8_t[sizeof(gert::Tensor) + sizeof(int64_t) * maxValues.size()]);
    std::unique_ptr<uint8_t[]> offsetHolder(new uint8_t[sizeof(gert::Tensor) + sizeof(int64_t) * offsetValues.size()]);
    auto minTensor = ConstructInputConstTensor<int64_t>(minHolder, minValues, ge::DT_INT64);
    auto maxTensor = ConstructInputConstTensor<int64_t>(maxHolder, maxValues, ge::DT_INT64);
    auto offsetTensor = ConstructInputConstTensor<int64_t>(offsetHolder, offsetValues, ge::DT_INT64);

    std::vector<gert::Tensor*> inputTensors = {shapeTensor, minTensor, maxTensor, offsetTensor};
    std::vector<gert::StorageShape*> outputShapes = {};
    auto contextHolder = gert::InferShapeContextFaker()
                             .SetOpType("RandomUniformIntV2")
                             .NodeIoNum(4, 2)
                             .NodeInputTd(0, shapeDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(3, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputTensors(inputTensors)
                             .OutputShapes(outputShapes)
                             .Build();

    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    auto inferShapeFunc = spaceRegistry->GetOpImpl("RandomUniformIntV2")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    EXPECT_EQ(inferShapeFunc(contextHolder.GetContext()), expectStatus);
    if (checkOut0) {
        EXPECT_EQ(ToVector(*contextHolder.GetContext()->GetOutputShape(0)), expectOut0);
    }
    EXPECT_EQ(ToVector(*contextHolder.GetContext()->GetOutputShape(1)), expectOut1);
}

// Verify null const data (GetData == nullptr) yields unknown-shape output
TEST_F(RandomUniformIntV2InferShapeTest, random_uniform_int_v2_infershape_null_const_data)
{
    std::vector<int64_t> dims = {2};
    RunInferShapeCase(dims, ge::DT_INT32, nullptr, nullptr, ge::GRAPH_SUCCESS, {-1, -1}, {1});
}

// Verify a negative dimension in const shape data returns GRAPH_FAILED
TEST_F(RandomUniformIntV2InferShapeTest, random_uniform_int_v2_infershape_negative_dim)
{
    std::vector<int64_t> dims = {2};
    std::vector<int32_t> data = {4, -1};
    RunInferShapeCase(dims, ge::DT_INT32, &data, nullptr, ge::GRAPH_FAILED, {}, {1}, false);
}

// Verify an illegal negative storage dim (-3) is rejected by the shape-size guard
TEST_F(RandomUniformIntV2InferShapeTest, random_uniform_int_v2_infershape_invalid_storage_dim)
{
    std::vector<int64_t> dims = {-3};
    RunInferShapeCase(dims, ge::DT_INT32, nullptr, nullptr, ge::GRAPH_FAILED, {}, {1}, false);
}

// Verify unknown-rank (-2) input yields unknown-rank output
TEST_F(RandomUniformIntV2InferShapeTest, random_uniform_int_v2_infershape_unknown_rank)
{
    std::vector<int64_t> dims = {-2};
    std::vector<int32_t> data = {5};
    RunInferShapeCase(dims, ge::DT_INT32, &data, nullptr, ge::GRAPH_SUCCESS, {-2}, {1});
}

// Verify unknown-shape (-1) input yields unknown-rank output (output rank = x_shape element count, unknown)
TEST_F(RandomUniformIntV2InferShapeTest, random_uniform_int_v2_infershape_unknown_shape)
{
    std::vector<int64_t> dims = {-1};
    std::vector<int32_t> data = {5};
    RunInferShapeCase(dims, ge::DT_INT32, &data, nullptr, ge::GRAPH_SUCCESS, {-2}, {1});
}

// Verify the normal int64 shape path
TEST_F(RandomUniformIntV2InferShapeTest, random_uniform_int_v2_infershape_int64)
{
    std::vector<int64_t> dims = {2};
    std::vector<int64_t> data = {3, 4};
    RunInferShapeCase(dims, ge::DT_INT64, nullptr, &data, ge::GRAPH_SUCCESS, {3, 4}, {1});
}
