/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Ops::Math::TryGetConstIntToShape 的直接单元测试：
// 各 dtype 分支、读取宽度、shape 覆盖语义及所有读取失败分支在此集中覆盖，
// 各算子的 infershape UT 只需覆盖自身调用点对读取成功 / 失败的处理。

#include <cstdint>
#include <gtest/gtest.h>
#include <iostream>
#include <memory>
#include <vector>
#include "exe_graph/runtime/kernel_run_context.h"
#include "common/inc/op_host/infershape_const_util.h"
#include "infershape_context_faker.h"

class InfershapeConstUtilTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "InfershapeConstUtilTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "InfershapeConstUtilTest TearDown" << std::endl; }
};

namespace {
// 构造 host 侧张量；data 为 nullptr 表示没有 host 数据
std::unique_ptr<gert::Tensor> MakeTensor(const std::vector<int64_t>& dims, ge::DataType dtype, void* data)
{
    gert::StorageShape storageShape;
    for (int64_t dim : dims) {
        storageShape.MutableOriginShape().AppendDim(dim);
        storageShape.MutableStorageShape().AppendDim(dim);
    }
    gert::StorageFormat format(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType());
    return std::make_unique<gert::Tensor>(storageShape, format, gert::TensorPlacement::kOnHost, dtype, data);
}

// 构造只有 1 个输入的 infershape 上下文；tensor 的生命周期需覆盖上下文的使用期
gert::ContextHolder<gert::InferShapeContext> BuildSingleInputContext(const gert::Tensor& tensor)
{
    gert::InferShapeContextFaker faker;
    return faker.NodeIoNum(1U, 1U)
        .InputTensors({const_cast<gert::Tensor*>(&tensor)})
        .SetOpType("TryGetConstIntToShapeUt")
        .Build();
}

std::vector<int64_t> ToVector(const gert::Shape& shape)
{
    std::vector<int64_t> dims;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        dims.push_back(shape.GetDim(i));
    }
    return dims;
}
} // namespace

// int32 负值应保持符号；若误按 64 位读取，相邻两个元素会被合并成一个值
TEST_F(InfershapeConstUtilTest, int32_values_keep_sign)
{
    int32_t values[3] = {-1, 2, -3};
    auto tensor = MakeTensor({3}, ge::DT_INT32, values);
    auto holder = BuildSingleInputContext(*tensor);

    gert::Shape shape;
    EXPECT_TRUE(Ops::Math::TryGetConstIntToShape(holder.GetContext(), 0, shape));
    EXPECT_EQ(ToVector(shape), (std::vector<int64_t>{-1, 2, -3}));
}

// int64 应按完整 64 位读取；若被截断为 32 位，(1 << 33) + 5 会变成 5
TEST_F(InfershapeConstUtilTest, int64_values_keep_full_width)
{
    int64_t values[4] = {1, (static_cast<int64_t>(1) << 33) + 5, -3, 4};
    auto tensor = MakeTensor({4}, ge::DT_INT64, values);
    auto holder = BuildSingleInputContext(*tensor);

    gert::Shape shape;
    EXPECT_TRUE(Ops::Math::TryGetConstIntToShape(holder.GetContext(), 0, shape));
    EXPECT_EQ(ToVector(shape), (std::vector<int64_t>{1, (static_cast<int64_t>(1) << 33) + 5, -3, 4}));
}

// uint32 按无符号 32 位读取：0xFFFFFFFF 是 4294967295 而不是 -1；二维形状按 shape size 读取 4 个元素
TEST_F(InfershapeConstUtilTest, uint32_values_are_unsigned)
{
    uint32_t values[4] = {1U, 0xFFFFFFFFU, 0U, 7U};
    auto tensor = MakeTensor({2, 2}, ge::DT_UINT32, values);
    auto holder = BuildSingleInputContext(*tensor);

    gert::Shape shape;
    EXPECT_TRUE(Ops::Math::TryGetConstIntToShape(holder.GetContext(), 0, shape));
    EXPECT_EQ(ToVector(shape), (std::vector<int64_t>{1, 4294967295LL, 0, 7}));
}

// uint64 应按完整 64 位读取；若误按 32 位读取，2^33 的高位会丢失变成 0
TEST_F(InfershapeConstUtilTest, uint64_values_keep_full_width)
{
    uint64_t values[4] = {static_cast<uint64_t>(1) << 33, 2U, 3U, 4U};
    auto tensor = MakeTensor({4}, ge::DT_UINT64, values);
    auto holder = BuildSingleInputContext(*tensor);

    gert::Shape shape;
    EXPECT_TRUE(Ops::Math::TryGetConstIntToShape(holder.GetContext(), 0, shape));
    EXPECT_EQ(ToVector(shape), (std::vector<int64_t>{static_cast<int64_t>(1) << 33, 2, 3, 4}));
}

// 读取结果覆盖 shape 的原有内容，而不是追加
TEST_F(InfershapeConstUtilTest, overwrites_existing_shape)
{
    int32_t values[2] = {5, 6};
    auto tensor = MakeTensor({2}, ge::DT_INT32, values);
    auto holder = BuildSingleInputContext(*tensor);

    gert::Shape shape;
    for (size_t i = 0; i < 6U; ++i) {
        shape.AppendDim(-1);
    }
    EXPECT_TRUE(Ops::Math::TryGetConstIntToShape(holder.GetContext(), 0, shape));
    EXPECT_EQ(ToVector(shape), (std::vector<int64_t>{5, 6}));
}

// 标量张量的 shape size 为 1，只读取 1 个元素
TEST_F(InfershapeConstUtilTest, scalar_tensor_reads_single_element)
{
    int64_t values[1] = {42};
    auto tensor = MakeTensor({}, ge::DT_INT64, values);
    auto holder = BuildSingleInputContext(*tensor);

    gert::Shape shape;
    EXPECT_TRUE(Ops::Math::TryGetConstIntToShape(holder.GetContext(), 0, shape));
    EXPECT_EQ(ToVector(shape), (std::vector<int64_t>{42}));
}

// 没有 host 数据（动态图下值依赖输入的常见形态）：返回 false，不修改 shape
TEST_F(InfershapeConstUtilTest, without_host_data_returns_false)
{
    auto tensor = MakeTensor({2, 2}, ge::DT_INT64, nullptr);
    auto holder = BuildSingleInputContext(*tensor);

    gert::Shape shape;
    shape.AppendDim(-1);
    EXPECT_FALSE(Ops::Math::TryGetConstIntToShape(holder.GetContext(), 0, shape));
    EXPECT_EQ(ToVector(shape), (std::vector<int64_t>{-1}));
}

// dtype 不在 [int32, int64, uint32, uint64] 内：返回 false，不修改 shape
TEST_F(InfershapeConstUtilTest, unsupported_dtype_returns_false)
{
    float values[2] = {1.0f, 2.0f};
    auto tensor = MakeTensor({2}, ge::DT_FLOAT, values);
    auto holder = BuildSingleInputContext(*tensor);

    gert::Shape shape;
    shape.AppendDim(-1);
    EXPECT_FALSE(Ops::Math::TryGetConstIntToShape(holder.GetContext(), 0, shape));
    EXPECT_EQ(ToVector(shape), (std::vector<int64_t>{-1}));
}

// context 为空：返回 false，且不会解引用空指针
TEST_F(InfershapeConstUtilTest, null_context_returns_false)
{
    gert::Shape shape;
    EXPECT_FALSE(Ops::Math::TryGetConstIntToShape(nullptr, 0, shape));
}

// 输入张量为空：返回 false
TEST_F(InfershapeConstUtilTest, null_input_tensor_returns_false)
{
    int32_t values[2] = {1, 2};
    auto tensor = MakeTensor({2}, ge::DT_INT32, values);
    auto holder = BuildSingleInputContext(*tensor);
    // InferShapeContext 与 KernelRunContext 首地址相同，可直接把输入张量指针置空
    auto* kernelCtx = reinterpret_cast<KernelRunContext*>(holder.GetContext());
    kernelCtx->values[0]->data.pointer = nullptr;

    gert::Shape shape;
    EXPECT_FALSE(Ops::Math::TryGetConstIntToShape(holder.GetContext(), 0, shape));
}
