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
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"
#include "any_value.h"

namespace {
constexpr int64_t CONFUSION_MATRIX_TEST_LABELS_COUNT = 100;
constexpr int64_t CONFUSION_MATRIX_TEST_NUM_CLASSES = 5;
constexpr int64_t CONFUSION_MATRIX_TEST_UNKNOWN_DIM = -2;
} // namespace

class confusion_matrix : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "confusion_matrix SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "confusion_matrix TearDown" << std::endl; }
};

TEST_F(confusion_matrix, confusion_matrix_infershape_test1)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ConfusionMatrix",
        {
            {{{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{100}, {100}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::InfershapeContextPara::OpAttr("num_classes",
                                                Ops::Math::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(5))),
            gert::InfershapeContextPara::OpAttr("dtype",
                                                Ops::Math::AnyValue::CreateFrom<std::string>(std::string("float32"))),
        },
        {1, 1, 1}, {1});
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {5, 5},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(confusion_matrix, confusion_matrix_infershape_test2)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ConfusionMatrix",
        {
            {{{1000}, {1000}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1000}, {1000}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            gert::InfershapeContextPara::OpAttr("num_classes",
                                                Ops::Math::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(10))),
            gert::InfershapeContextPara::OpAttr("dtype",
                                                Ops::Math::AnyValue::CreateFrom<std::string>(std::string("float32"))),
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {10, 10},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(confusion_matrix, confusion_matrix_infershape_test3)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ConfusionMatrix",
        {
            {{{5000}, {5000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{5000}, {5000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{5000}, {5000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            gert::InfershapeContextPara::OpAttr("num_classes",
                                                Ops::Math::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(50))),
            gert::InfershapeContextPara::OpAttr("dtype",
                                                Ops::Math::AnyValue::CreateFrom<std::string>(std::string("float16"))),
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {50, 50},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test case 4: labels/predictions unknown rank (-2)，无法校验 1D 约束 -> 输出透传 {-2}
TEST_F(confusion_matrix, confusion_matrix_infershape_unknown_rank)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ConfusionMatrix",
        {
            gert::InfershapeContextPara::TensorDescription({{-2}, {-2}}, ge::DT_INT32, ge::FORMAT_ND),
            gert::InfershapeContextPara::TensorDescription({{-2}, {-2}}, ge::DT_INT32, ge::FORMAT_ND),
            gert::InfershapeContextPara::TensorDescription({{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND),
        },
        {
            gert::InfershapeContextPara::TensorDescription({{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND),
        },
        {
            gert::InfershapeContextPara::OpAttr("num_classes",
                                                Ops::Math::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(5))),
            gert::InfershapeContextPara::OpAttr("dtype",
                                                Ops::Math::AnyValue::CreateFrom<std::string>(std::string("float32"))),
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {-2},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test case 5: labels/predictions unknown shape (-1，rank 已知)，输出仍由 num_classes 决定 -> {5, 5}
TEST_F(confusion_matrix, confusion_matrix_infershape_unknown_shape)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ConfusionMatrix",
        {
            gert::InfershapeContextPara::TensorDescription({{-1}, {-1}}, ge::DT_INT32, ge::FORMAT_ND),
            gert::InfershapeContextPara::TensorDescription({{-1}, {-1}}, ge::DT_INT32, ge::FORMAT_ND),
            gert::InfershapeContextPara::TensorDescription({{-1}, {-1}}, ge::DT_FLOAT, ge::FORMAT_ND),
        },
        {
            gert::InfershapeContextPara::TensorDescription({{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND),
        },
        {
            gert::InfershapeContextPara::OpAttr("num_classes",
                                                Ops::Math::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(5))),
            gert::InfershapeContextPara::OpAttr("dtype",
                                                Ops::Math::AnyValue::CreateFrom<std::string>(std::string("float32"))),
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {5, 5},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test case 6: labels/predictions shape 不一致（README R2）-> GRAPH_FAILED
TEST_F(confusion_matrix, confusion_matrix_infershape_shape_mismatch)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ConfusionMatrix",
        {
            gert::InfershapeContextPara::TensorDescription({{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND),
            gert::InfershapeContextPara::TensorDescription({{62}, {62}}, ge::DT_INT32, ge::FORMAT_ND),
            gert::InfershapeContextPara::TensorDescription({{100}, {100}}, ge::DT_FLOAT, ge::FORMAT_ND),
        },
        {
            gert::InfershapeContextPara::TensorDescription({{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND),
        },
        {
            gert::InfershapeContextPara::OpAttr("num_classes",
                                                Ops::Math::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(5))),
            gert::InfershapeContextPara::OpAttr("dtype",
                                                Ops::Math::AnyValue::CreateFrom<std::string>(std::string("float32"))),
        });
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

// Test case 7: 输入为 rank-2（README 声明 1D）-> GRAPH_FAILED
TEST_F(confusion_matrix, confusion_matrix_infershape_rank2_rejected)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ConfusionMatrix",
        {
            gert::InfershapeContextPara::TensorDescription({{1, 1}, {1, 1}}, ge::DT_INT32, ge::FORMAT_ND),
            gert::InfershapeContextPara::TensorDescription({{1, 1}, {1, 1}}, ge::DT_INT32, ge::FORMAT_ND),
            gert::InfershapeContextPara::TensorDescription({{1, 1}, {1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND),
        },
        {
            gert::InfershapeContextPara::TensorDescription({{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND),
        },
        {
            gert::InfershapeContextPara::OpAttr("num_classes",
                                                Ops::Math::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(5))),
            gert::InfershapeContextPara::OpAttr("dtype",
                                                Ops::Math::AnyValue::CreateFrom<std::string>(std::string("float32"))),
        });
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

// Test case 8: weights 非空但 shape 与 labels 不一致（README R3）-> GRAPH_FAILED
TEST_F(confusion_matrix, confusion_matrix_infershape_weights_shape_mismatch)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ConfusionMatrix",
        {
            gert::InfershapeContextPara::TensorDescription({{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND),
            gert::InfershapeContextPara::TensorDescription({{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND),
            gert::InfershapeContextPara::TensorDescription({{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND),
        },
        {
            gert::InfershapeContextPara::TensorDescription({{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND),
        },
        {
            gert::InfershapeContextPara::OpAttr("num_classes",
                                                Ops::Math::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(5))),
            gert::InfershapeContextPara::OpAttr("dtype",
                                                Ops::Math::AnyValue::CreateFrom<std::string>(std::string("float32"))),
        },
        {1, 1, 1}, {1});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

TEST_F(confusion_matrix, confusion_matrix_infershape_weights_dtype_mismatch_rejected)
{
    // weights 非空且 dtype(float32) 与 dtype 属性(int32) 不一致：Host 段 InferShape 应拒绝，不依赖 tiling 兜底
    gert::InfershapeContextPara infershapeContextPara(
        "ConfusionMatrix",
        {
            gert::InfershapeContextPara::TensorDescription({{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND),
            gert::InfershapeContextPara::TensorDescription({{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND),
            gert::InfershapeContextPara::TensorDescription({{100}, {100}}, ge::DT_FLOAT, ge::FORMAT_ND),
        },
        {
            gert::InfershapeContextPara::TensorDescription({{5, 5}, {5, 5}}, ge::DT_INT32, ge::FORMAT_ND),
        },
        {
            gert::InfershapeContextPara::OpAttr("num_classes",
                                                Ops::Math::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(5))),
            gert::InfershapeContextPara::OpAttr("dtype",
                                                Ops::Math::AnyValue::CreateFrom<std::string>(std::string("int32"))),
        },
        {1, 1, 1}, {1});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

TEST_F(confusion_matrix, confusion_matrix_infershape_weights_dtype_match_accepted)
{
    // weights 非空且 dtype 与 dtype 属性一致：放行，输出 [num_classes, num_classes]
    gert::InfershapeContextPara infershapeContextPara(
        "ConfusionMatrix",
        {
            gert::InfershapeContextPara::TensorDescription({{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND),
            gert::InfershapeContextPara::TensorDescription({{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND),
            gert::InfershapeContextPara::TensorDescription({{100}, {100}}, ge::DT_FLOAT16, ge::FORMAT_ND),
        },
        {
            gert::InfershapeContextPara::TensorDescription({{5, 5}, {5, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND),
        },
        {
            gert::InfershapeContextPara::OpAttr("num_classes",
                                                Ops::Math::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(5))),
            gert::InfershapeContextPara::OpAttr("dtype",
                                                Ops::Math::AnyValue::CreateFrom<std::string>(std::string("float16"))),
        },
        {1, 1, 1}, {1});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, {{5, 5}});
}

TEST_F(confusion_matrix, confusion_matrix_infershape_empty_weights_dtype_exempt)
{
    // N=0：weights 为空张量，dtype 与 dtype 属性不一致也应豁免（空 weights 任意 dtype 合法）
    gert::InfershapeContextPara infershapeContextPara(
        "ConfusionMatrix",
        {
            gert::InfershapeContextPara::TensorDescription({{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND),
            gert::InfershapeContextPara::TensorDescription({{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND),
            gert::InfershapeContextPara::TensorDescription({{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND),
        },
        {
            gert::InfershapeContextPara::TensorDescription({{5, 5}, {5, 5}}, ge::DT_INT32, ge::FORMAT_ND),
        },
        {
            gert::InfershapeContextPara::OpAttr("num_classes",
                                                Ops::Math::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(5))),
            gert::InfershapeContextPara::OpAttr("dtype",
                                                Ops::Math::AnyValue::CreateFrom<std::string>(std::string("int32"))),
        },
        {1, 1, 1}, {1});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, {{5, 5}});
}

TEST_F(confusion_matrix, confusion_matrix_infershape_weights_unknown_rank_exempt)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ConfusionMatrix",
        {
            {{{CONFUSION_MATRIX_TEST_LABELS_COUNT}, {CONFUSION_MATRIX_TEST_LABELS_COUNT}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{CONFUSION_MATRIX_TEST_LABELS_COUNT}, {CONFUSION_MATRIX_TEST_LABELS_COUNT}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{CONFUSION_MATRIX_TEST_UNKNOWN_DIM}, {CONFUSION_MATRIX_TEST_UNKNOWN_DIM}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            gert::InfershapeContextPara::OpAttr(
                "num_classes", Ops::Math::AnyValue::CreateFrom<int64_t>(CONFUSION_MATRIX_TEST_NUM_CLASSES)),
            gert::InfershapeContextPara::OpAttr("dtype",
                                                Ops::Math::AnyValue::CreateFrom<std::string>(std::string("int32"))),
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {CONFUSION_MATRIX_TEST_NUM_CLASSES, CONFUSION_MATRIX_TEST_NUM_CLASSES},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
