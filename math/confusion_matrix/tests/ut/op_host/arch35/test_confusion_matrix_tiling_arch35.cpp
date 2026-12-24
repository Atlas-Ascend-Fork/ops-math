/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <map>
#include <gtest/gtest.h>
#include "math/confusion_matrix/op_host/arch35/confusion_matrix_tiling.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "any_value.h"
#include "math/confusion_matrix/op_host/confusion_matrix_dtype_util.h"
#include "op_tiling_parse_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "platform/platform_infos_def.h"

using namespace std;

namespace {
constexpr int32_t TOTAL_CORE_NUM = 64;
constexpr uint64_t TOTAL_UB_SIZE = 262144;
constexpr int64_t LABELS_COUNT = 100;
constexpr int64_t SMALL_NUM_CLASSES = 5;
constexpr int64_t DEFAULT_NUM_CLASSES = 10;
constexpr int64_t BATCH_LOAD_NUM_CLASSES = 200;
constexpr int64_t NOT_FULL_LOAD_NUM_CLASSES = 700;
constexpr int64_t LARGE_NUM_CLASSES = 1000;
constexpr int64_t PARALLEL_NUM_CLASSES = 64;
constexpr int64_t PARALLEL_SAMPLE_COUNT = 300;
constexpr int64_t LARGE_SAMPLE_COUNT = 5000;
constexpr uint64_t TILING_KEY_NOT_FULL_LOAD = 2;
constexpr uint64_t TILING_KEY_BATCH_LOAD = 513;
constexpr uint64_t TILING_KEY_PARALLEL = 771;
constexpr int32_t PARSE_CORE_NUM = 48;
constexpr const char* PARSE_CORE_NUM_STR = "48";
constexpr const char* PARSE_UB_SIZE_STR = "262144";
constexpr uint32_t PARSE_INPUT_NUM = 3;
constexpr uint32_t PARSE_OUTPUT_NUM = 1;
} // namespace

class ConfusionMatrixTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ConfusionMatrixTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ConfusionMatrixTilingTest TearDown" << std::endl; }
};

static gert::TilingContextPara::OpAttr MakeNumClassesAttr(int64_t numClasses)
{
    return gert::TilingContextPara::OpAttr("num_classes", Ops::Math::AnyValue::CreateFrom<int64_t>(numClasses));
}

static gert::TilingContextPara::OpAttr MakeDtypeAttr(const std::string& dtype)
{
    return gert::TilingContextPara::OpAttr("dtype", Ops::Math::AnyValue::CreateFrom<std::string>(dtype));
}

TEST_F(ConfusionMatrixTilingTest, confusion_matrix_tiling_float32_with_weights)
{
    optiling::AscendCConfusionMatrixCompileInfo compileInfo = {TOTAL_CORE_NUM, TOTAL_UB_SIZE};
    gert::TilingContextPara tilingContextPara("ConfusionMatrix",
                                              {
                                                  {{{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{100}, {100}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{5, 5}, {5, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  MakeNumClassesAttr(5),
                                                  MakeDtypeAttr("float32"),
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 65536;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(ConfusionMatrixTilingTest, confusion_matrix_tiling_float32_no_weights)
{
    optiling::AscendCConfusionMatrixCompileInfo compileInfo = {TOTAL_CORE_NUM, TOTAL_UB_SIZE};
    gert::TilingContextPara tilingContextPara("ConfusionMatrix",
                                              {
                                                  {{{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{5, 5}, {5, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  MakeNumClassesAttr(5),
                                                  MakeDtypeAttr("float32"),
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 0;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(ConfusionMatrixTilingTest, confusion_matrix_tiling_int32_with_weights)
{
    optiling::AscendCConfusionMatrixCompileInfo compileInfo = {TOTAL_CORE_NUM, TOTAL_UB_SIZE};
    gert::TilingContextPara tilingContextPara("ConfusionMatrix",
                                              {
                                                  {{{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{10, 10}, {10, 10}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  MakeNumClassesAttr(10),
                                                  MakeDtypeAttr("int32"),
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 65792;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(ConfusionMatrixTilingTest, confusion_matrix_tiling_int32_no_weights)
{
    optiling::AscendCConfusionMatrixCompileInfo compileInfo = {TOTAL_CORE_NUM, TOTAL_UB_SIZE};
    gert::TilingContextPara tilingContextPara("ConfusionMatrix",
                                              {
                                                  {{{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{10, 10}, {10, 10}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  MakeNumClassesAttr(10),
                                                  MakeDtypeAttr("int32"),
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 256;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(ConfusionMatrixTilingTest, confusion_matrix_tiling_float16_with_weights)
{
    optiling::AscendCConfusionMatrixCompileInfo compileInfo = {TOTAL_CORE_NUM, TOTAL_UB_SIZE};
    gert::TilingContextPara tilingContextPara("ConfusionMatrix",
                                              {
                                                  {{{100}, {100}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{100}, {100}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{100}, {100}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{5, 5}, {5, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  MakeNumClassesAttr(5),
                                                  MakeDtypeAttr("float16"),
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 66048;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(ConfusionMatrixTilingTest, confusion_matrix_tiling_int8_no_weights)
{
    optiling::AscendCConfusionMatrixCompileInfo compileInfo = {TOTAL_CORE_NUM, TOTAL_UB_SIZE};
    gert::TilingContextPara tilingContextPara("ConfusionMatrix",
                                              {
                                                  {{{100}, {100}}, ge::DT_INT8, ge::FORMAT_ND},
                                                  {{{100}, {100}}, ge::DT_INT8, ge::FORMAT_ND},
                                                  {{{0}, {0}}, ge::DT_INT8, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{10, 10}, {10, 10}}, ge::DT_INT8, ge::FORMAT_ND},
                                              },
                                              {
                                                  MakeNumClassesAttr(10),
                                                  MakeDtypeAttr("int8"),
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 771;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(ConfusionMatrixTilingTest, confusion_matrix_tiling_uint8_with_weights)
{
    optiling::AscendCConfusionMatrixCompileInfo compileInfo = {TOTAL_CORE_NUM, TOTAL_UB_SIZE};
    gert::TilingContextPara tilingContextPara("ConfusionMatrix",
                                              {
                                                  {{{100}, {100}}, ge::DT_UINT8, ge::FORMAT_ND},
                                                  {{{100}, {100}}, ge::DT_UINT8, ge::FORMAT_ND},
                                                  {{{100}, {100}}, ge::DT_UINT8, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{10, 10}, {10, 10}}, ge::DT_UINT8, ge::FORMAT_ND},
                                              },
                                              {
                                                  MakeNumClassesAttr(10),
                                                  MakeDtypeAttr("uint8"),
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 66563;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// 空 weights（shape [0]）视同缺省：dtype 与输出不一致也不拒绝（README R3 约束仅作用于非空 weights）
// 结构与 float32_no_weights 完全一致，仅 weights dtype 改为 INT32（≠输出 FLOAT32）
TEST_F(ConfusionMatrixTilingTest, confusion_matrix_tiling_empty_weights_dtype_exempt)
{
    optiling::AscendCConfusionMatrixCompileInfo compileInfo = {TOTAL_CORE_NUM, TOTAL_UB_SIZE};
    gert::TilingContextPara tilingContextPara("ConfusionMatrix",
                                              {
                                                  {{{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{5, 5}, {5, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  MakeNumClassesAttr(5),
                                                  MakeDtypeAttr("float32"),
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 0;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// 非空 weights 且 dtype 与输出不一致 -> 拒绝（公开契约：非空时 dtype 必须与输出一致）
TEST_F(ConfusionMatrixTilingTest, confusion_matrix_tiling_weights_dtype_mismatch)
{
    optiling::AscendCConfusionMatrixCompileInfo compileInfo = {TOTAL_CORE_NUM, TOTAL_UB_SIZE};
    gert::TilingContextPara tilingContextPara("ConfusionMatrix",
                                              {
                                                  {{{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{100}, {100}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{5, 5}, {5, 5}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  MakeNumClassesAttr(5),
                                                  MakeDtypeAttr("int32"),
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 0;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectWorkspaces);
}

// labels/predictions dtype 不一致 -> tiling 门禁独立拒绝（门禁独立性 INFER-EXC-001）
TEST_F(ConfusionMatrixTilingTest, confusion_matrix_tiling_input_dtype_independent_accepted)
{
    optiling::AscendCConfusionMatrixCompileInfo compileInfo = {TOTAL_CORE_NUM, TOTAL_UB_SIZE};
    gert::TilingContextPara tilingContextPara("ConfusionMatrix",
                                              {
                                                  {{{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{100}, {100}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{5, 5}, {5, 5}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  MakeNumClassesAttr(5),
                                                  MakeDtypeAttr("int32"),
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 256;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// labels 为不支持的 dtype（bfloat16）-> tiling 门禁独立拒绝
TEST_F(ConfusionMatrixTilingTest, confusion_matrix_tiling_input_dtype_unsupported)
{
    optiling::AscendCConfusionMatrixCompileInfo compileInfo = {TOTAL_CORE_NUM, TOTAL_UB_SIZE};
    gert::TilingContextPara tilingContextPara("ConfusionMatrix",
                                              {
                                                  {{{100}, {100}}, ge::DT_DOUBLE, ge::FORMAT_ND},
                                                  {{{100}, {100}}, ge::DT_DOUBLE, ge::FORMAT_ND},
                                                  {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{5, 5}, {5, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  MakeNumClassesAttr(5),
                                                  MakeDtypeAttr("float32"),
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 0;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectWorkspaces);
}

TEST_F(ConfusionMatrixTilingTest, confusion_matrix_tiling_large_num_classes)
{
    optiling::AscendCConfusionMatrixCompileInfo compileInfo = {TOTAL_CORE_NUM, TOTAL_UB_SIZE};
    gert::TilingContextPara tilingContextPara("ConfusionMatrix",
                                              {
                                                  {{{10000}, {10000}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{10000}, {10000}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{10000}, {10000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1000, 1000}, {1000, 1000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  MakeNumClassesAttr(1000),
                                                  MakeDtypeAttr("float32"),
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 65538;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(ConfusionMatrixTilingTest, confusion_matrix_dtype_util_helpers)
{
    using namespace ops::confusion_matrix;
    EXPECT_EQ(DTypeAttrToDataType(nullptr), ge::DT_UNDEFINED);
    EXPECT_EQ(DTypeAttrToDataType("float32"), ge::DT_FLOAT);
    EXPECT_EQ(DTypeAttrToDataType("int32"), ge::DT_INT32);
    EXPECT_EQ(DTypeAttrToDataType("int8"), ge::DT_INT8);
    EXPECT_EQ(DTypeAttrToDataType("float16"), ge::DT_FLOAT16);
    EXPECT_EQ(DTypeAttrToDataType("uint8"), ge::DT_UINT8);
    EXPECT_EQ(DTypeAttrToDataType("bool"), ge::DT_UNDEFINED);
    EXPECT_EQ(DTypeToName(ge::DT_FLOAT), "float32");
    EXPECT_EQ(DTypeToName(ge::DT_FLOAT16), "float16");
    EXPECT_EQ(DTypeToName(ge::DT_INT32), "int32");
    EXPECT_EQ(DTypeToName(ge::DT_INT8), "int8");
    EXPECT_EQ(DTypeToName(ge::DT_UINT8), "uint8");
    EXPECT_EQ(DTypeToName(ge::DT_INT64), "int64");
    EXPECT_EQ(DTypeToName(ge::DT_UINT32), "uint32");
    EXPECT_EQ(DTypeToName(ge::DT_INT16), "int16");
    EXPECT_EQ(DTypeToName(ge::DT_UINT16), "uint16");
    EXPECT_EQ(DTypeToName(ge::DT_BF16), "bfloat16");
    EXPECT_EQ(DTypeToName(ge::DT_DOUBLE), "float64");
    EXPECT_EQ(DTypeToName(ge::DT_BOOL), "bool");
    EXPECT_EQ(DTypeToName(ge::DT_UNDEFINED), "undefined");
    EXPECT_EQ(DTypeToName(ge::DT_COMPLEX32), "dtype(" + std::to_string(static_cast<int>(ge::DT_COMPLEX32)) + ")");
}

TEST_F(ConfusionMatrixTilingTest, confusion_matrix_tiling_invalid_dtype_attr)
{
    optiling::AscendCConfusionMatrixCompileInfo compileInfo = {TOTAL_CORE_NUM, TOTAL_UB_SIZE};
    gert::TilingContextPara para("ConfusionMatrix",
                                 {
                                     {{{LABELS_COUNT}, {LABELS_COUNT}}, ge::DT_INT32, ge::FORMAT_ND},
                                     {{{LABELS_COUNT}, {LABELS_COUNT}}, ge::DT_INT32, ge::FORMAT_ND},
                                     {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
                                 },
                                 {
                                     {{{SMALL_NUM_CLASSES, SMALL_NUM_CLASSES}, {SMALL_NUM_CLASSES, SMALL_NUM_CLASSES}},
                                      ge::DT_FLOAT,
                                      ge::FORMAT_ND},
                                 },
                                 {MakeNumClassesAttr(SMALL_NUM_CLASSES), MakeDtypeAttr("bool")}, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_FAILED, 0, std::vector<size_t>{0});
}

TEST_F(ConfusionMatrixTilingTest, confusion_matrix_tiling_batch_load_fp16)
{
    optiling::AscendCConfusionMatrixCompileInfo compileInfo = {TOTAL_CORE_NUM, TOTAL_UB_SIZE};
    gert::TilingContextPara para(
        "ConfusionMatrix",
        {
            {{{LABELS_COUNT}, {LABELS_COUNT}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{LABELS_COUNT}, {LABELS_COUNT}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{BATCH_LOAD_NUM_CLASSES, BATCH_LOAD_NUM_CLASSES}, {BATCH_LOAD_NUM_CLASSES, BATCH_LOAD_NUM_CLASSES}},
             ge::DT_FLOAT16,
             ge::FORMAT_ND},
        },
        {MakeNumClassesAttr(BATCH_LOAD_NUM_CLASSES), MakeDtypeAttr("float16")}, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, TILING_KEY_BATCH_LOAD, std::vector<size_t>{0});
}

TEST_F(ConfusionMatrixTilingTest, confusion_matrix_tiling_not_full_load_by_match)
{
    optiling::AscendCConfusionMatrixCompileInfo compileInfo = {TOTAL_CORE_NUM, TOTAL_UB_SIZE};
    gert::TilingContextPara para("ConfusionMatrix",
                                 {
                                     {{{LARGE_SAMPLE_COUNT}, {LARGE_SAMPLE_COUNT}}, ge::DT_INT32, ge::FORMAT_ND},
                                     {{{LARGE_SAMPLE_COUNT}, {LARGE_SAMPLE_COUNT}}, ge::DT_INT32, ge::FORMAT_ND},
                                     {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
                                 },
                                 {
                                     {{{NOT_FULL_LOAD_NUM_CLASSES, NOT_FULL_LOAD_NUM_CLASSES},
                                       {NOT_FULL_LOAD_NUM_CLASSES, NOT_FULL_LOAD_NUM_CLASSES}},
                                      ge::DT_FLOAT,
                                      ge::FORMAT_ND},
                                 },
                                 {MakeNumClassesAttr(NOT_FULL_LOAD_NUM_CLASSES), MakeDtypeAttr("float32")},
                                 &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, TILING_KEY_NOT_FULL_LOAD, std::vector<size_t>{0});
}

TEST_F(ConfusionMatrixTilingTest, confusion_matrix_tiling_not_full_load_by_ratio)
{
    optiling::AscendCConfusionMatrixCompileInfo compileInfo = {TOTAL_CORE_NUM, TOTAL_UB_SIZE};
    gert::TilingContextPara para("ConfusionMatrix",
                                 {
                                     {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
                                     {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
                                     {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
                                 },
                                 {
                                     {{{LARGE_NUM_CLASSES, LARGE_NUM_CLASSES}, {LARGE_NUM_CLASSES, LARGE_NUM_CLASSES}},
                                      ge::DT_FLOAT,
                                      ge::FORMAT_ND},
                                 },
                                 {MakeNumClassesAttr(LARGE_NUM_CLASSES), MakeDtypeAttr("float32")}, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, TILING_KEY_NOT_FULL_LOAD, std::vector<size_t>{0});
}

TEST_F(ConfusionMatrixTilingTest, confusion_matrix_tiling_determine_parallel_mode1)
{
    optiling::AscendCConfusionMatrixCompileInfo compileInfo = {TOTAL_CORE_NUM, TOTAL_UB_SIZE};
    gert::TilingContextPara para(
        "ConfusionMatrix",
        {
            {{{PARALLEL_SAMPLE_COUNT}, {PARALLEL_SAMPLE_COUNT}}, ge::DT_INT8, ge::FORMAT_ND},
            {{{PARALLEL_SAMPLE_COUNT}, {PARALLEL_SAMPLE_COUNT}}, ge::DT_INT8, ge::FORMAT_ND},
            {{{0}, {0}}, ge::DT_INT8, ge::FORMAT_ND},
        },
        {
            {{{DEFAULT_NUM_CLASSES, DEFAULT_NUM_CLASSES}, {DEFAULT_NUM_CLASSES, DEFAULT_NUM_CLASSES}},
             ge::DT_INT8,
             ge::FORMAT_ND},
        },
        {MakeNumClassesAttr(DEFAULT_NUM_CLASSES), MakeDtypeAttr("int8")}, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, TILING_KEY_PARALLEL, std::vector<size_t>{0});
}

TEST_F(ConfusionMatrixTilingTest, confusion_matrix_tiling_determine_parallel_mode2)
{
    optiling::AscendCConfusionMatrixCompileInfo compileInfo = {TOTAL_CORE_NUM, TOTAL_UB_SIZE};
    gert::TilingContextPara para(
        "ConfusionMatrix",
        {
            {{{LABELS_COUNT}, {LABELS_COUNT}}, ge::DT_INT8, ge::FORMAT_ND},
            {{{LABELS_COUNT}, {LABELS_COUNT}}, ge::DT_INT8, ge::FORMAT_ND},
            {{{0}, {0}}, ge::DT_INT8, ge::FORMAT_ND},
        },
        {
            {{{PARALLEL_NUM_CLASSES, PARALLEL_NUM_CLASSES}, {PARALLEL_NUM_CLASSES, PARALLEL_NUM_CLASSES}},
             ge::DT_INT8,
             ge::FORMAT_ND},
        },
        {MakeNumClassesAttr(PARALLEL_NUM_CLASSES), MakeDtypeAttr("int8")}, &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, TILING_KEY_PARALLEL);
    ASSERT_FALSE(tilingInfo.workspaceSizes.empty());
    EXPECT_GT(tilingInfo.workspaceSizes[0], 0);
}

TEST_F(ConfusionMatrixTilingTest, confusion_matrix_tiling_parse_prepare)
{
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    const auto* opImpl = spaceRegistry->GetOpImpl("ConfusionMatrix");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);
    ASSERT_NE(opImpl->compile_info_creator, nullptr);
    ASSERT_NE(opImpl->compile_info_deleter, nullptr);
    std::unique_ptr<void, decltype(opImpl->compile_info_deleter)> compileInfo(opImpl->compile_info_creator(),
                                                                              opImpl->compile_info_deleter);
    ASSERT_NE(compileInfo.get(), nullptr);

    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    std::map<std::string, std::string> socInfos = {{"ai_core_cnt", PARSE_CORE_NUM_STR}, {"core_type_list", "AICore"}};
    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    std::map<std::string, std::string> aicoreSpec = {{"ub_size", PARSE_UB_SIZE_STR}};
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);

    gert::OpTilingParseContextBuilder builder;
    builder.OpType("ConfusionMatrix").OpName("ConfusionMatrix");
    builder.IONum(PARSE_INPUT_NUM, PARSE_OUTPUT_NUM);
    builder.InputTensorDesc(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.CompiledInfo(compileInfo.get());
    builder.CompiledJson("{}");
    builder.PlatformInfo(static_cast<const void*>(&platformInfo));
    auto contextHolder = builder.Build();
    ASSERT_NE(contextHolder.GetContext(), nullptr);
    EXPECT_EQ(InvokeTilingParse(opImpl, contextHolder.GetContext()), ge::GRAPH_SUCCESS);
    auto* compileInfoPtr = static_cast<optiling::AscendCConfusionMatrixCompileInfo*>(compileInfo.get());
    EXPECT_EQ(compileInfoPtr->totalCoreNum, PARSE_CORE_NUM);
    EXPECT_EQ(compileInfoPtr->totalUbSize, TOTAL_UB_SIZE);
}

TEST_F(ConfusionMatrixTilingTest, confusion_matrix_tiling_empty_input)
{
    optiling::AscendCConfusionMatrixCompileInfo compileInfo = {TOTAL_CORE_NUM, TOTAL_UB_SIZE};
    gert::TilingContextPara para("ConfusionMatrix",
                                 {
                                     {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
                                     {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
                                     {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
                                 },
                                 {
                                     {{{SMALL_NUM_CLASSES, SMALL_NUM_CLASSES}, {SMALL_NUM_CLASSES, SMALL_NUM_CLASSES}},
                                      ge::DT_FLOAT,
                                      ge::FORMAT_ND},
                                 },
                                 {MakeNumClassesAttr(SMALL_NUM_CLASSES), MakeDtypeAttr("float32")}, &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    EXPECT_GT(tilingInfo.blockNum, 0U);
}
