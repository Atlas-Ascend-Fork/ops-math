/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_stft_infershape.cpp
 * \brief
 */
#include <gtest/gtest.h>
#include <iostream>
#include <limits>
#include "infershape_context_faker.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "op_infer_datatype_context_builder.h"
#include "exe_graph/runtime/infer_datatype_context.h"

class STFT : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "STFT SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "STFT TearDown" << std::endl; }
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

static void ExeTestCase(std::vector<std::vector<int64_t>> expectResults, const gert::StorageShape& xShape,
                        const gert::StorageShape& windowShape, gert::StorageShape& outputShape, ge::DataType inputDtype,
                        ge::DataType windowDtype, ge::DataType outputDtype, int64_t hopLength, int64_t winLength,
                        bool normalized, bool onesided, bool returnComplex, int64_t nFft,
                        ge::graphStatus testCaseResult = ge::GRAPH_SUCCESS)
{
    /* make infershape context */
    std::vector<gert::Tensor*> inputTensors = {(gert::Tensor*)&xShape, (gert::Tensor*)&xShape,
                                               (gert::Tensor*)&windowShape};
    std::vector<gert::StorageShape*> outputShapes = {&outputShape};
    auto contextHolder = gert::InferShapeContextFaker()
                             .SetOpType("STFT")
                             .NodeIoNum(3, 1)
                             .NodeInputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(2, windowDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, outputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputTensors(inputTensors)
                             .OutputShapes(outputShapes)
                             .Attr("hop_length", hopLength)
                             .Attr("win_length", winLength)
                             .Attr("normalized", normalized)
                             .Attr("onesided", onesided)
                             .Attr("return_complex", returnComplex)
                             .Attr("n_fft", nFft)
                             .Build();

    /* get infershape func */
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    auto inferShapeFunc = spaceRegistry->GetOpImpl("STFT")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    /* do infershape */
    EXPECT_EQ(inferShapeFunc(contextHolder.GetContext()), testCaseResult);
    for (size_t i = 0; i < expectResults.size(); i++) {
        EXPECT_EQ(ToVector(*contextHolder.GetContext()->GetOutputShape(i)), expectResults[i]);
    }
}

static void ExeTestCaseNoNFft(const gert::StorageShape& xShape, const gert::StorageShape& windowShape,
                              gert::StorageShape& outputShape, ge::DataType inputDtype, ge::DataType windowDtype,
                              ge::DataType outputDtype, int64_t hopLength, int64_t winLength, bool normalized,
                              bool onesided, bool returnComplex, ge::graphStatus testCaseResult = ge::GRAPH_SUCCESS)
{
    /* make infershape context */
    std::vector<gert::Tensor*> inputTensors = {(gert::Tensor*)&xShape, (gert::Tensor*)&xShape,
                                               (gert::Tensor*)&windowShape};
    std::vector<gert::StorageShape*> outputShapes = {&outputShape};
    auto contextHolder = gert::InferShapeContextFaker()
                             .SetOpType("STFT")
                             .NodeIoNum(3, 1)
                             .NodeInputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(2, windowDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, outputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputTensors(inputTensors)
                             .OutputShapes(outputShapes)
                             .Attr("hop_length", hopLength)
                             .Attr("win_length", winLength)
                             .Attr("normalized", normalized)
                             .Attr("onesided", onesided)
                             .Attr("return_complex", returnComplex)
                             .Build();

    /* get infershape func */
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    auto inferShapeFunc = spaceRegistry->GetOpImpl("STFT")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    /* do infershape */
    EXPECT_EQ(inferShapeFunc(contextHolder.GetContext()), testCaseResult);
}

TEST_F(STFT, STFT_FP32_IN_1D_NO_WIN_ONESIDED_RETURN_REAL)
{
    gert::StorageShape xShape = {{10}, {}};
    gert::StorageShape windowShape = {{3}, {}};
    gert::StorageShape outputShape = {{}, {}};
    int64_t hopLength = 3;
    int64_t winLength = 3;
    bool normalized = false;
    bool onesided = true;
    bool returnComplex = false;
    int64_t nFft = 3;
    ge::DataType inputDtype = ge::DT_FLOAT;
    ge::DataType windowDtype = ge::DT_FLOAT;
    ge::DataType outputDtype = ge::DT_FLOAT;
    std::vector<int64_t> expectResult = {2, 3, 2};
    ExeTestCase({expectResult}, xShape, windowShape, outputShape, inputDtype, windowDtype, outputDtype, hopLength,
                winLength, normalized, onesided, returnComplex, nFft, ge::GRAPH_SUCCESS);
}

TEST_F(STFT, STFT_CFP128_IN_1D_NO_WIN_TWOSIDED_RETURN_COMPLEX)
{
    gert::StorageShape xShape = {{10}, {}};
    gert::StorageShape windowShape = {{3}, {}};
    gert::StorageShape outputShape = {{}, {}};
    int64_t hopLength = 3;
    int64_t winLength = 3;
    bool normalized = false;
    bool onesided = false;
    bool returnComplex = true;
    int64_t nFft = 3;
    ge::DataType inputDtype = ge::DT_FLOAT;
    ge::DataType windowDtype = ge::DT_FLOAT;
    ge::DataType outputDtype = ge::DT_COMPLEX64;
    std::vector<int64_t> expectResult = {3, 3};
    ExeTestCase({expectResult}, xShape, windowShape, outputShape, inputDtype, windowDtype, outputDtype, hopLength,
                winLength, normalized, onesided, returnComplex, nFft, ge::GRAPH_SUCCESS);
}

TEST_F(STFT, STFT_FP64_IN_2D_NO_WIN_ONESIDED_RETURN_REAL)
{
    gert::StorageShape xShape = {{1, 10}, {}};
    gert::StorageShape windowShape = {{3}, {}};
    gert::StorageShape outputShape = {{}, {}};
    int64_t hopLength = 3;
    int64_t winLength = 3;
    bool normalized = false;
    bool onesided = true;
    bool returnComplex = false;
    int64_t nFft = 3;
    ge::DataType inputDtype = ge::DT_FLOAT;
    ge::DataType windowDtype = ge::DT_FLOAT;
    ge::DataType outputDtype = ge::DT_FLOAT;
    std::vector<int64_t> expectResult = {1, 2, 3, 2};
    ExeTestCase({expectResult}, xShape, windowShape, outputShape, inputDtype, windowDtype, outputDtype, hopLength,
                winLength, normalized, onesided, returnComplex, nFft, ge::GRAPH_SUCCESS);
}

TEST_F(STFT, STFT_CFP64_IN_2D_NO_WIN_TWOSIDED_RETURN_COMPLEX)
{
    gert::StorageShape xShape = {{1, 10}, {}};
    gert::StorageShape windowShape = {{3}, {}};
    gert::StorageShape outputShape = {{}, {}};
    int64_t hopLength = 3;
    int64_t winLength = 3;
    bool normalized = false;
    bool onesided = false;
    bool returnComplex = true;
    int64_t nFft = 3;
    ge::DataType inputDtype = ge::DT_FLOAT;
    ge::DataType windowDtype = ge::DT_FLOAT;
    ge::DataType outputDtype = ge::DT_COMPLEX64;
    std::vector<int64_t> expectResult = {1, 3, 3};
    ExeTestCase({expectResult}, xShape, windowShape, outputShape, inputDtype, windowDtype, outputDtype, hopLength,
                winLength, normalized, onesided, returnComplex, nFft, ge::GRAPH_SUCCESS);
}

TEST_F(STFT, STFT_FP64_IN_CFP128_WIN_RETURN_COMPLEX)
{
    gert::StorageShape xShape = {{10}, {}};
    gert::StorageShape windowShape = {{3}, {}};
    gert::StorageShape outputShape = {{}, {}};
    int64_t hopLength = 3;
    int64_t winLength = 3;
    bool normalized = false;
    bool onesided = false;
    bool returnComplex = true;
    int64_t nFft = 3;
    ge::DataType inputDtype = ge::DT_FLOAT;
    ge::DataType windowDtype = ge::DT_FLOAT;
    ge::DataType outputDtype = ge::DT_COMPLEX64;
    std::vector<int64_t> expectResult = {3, 3};
    ExeTestCase({expectResult}, xShape, windowShape, outputShape, inputDtype, windowDtype, outputDtype, hopLength,
                winLength, normalized, onesided, returnComplex, nFft, ge::GRAPH_SUCCESS);
}

TEST_F(STFT, STFT_FP64_IN_CFP128_WIN_RETURN_REAL)
{
    gert::StorageShape xShape = {{10}, {}};
    gert::StorageShape windowShape = {{3}, {}};
    gert::StorageShape outputShape = {{}, {}};
    int64_t hopLength = 3;
    int64_t winLength = 3;
    bool normalized = false;
    bool onesided = false;
    bool returnComplex = false;
    int64_t nFft = 3;
    ge::DataType inputDtype = ge::DT_FLOAT;
    ge::DataType windowDtype = ge::DT_FLOAT;
    ge::DataType outputDtype = ge::DT_FLOAT;
    std::vector<int64_t> expectResult = {3, 3, 2};
    ExeTestCase({expectResult}, xShape, windowShape, outputShape, inputDtype, windowDtype, outputDtype, hopLength,
                winLength, normalized, onesided, returnComplex, nFft, ge::GRAPH_SUCCESS);
}

// exception instance
TEST_F(STFT, STFT_NO_N_FFT)
{
    gert::StorageShape xShape = {{10}, {}};
    gert::StorageShape windowShape = {{3}, {}};
    gert::StorageShape outputShape = {{}, {}};
    int64_t hopLength = 3;
    int64_t winLength = 3;
    bool normalized = false;
    bool onesided = false;
    bool returnComplex = false;
    ge::DataType inputDtype = ge::DT_FLOAT;
    ge::DataType windowDtype = ge::DT_FLOAT;
    ge::DataType outputDtype = ge::DT_FLOAT;
    ExeTestCaseNoNFft(xShape, windowShape, outputShape, inputDtype, windowDtype, outputDtype, hopLength, winLength,
                      normalized, onesided, returnComplex, ge::GRAPH_FAILED);
}

TEST_F(STFT, STFT_INPUT_NOT_1D_2D)
{
    gert::StorageShape xShape = {{1, 1, 10}, {}};
    gert::StorageShape windowShape = {{1}, {}};
    gert::StorageShape outputShape = {{}, {}};
    int64_t hopLength = 3;
    int64_t winLength = 3;
    bool normalized = false;
    bool onesided = false;
    bool returnComplex = false;
    int64_t nFft = 3;
    ge::DataType inputDtype = ge::DT_FLOAT;
    ge::DataType windowDtype = ge::DT_FLOAT;
    ge::DataType outputDtype = ge::DT_FLOAT;
    ExeTestCase({}, xShape, windowShape, outputShape, inputDtype, windowDtype, outputDtype, hopLength, winLength,
                normalized, onesided, returnComplex, nFft, ge::GRAPH_FAILED);
}

TEST_F(STFT, STFT_WINDOWS_NOT_1D)
{
    gert::StorageShape xShape = {{10}, {}};
    gert::StorageShape windowShape = {{1, 3}, {}};
    gert::StorageShape outputShape = {{}, {}};
    int64_t hopLength = 3;
    int64_t winLength = 3;
    bool normalized = false;
    bool onesided = false;
    bool returnComplex = false;
    int64_t nFft = 3;
    ge::DataType inputDtype = ge::DT_FLOAT;
    ge::DataType windowDtype = ge::DT_FLOAT;
    ge::DataType outputDtype = ge::DT_FLOAT;
    ExeTestCase({}, xShape, windowShape, outputShape, inputDtype, windowDtype, outputDtype, hopLength, winLength,
                normalized, onesided, returnComplex, nFft, ge::GRAPH_FAILED);
}

TEST_F(STFT, STFT_WINDOWS_LEN_NOT_MATCH)
{
    gert::StorageShape xShape = {{10}, {}};
    gert::StorageShape windowShape = {{4}, {}};
    gert::StorageShape outputShape = {{}, {}};
    int64_t hopLength = 3;
    int64_t winLength = 3;
    bool normalized = false;
    bool onesided = false;
    bool returnComplex = false;
    int64_t nFft = 3;
    ge::DataType inputDtype = ge::DT_FLOAT;
    ge::DataType windowDtype = ge::DT_FLOAT;
    ge::DataType outputDtype = ge::DT_FLOAT;
    ExeTestCase({}, xShape, windowShape, outputShape, inputDtype, windowDtype, outputDtype, hopLength, winLength,
                normalized, onesided, returnComplex, nFft, ge::GRAPH_FAILED);
}

struct STFTInferShapeAttrCase {
    const char* name;
    int64_t inputLength;
    int64_t nFft;
    int64_t hopLength;
    int64_t winLength;
    int64_t windowLength;
    bool onesided;
    std::vector<int64_t> expectedShape;
};

class STFTInferShapeAttrs : public testing::TestWithParam<STFTInferShapeAttrCase> {};

TEST_P(STFTInferShapeAttrs, ValidatesAttributes)
{
    const auto& testCase = GetParam();
    gert::StorageShape xShape = {{testCase.inputLength}, {}};
    gert::StorageShape windowShape = {{testCase.windowLength}, {}};
    gert::StorageShape outputShape = {{}, {}};
    const bool valid = !testCase.expectedShape.empty();
    std::vector<std::vector<int64_t>> expectedResults;
    if (valid) {
        expectedResults.push_back(testCase.expectedShape);
    }
    ExeTestCase(expectedResults, xShape, windowShape, outputShape, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_COMPLEX64,
                testCase.hopLength, testCase.winLength, false, testCase.onesided, true, testCase.nFft,
                valid ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED);
}

INSTANTIATE_TEST_SUITE_P(
    STFT, STFTInferShapeAttrs,
    testing::Values(
        STFTInferShapeAttrCase{"ZeroNFft", 10, 0, 1, 1, 1, true, {}},
        STFTInferShapeAttrCase{"NegativeNFft", 10, -4, 1, 1, 1, true, {}},
        STFTInferShapeAttrCase{"MinimumNFft", 10, std::numeric_limits<int64_t>::min(), 1, 1, 1, true, {}},
        STFTInferShapeAttrCase{"NFftExceedsInput", 10, 11, 16, 4, 4, true, {}},
        STFTInferShapeAttrCase{"DefaultHopZeroNFftOne", 10, 1, 0, 0, 1, true, {}},
        STFTInferShapeAttrCase{"DefaultHopZeroNFftTwo", 10, 2, 0, 0, 2, true, {}},
        STFTInferShapeAttrCase{"DefaultHopZeroNFftThree", 10, 3, 0, 0, 3, true, {}},
        STFTInferShapeAttrCase{"NegativeHop", 10, 4, -1, 4, 4, true, {}},
        STFTInferShapeAttrCase{"MinimumHop", 10, 4, std::numeric_limits<int64_t>::min(), 4, 4, true, {}},
        STFTInferShapeAttrCase{"NegativeWin", 10, 4, 1, -1, -1, true, {}},
        STFTInferShapeAttrCase{"WinExceedsNFft", 10, 4, 1, 5, 5, true, {}},
        STFTInferShapeAttrCase{"TruncatedNFft", 10, 4294967300LL, 1, 4, 4, true, {}},
        STFTInferShapeAttrCase{"TruncatedNegativeNFft", 10, -4294967292LL, 1, 4, 4, true, {}},
        STFTInferShapeAttrCase{"TruncatedNegativeHop", 10, 4, -4294967295LL, 4, 4, true, {}},
        STFTInferShapeAttrCase{"TruncatedNegativeWin", 10, 4, 1, -4294967292LL, 4, true, {}},
        STFTInferShapeAttrCase{"DefaultLengths", 10, 4, 0, 0, 4, true, {3, 7}},
        STFTInferShapeAttrCase{"NFftOneWithExplicitHop", 10, 1, 1, 0, 1, true, {1, 10}},
        STFTInferShapeAttrCase{"NFftTwoWithExplicitHop", 10, 2, 1, 0, 2, true, {2, 9}},
        STFTInferShapeAttrCase{"NFftThreeWithExplicitHop", 10, 3, 1, 0, 3, true, {2, 8}},
        STFTInferShapeAttrCase{"InputEqualsNFft", 4, 4, 1, 4, 4, true, {3, 1}},
        STFTInferShapeAttrCase{"HopExceedsInput", 10, 4, 16, 2, 2, true, {3, 1}},
        STFTInferShapeAttrCase{"LargeHop", 10, 4, 4294967297LL, 4, 4, true, {3, 1}},
        STFTInferShapeAttrCase{
            "LargeNFftAndWin", 4294967304LL, 4294967300LL, 1, 4294967300LL, 4294967300LL, true, {2147483651LL, 5}},
        STFTInferShapeAttrCase{
            "LargeTwoSidedNFft", 4294967304LL, 4294967300LL, 1, 4294967300LL, 4294967300LL, false, {4294967300LL, 5}},
        STFTInferShapeAttrCase{"UnknownInputLength", -1, 4, 1, 4, 4, true, {3, -1}}),
    [](const testing::TestParamInfo<STFTInferShapeAttrCase>& info) { return info.param.name; });

namespace {
constexpr int64_t STFT_TEST_HOP_LENGTH = 3;
constexpr int64_t STFT_TEST_WIN_LENGTH = 3;
constexpr int64_t STFT_TEST_N_FFT = 3;
constexpr uint32_t STFT_TEST_INPUT_NUM = 3;
constexpr uint32_t STFT_TEST_OUTPUT_NUM = 1;
ge::DataType RunStftInferDataType(ge::DataType xType, bool withWindow, ge::DataType windowType, bool returnComplex,
                                  bool* success = nullptr)
{
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    if (spaceRegistry == nullptr) {
        EXPECT_NE(spaceRegistry, nullptr);
        if (success != nullptr) {
            *success = false;
        }
        return ge::DT_UNDEFINED;
    }
    auto opImpl = spaceRegistry->GetOpImpl("STFT");
    if (opImpl == nullptr || opImpl->infer_datatype == nullptr) {
        EXPECT_NE(opImpl, nullptr);
        EXPECT_NE(opImpl == nullptr ? nullptr : opImpl->infer_datatype, nullptr);
        if (success != nullptr) {
            *success = false;
        }
        return ge::DT_UNDEFINED;
    }
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("STFT").OpName("STFT");
    if (withWindow) {
        builder.IONum(STFT_TEST_INPUT_NUM, STFT_TEST_OUTPUT_NUM);
        builder.InputTensorDesc(0, xType, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.InputTensorDesc(1, xType, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.InputTensorDesc(2, windowType, ge::FORMAT_ND, ge::FORMAT_ND);
    } else {
        builder.IONum(1, STFT_TEST_OUTPUT_NUM);
        builder.InputTensorDesc(0, xType, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.AppendAttr(int64_t{STFT_TEST_HOP_LENGTH})
        .AppendAttr(int64_t{STFT_TEST_WIN_LENGTH})
        .AppendAttr(false)
        .AppendAttr(false)
        .AppendAttr(returnComplex)
        .AppendAttr(int64_t{STFT_TEST_N_FFT});
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    if (context == nullptr) {
        EXPECT_NE(context, nullptr);
        if (success != nullptr) {
            *success = false;
        }
        return ge::DT_UNDEFINED;
    }
    auto ret = opImpl->infer_datatype(context);
    if (success != nullptr) {
        *success = (ret == ge::GRAPH_SUCCESS);
    }
    return ret == ge::GRAPH_SUCCESS ? context->GetOutputDataType(0) : ge::DT_UNDEFINED;
}
} // namespace

TEST_F(STFT, STFT_infer_datatype_float_window)
{
    EXPECT_EQ(RunStftInferDataType(ge::DT_FLOAT, true, ge::DT_FLOAT, false), ge::DT_FLOAT);
    EXPECT_EQ(RunStftInferDataType(ge::DT_FLOAT, true, ge::DT_FLOAT, true), ge::DT_COMPLEX64);
    EXPECT_EQ(RunStftInferDataType(ge::DT_FLOAT, true, ge::DT_COMPLEX64, true), ge::DT_COMPLEX64);
    EXPECT_EQ(RunStftInferDataType(ge::DT_FLOAT, true, ge::DT_DOUBLE, false), ge::DT_DOUBLE);
    EXPECT_EQ(RunStftInferDataType(ge::DT_FLOAT, true, ge::DT_COMPLEX128, true), ge::DT_COMPLEX128);
}

TEST_F(STFT, STFT_infer_datatype_double_and_complex)
{
    EXPECT_EQ(RunStftInferDataType(ge::DT_DOUBLE, true, ge::DT_FLOAT, false), ge::DT_DOUBLE);
    EXPECT_EQ(RunStftInferDataType(ge::DT_DOUBLE, true, ge::DT_FLOAT, true), ge::DT_COMPLEX128);
    EXPECT_EQ(RunStftInferDataType(ge::DT_COMPLEX64, true, ge::DT_FLOAT, false), ge::DT_FLOAT);
    EXPECT_EQ(RunStftInferDataType(ge::DT_COMPLEX64, true, ge::DT_FLOAT, true), ge::DT_COMPLEX64);
    EXPECT_EQ(RunStftInferDataType(ge::DT_COMPLEX128, true, ge::DT_FLOAT, false), ge::DT_DOUBLE);
}

TEST_F(STFT, STFT_infer_datatype_without_window)
{
    EXPECT_EQ(RunStftInferDataType(ge::DT_FLOAT, false, ge::DT_FLOAT, false), ge::DT_FLOAT);
    EXPECT_EQ(RunStftInferDataType(ge::DT_FLOAT, false, ge::DT_FLOAT, true), ge::DT_COMPLEX64);
    EXPECT_EQ(RunStftInferDataType(ge::DT_DOUBLE, false, ge::DT_FLOAT, false), ge::DT_DOUBLE);
    EXPECT_EQ(RunStftInferDataType(ge::DT_DOUBLE, false, ge::DT_FLOAT, true), ge::DT_COMPLEX128);
    EXPECT_EQ(RunStftInferDataType(ge::DT_COMPLEX64, false, ge::DT_FLOAT, false), ge::DT_FLOAT);
}

TEST_F(STFT, STFT_infer_datatype_invalid_dtype)
{
    bool success = true;
    RunStftInferDataType(ge::DT_FLOAT16, true, ge::DT_FLOAT, false, &success);
    EXPECT_FALSE(success);
    success = true;
    RunStftInferDataType(ge::DT_FLOAT, true, ge::DT_FLOAT16, false, &success);
    EXPECT_FALSE(success);
}
