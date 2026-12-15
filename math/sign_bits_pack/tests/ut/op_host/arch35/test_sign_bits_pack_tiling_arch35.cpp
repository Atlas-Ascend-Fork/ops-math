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
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "op_tiling_parse_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "platform/platform_infos_def.h"
#include "math/sign_bits_pack/op_host/arch35/sign_bits_pack_tiling_arch35.h"

using namespace std;
using namespace ge;

namespace {
uint64_t g_compileInfoPlaceholder = 0;
}

class SignBitsPackTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SignBitsPackTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SignBitsPackTilingTest TearDown" << std::endl; }
};

// 正常1D输入 N=256 fp32 size=1
TEST_F(SignBitsPackTilingTest, test_tiling_normal_256_fp32_size1)
{
    gert::TilingContextPara tilingContextPara("SignBitsPack",
                                              {
                                                  {{{256}, {256}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 32}, {1, 32}}, ge::DT_UINT8, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"size", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &g_compileInfoPlaceholder);
    uint64_t expectTilingKey = 1;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, EMPTY_EXPECT_TILING_DATA, {0});
}

// 正常1D输入 N=512 fp16 size=8
TEST_F(SignBitsPackTilingTest, test_tiling_normal_512_fp16_size8)
{
    gert::TilingContextPara tilingContextPara("SignBitsPack",
                                              {
                                                  {{{512}, {512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{8, 8}, {8, 8}}, ge::DT_UINT8, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"size", Ops::Math::AnyValue::CreateFrom<int64_t>(8)},
                                              },
                                              &g_compileInfoPlaceholder);
    uint64_t expectTilingKey = 1;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, EMPTY_EXPECT_TILING_DATA, {0});
}

// 空Tensor N=0
TEST_F(SignBitsPackTilingTest, test_tiling_empty_tensor)
{
    gert::TilingContextPara tilingContextPara("SignBitsPack",
                                              {
                                                  {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 0}, {1, 0}}, ge::DT_UINT8, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"size", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &g_compileInfoPlaceholder);
    uint64_t expectTilingKey = 0;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, EMPTY_EXPECT_TILING_DATA, {0});
}

// 非8倍数 N=17 fp32 size=1 (填充场景)
TEST_F(SignBitsPackTilingTest, test_tiling_non8_pad)
{
    gert::TilingContextPara tilingContextPara("SignBitsPack",
                                              {
                                                  {{{17}, {17}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 3}, {1, 3}}, ge::DT_UINT8, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"size", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &g_compileInfoPlaceholder);
    uint64_t expectTilingKey = 1;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, EMPTY_EXPECT_TILING_DATA, {0});
}

namespace {
gert::StorageShape MakeTilingShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    shape.MutableOriginShape().SetDimNum(dims.size());
    shape.MutableStorageShape().SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        shape.MutableOriginShape().SetDim(i, dims[i]);
        shape.MutableStorageShape().SetDim(i, dims[i]);
    }
    return shape;
}

gert::TilingContextPara MakeSignBitsPackContext(const std::vector<int64_t>& inputShape, ge::DataType inputType,
                                                const std::vector<int64_t>& outputShape, ge::DataType outputType,
                                                int64_t size, uint64_t coreNum = 64)
{
    return gert::TilingContextPara("SignBitsPack", {{MakeTilingShape(inputShape), inputType, ge::FORMAT_ND}},
                                   {{MakeTilingShape(outputShape), outputType, ge::FORMAT_ND}},
                                   {{"size", Ops::Math::AnyValue::CreateFrom<int64_t>(size)}},
                                   &g_compileInfoPlaceholder, coreNum);
}
} // namespace

TEST_F(SignBitsPackTilingTest, test_tiling_empty_rejects_input_dtype)
{
    ExecuteTestCase(MakeSignBitsPackContext({0}, ge::DT_UINT8, {1, 0}, ge::DT_UINT8, 1), ge::GRAPH_FAILED);
}

TEST_F(SignBitsPackTilingTest, test_tiling_empty_rejects_rank)
{
    ExecuteTestCase(MakeSignBitsPackContext({0, 0}, ge::DT_FLOAT, {1, 0}, ge::DT_UINT8, 1), ge::GRAPH_FAILED);
}

TEST_F(SignBitsPackTilingTest, test_tiling_empty_rejects_size)
{
    ExecuteTestCase(MakeSignBitsPackContext({0}, ge::DT_FLOAT, {1, 0}, ge::DT_UINT8, 0), ge::GRAPH_FAILED);
}

TEST_F(SignBitsPackTilingTest, test_tiling_rejects_indivisible_size)
{
    ExecuteTestCase(MakeSignBitsPackContext({17}, ge::DT_FLOAT, {2, 2}, ge::DT_UINT8, 2), ge::GRAPH_FAILED);
}

TEST_F(SignBitsPackTilingTest, test_tiling_rejects_output_rank1)
{
    ExecuteTestCase(MakeSignBitsPackContext({8}, ge::DT_FLOAT, {1}, ge::DT_UINT8, 1), ge::GRAPH_FAILED);
}

TEST_F(SignBitsPackTilingTest, test_tiling_rejects_output_rank3)
{
    ExecuteTestCase(MakeSignBitsPackContext({8}, ge::DT_FLOAT, {1, 1, 1}, ge::DT_UINT8, 1), ge::GRAPH_FAILED);
}

TEST_F(SignBitsPackTilingTest, test_tiling_rejects_output_dtype)
{
    ExecuteTestCase(MakeSignBitsPackContext({8}, ge::DT_FLOAT, {1, 1}, ge::DT_FLOAT, 1), ge::GRAPH_FAILED);
}

TEST_F(SignBitsPackTilingTest, test_tiling_rejects_output_shape)
{
    ExecuteTestCase(MakeSignBitsPackContext({8}, ge::DT_FLOAT, {1, 0}, ge::DT_UINT8, 1), ge::GRAPH_FAILED);
}

TEST_F(SignBitsPackTilingTest, test_tiling_rejects_zero_core_num)
{
    ExecuteTestCase(MakeSignBitsPackContext({8}, ge::DT_FLOAT, {1, 1}, ge::DT_UINT8, 1, 0), ge::GRAPH_FAILED);
}

// x 含负维 {-1}（非法维度或动态标记进入具体 shape 语义），GetShapeSize() 乘积为负 -> EZ0015 唯一首错
TEST_F(SignBitsPackTilingTest, test_tiling_rejects_negative_shape_size)
{
    auto& errors = ErrorManager::GetInstance();
    ASSERT_EQ(errors.Init(), 0);
    (void)errors.GetRawErrorMessages();
    ExecuteTestCase(MakeSignBitsPackContext({-1}, ge::DT_FLOAT, {1, 0}, ge::DT_UINT8, 1), ge::GRAPH_FAILED);
    const auto reports = errors.GetRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    EXPECT_EQ(reports[0].error_id, "EZ0015");
    const auto& args = reports[0].args_map;
    EXPECT_EQ(args.at("param_name"), "x");
    EXPECT_EQ(args.at("incorrect_size"), "-1");
    EXPECT_NE(args.at("reason").find("The element count of x is invalid or overflows"), std::string::npos);
}

TEST_F(SignBitsPackTilingTest, test_tiling_huge_dim_no_signed_overflow)
{
    constexpr int64_t kHuge = 9223372036854775801LL; // INT64_MAX - 6
    ExecuteTestCase(MakeSignBitsPackContext({kHuge}, ge::DT_FLOAT, {1, 1152921504606846976LL}, ge::DT_UINT8, 1),
                    ge::GRAPH_SUCCESS, 1, EMPTY_EXPECT_TILING_DATA, {0});
}

TEST_F(SignBitsPackTilingTest, test_tiling_single_element)
{
    ExecuteTestCase(MakeSignBitsPackContext({1}, ge::DT_FLOAT, {1, 1}, ge::DT_UINT8, 1), ge::GRAPH_SUCCESS, 1,
                    EMPTY_EXPECT_TILING_DATA, {0});
}

TEST_F(SignBitsPackTilingTest, test_tiling_int64_max_no_signed_overflow)
{
    constexpr int64_t kMax = 9223372036854775807LL;
    ExecuteTestCase(MakeSignBitsPackContext({kMax}, ge::DT_FLOAT, {1, 1152921504606846976LL}, ge::DT_UINT8, 1),
                    ge::GRAPH_SUCCESS, 1, EMPTY_EXPECT_TILING_DATA, {0});
}

TEST_F(SignBitsPackTilingTest, test_tiling_int64_max_rejects_zero_size)
{
    constexpr int64_t kMax = 9223372036854775807LL;
    ExecuteTestCase(MakeSignBitsPackContext({kMax}, ge::DT_FLOAT, {1, 0}, ge::DT_UINT8, 0), ge::GRAPH_FAILED);
}

namespace {
// TilingParse 注册链直调：经注册表拿 tiling_parse，用 OpTilingParseContextBuilder 构造上下文
const gert::OpImplKernelRegistry::OpImplFunctionsV2* GetSignBitsPackOpImpl()
{
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    EXPECT_NE(spaceRegistry, nullptr);
    const auto* opImpl = spaceRegistry->GetOpImpl("SignBitsPack");
    EXPECT_NE(opImpl, nullptr);
    return opImpl;
}
} // namespace

TEST_F(SignBitsPackTilingTest, test_tiling_parse_prepare_normal)
{
    const auto* opImpl = GetSignBitsPackOpImpl();
    ASSERT_NE(opImpl, nullptr);
    // TilingParse<SignBitsPackCompileInfo>(TilingPrepareForSignBitsPack) 注册链生效
    ASSERT_NE(opImpl->tiling_parse, nullptr);
    ASSERT_NE(opImpl->compile_info_creator, nullptr);
    ASSERT_NE(opImpl->compile_info_deleter, nullptr);
    std::unique_ptr<void, decltype(opImpl->compile_info_deleter)> compileInfo(opImpl->compile_info_creator(),
                                                                              opImpl->compile_info_deleter);
    ASSERT_NE(compileInfo.get(), nullptr);

    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    std::map<std::string, std::string> socInfos = {{"ai_core_cnt", "48"}, {"core_type_list", "AICore"}};
    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    std::map<std::string, std::string> aicoreSpec = {{"ub_size", "262144"}};
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);

    gert::OpTilingParseContextBuilder builder;
    builder.OpType("SignBitsPack").OpName("SignBitsPack");
    builder.IONum(1, 1);
    builder.InputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::DT_UINT8, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.CompiledInfo(compileInfo.get());
    builder.CompiledJson("{}");
    builder.PlatformInfo(reinterpret_cast<const void*>(&platformInfo));
    auto contextHolder = builder.Build();
    ASSERT_NE(contextHolder.GetContext(), nullptr);

    // 初始零值，调用后由平台信息填充 coreNum/ubSize
    auto* ci = static_cast<optiling::SignBitsPackCompileInfo*>(compileInfo.get());
    EXPECT_EQ(ci->coreNum, 0UL);
    EXPECT_EQ(ci->ubSize, 0UL);
    EXPECT_EQ(opImpl->tiling_parse(reinterpret_cast<gert::KernelContext*>(contextHolder.GetContext())),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ci->coreNum, 48UL);
    EXPECT_EQ(ci->ubSize, 262144UL);
}

// 证据边界（不虚构负向 UT）：OpTilingParseContextBuilder::Build 对缺 CompiledInfo/PlatformInfo
// 的输入在构造期即拒绝（GetContext() 返回 null），产品侧 GetCompiledInfo/GetPlatformInfo 判空
// 分支（upstream 语义纵深防御）无法经该框架注入；不手工伪造 standard_layout POD 上下文。
