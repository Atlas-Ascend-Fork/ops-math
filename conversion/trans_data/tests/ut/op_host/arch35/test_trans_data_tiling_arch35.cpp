/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <map>
#include <string>
#include <type_traits>
#include <utility>
#include <gtest/gtest.h>
#include "base/dlog_pub.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "op_tiling_parse_context_builder.h"
#include "platform/platform_infos_def.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch35/transdata_tiling_arch35.h"

namespace {
using Tensor = gert::TilingContextPara::TensorDescription;
namespace Tiling = optiling::transdata_asc;

constexpr int64_t PACKED_C0_64 = 64;
constexpr int TEST_CORE_COUNT = 48;
constexpr int TEST_UB_SIZE_BYTES = 256 * 1024;
constexpr int TEST_UB_BLOCK_BYTES = 32;

// 在派生类中访问受保护的 KernelContext 基类，由编译器完成向上转换。
struct KernelContextAccess final : private gert::ExtendedKernelContext {
    static_assert(std::is_standard_layout_v<gert::ExtendedKernelContext>);

    static gert::KernelContext* From(gert::ExtendedKernelContext* context)
    {
        return static_cast<gert::KernelContext*>(context);
    }
};

// Ascend 950 和 960DT 共用 arch35 tiling。这里只构造形状，不分配对应大小的张量。
class TransDataTilingTest : public testing::Test {
protected:
    optiling::TransDataCompileInfo info_{TEST_CORE_COUNT, TEST_UB_SIZE_BYTES, TEST_UB_BLOCK_BYTES};

    void Check(const Tensor& input, const Tensor& output, int64_t key, const std::vector<int64_t>& expected)
    {
        gert::TilingContextPara para("TransData", {input}, {output}, &info_);
        auto bundle = BuildTilingContext(para);
        ASSERT_EQ(RunTiling(bundle, para), ge::GRAPH_SUCCESS);
        auto* ctx = bundle.context;
        EXPECT_EQ(ctx->GetTilingKey(), key);
        EXPECT_EQ(ctx->GetBlockDim(), info_.coreNum);
        ASSERT_EQ(ctx->GetWorkspaceNum(), 1U);
        EXPECT_EQ(ctx->GetWorkspaceSizes(1)[0], Tiling::kSyncWorkSpaceSize);
        auto* raw = ctx->GetRawTilingData();
        ASSERT_EQ(raw->GetDataSize(), expected.size() * sizeof(int64_t));
        const auto* fields = static_cast<const int64_t*>(raw->GetData());
        EXPECT_EQ(std::vector<int64_t>(fields, fields + expected.size()), expected);
    }

    void Reject(const Tensor& input, const Tensor& output)
    {
        ExecuteTestCase(gert::TilingContextPara("TransData", {input}, {output}, &info_), ge::GRAPH_FAILED);
    }
};

TEST_F(TransDataTilingTest, NdToNzBatchedTail)
{
    // 依次检查 C0、H、N、C 和线程数。
    Check({{{2, 3, 17, 33}, {2, 3, 17, 33}}, ge::DT_FLOAT16, ge::FORMAT_ND},
          {{{2, 3, 17, 33}, {2, 3, 3, 2, Tiling::N0_16, Tiling::C0_16}}, ge::DT_FLOAT16, ge::FORMAT_FRACTAL_NZ},
          Tiling::TILING_MODE_SIMT, {Tiling::C0_16, 6, 17, 33, Tiling::tNum512});
}

TEST_F(TransDataTilingTest, PaddedSizeSelectsLargeIndex)
{
    // 未补齐时两者均小于 2^31。增加一列使补齐后的元素数恰好达到 2^31。
    Check({{{65536, 32752}, {65536, 32752}}, ge::DT_FLOAT16, ge::FORMAT_ND},
          {{{65536, 32752}, {2047, 4096, Tiling::N0_16, Tiling::C0_16}}, ge::DT_FLOAT16, ge::FORMAT_FRACTAL_NZ},
          Tiling::TILING_MODE_SIMT, {Tiling::C0_16, 1, 65536, 32752, Tiling::tNum512});
    Check({{{65536, 32753}, {65536, 32753}}, ge::DT_FLOAT16, ge::FORMAT_ND},
          {{{65536, 32753}, {2048, 4096, Tiling::N0_16, Tiling::C0_16}}, ge::DT_FLOAT16, ge::FORMAT_FRACTAL_NZ},
          Tiling::TILING_MODE_SIMT_LARGE_SHAPE, {Tiling::C0_16, 1, 65536, 32753, Tiling::tNum256});
}

TEST_F(TransDataTilingTest, PackedFourBitUsesByteCounts)
{
    Check({{{17, 66}, {17, 66}}, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND},
          {{{17, 66}, {3, 2, Tiling::N0_16, Tiling::C0_32}}, ge::DT_FLOAT4_E2M1, ge::FORMAT_FRACTAL_NZ_C0_32},
          Tiling::TILING_MODE_SIMT, {Tiling::C0_16, 1, 17, 33, Tiling::tNum512});
    Check({{{17, 66}, {3, 2, Tiling::N0_16, Tiling::C0_32}}, ge::DT_FLOAT4_E2M1, ge::FORMAT_FRACTAL_NZ_C0_32},
          {{{17, 66}, {17, 66}}, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND}, Tiling::TILING_MODE_SIMT_NZ_TO_ND,
          {Tiling::C0_16, 3, Tiling::N0_16, 2, 1, 17, 33});
}

TEST_F(TransDataTilingTest, NzToNdPreservesBatchAndLogicalTail)
{
    // NZ→ND 按 C0、C1、N0、N1、H、N、C 顺序序列化。
    Check({{{2, 17, 65}, {2, 3, 2, Tiling::N0_16, Tiling::C0_32}}, ge::DT_INT8, ge::FORMAT_FRACTAL_NZ},
          {{{2, 17, 65}, {2, 17, 65}}, ge::DT_INT8, ge::FORMAT_ND}, Tiling::TILING_MODE_SIMT_NZ_TO_ND,
          {Tiling::C0_32, 3, Tiling::N0_16, 2, 2, 17, 65});
}

TEST_F(TransDataTilingTest, NzToNdRejectsInconsistentStorage)
{
    const Tensor output({{2, 17, 33}, {2, 17, 33}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    auto reject = [&](std::initializer_list<int64_t> storage) {
        SCOPED_TRACE(testing::PrintToString(storage));
        Reject({{{2, 17, 33}, storage}, ge::DT_FLOAT16, ge::FORMAT_FRACTAL_NZ}, output);
    };
    reject({3, 2, Tiling::N0_16, Tiling::C0_16});    // 存储形状少一维
    reject({1, 3, 2, Tiling::N0_16, Tiling::C0_16}); // 批次维度不匹配
    reject({2, 3, 2, 0, Tiling::C0_16});             // N0 为零
    reject({2, 3, 3, Tiling::N0_16, Tiling::C0_16}); // N1 与逻辑行数不匹配
    reject({2, 2, 2, Tiling::N0_16, Tiling::C0_16}); // C1 与逻辑列数不匹配
    reject({2, 3, 3, 8, Tiling::C0_16});             // N0 应为 16
    reject({2, 5, 2, Tiling::N0_16, Tiling::C0_8});  // FP16 的 C0 应为 16
}

TEST_F(TransDataTilingTest, NdToNzRejectsInvalidC0AndEmptyShape)
{
    const Tensor input({{16, 32}, {16, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    Reject(input, {{{16, 32}, {1, 1, Tiling::N0_16, Tiling::C0_32}}, ge::DT_FLOAT16, ge::FORMAT_FRACTAL_NZ});
    Reject(input, {{{16, 32}, {1, 1, Tiling::N0_16, Tiling::C0_32}}, ge::DT_FLOAT16, ge::FORMAT_FRACTAL_NZ_C0_16});
    Reject(input, {{{16, 32}, {2, 1, Tiling::N0_16, Tiling::C0_16}}, ge::DT_FLOAT16, ge::FORMAT_FRACTAL_NZ_C0_32});
    Reject({{{0, 32}, {0, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
           {{{0, 32}, {2, 0, Tiling::N0_16, Tiling::C0_16}}, ge::DT_FLOAT16, ge::FORMAT_FRACTAL_NZ});
}

TEST_F(TransDataTilingTest, RejectsNoCoreOrNoAvailableUb)
{
    const Tensor input({{16, 32}, {16, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    const Tensor output({{16, 32}, {2, 1, Tiling::N0_16, Tiling::C0_16}}, ge::DT_FLOAT16, ge::FORMAT_FRACTAL_NZ);
    info_.coreNum = 0;
    Reject(input, output);
    info_.coreNum = TEST_CORE_COUNT;
    info_.ubSize = 0;
    Reject(input, output);
    info_.ubSize = Tiling::SIMT_RSV_SIZE;
    Reject(input, output);
}

TEST_F(TransDataTilingTest, NdVectorIsReshapedBeforeTiling)
{
    Check({{{65}, {65}}, ge::DT_INT8, ge::FORMAT_ND},
          {{{65}, {3, 1, Tiling::N0_16, Tiling::C0_32}}, ge::DT_INT8, ge::FORMAT_FRACTAL_NZ}, Tiling::TILING_MODE_SIMT,
          {Tiling::C0_32, 1, 1, 65, Tiling::tNum512});
}

TEST_F(TransDataTilingTest, NzToNdExplicitBlockSizes)
{
    const std::pair<ge::Format, int64_t> formats[] = {{ge::FORMAT_FRACTAL_NZ_C0_2, Tiling::C0_2},
                                                      {ge::FORMAT_FRACTAL_NZ_C0_4, Tiling::C0_4},
                                                      {ge::FORMAT_FRACTAL_NZ_C0_16, Tiling::C0_16},
                                                      {ge::FORMAT_FRACTAL_NZ_C0_32, Tiling::C0_32}};
    constexpr int64_t columns = 33;
    for (const auto& [format, c0] : formats) {
        SCOPED_TRACE(c0);
        const int64_t c1 = (columns - 1) / c0 + 1;
        Check({{{17, columns}, {c1, 2, Tiling::N0_16, c0}}, ge::DT_INT32, format},
              {{{17, columns}, {17, columns}}, ge::DT_INT32, ge::FORMAT_ND}, Tiling::TILING_MODE_SIMT_NZ_TO_ND,
              {c0, c1, Tiling::N0_16, 2, 1, 17, columns});
    }
}

TEST_F(TransDataTilingTest, RejectsInvalidFormatPairsAndWidths)
{
    const Tensor nd({{17, 33}, {17, 33}}, ge::DT_FLOAT, ge::FORMAT_ND);
    const Tensor nz({{17, 33}, {5, 2, Tiling::N0_16, Tiling::C0_8}}, ge::DT_FLOAT, ge::FORMAT_FRACTAL_NZ);
    Reject(nd, nd);
    Reject(nz, nz);
    Reject(nd, {{{17, 33}, {17, 33}}, ge::DT_FLOAT, ge::FORMAT_NCHW});
    Reject(nd, {{{17, 33}, {2, 2, Tiling::N0_16, Tiling::C0_32}}, ge::DT_FLOAT, ge::FORMAT_FRACTAL_NZ});
    Reject(nd, {{{17, 33}, {0, 2, Tiling::N0_16, Tiling::C0_8}}, ge::DT_FLOAT, ge::FORMAT_FRACTAL_NZ});
    Reject({{{17, 33}, {2, Tiling::N0_16, Tiling::C0_8}}, ge::DT_FLOAT, ge::FORMAT_FRACTAL_NZ}, nd);
    Reject({{{0, 17, 33}, {0, 5, 2, Tiling::N0_16, Tiling::C0_8}}, ge::DT_FLOAT, ge::FORMAT_FRACTAL_NZ},
           {{{0, 17, 33}, {0, 17, 33}}, ge::DT_FLOAT, ge::FORMAT_ND});
}

TEST_F(TransDataTilingTest, PrepareReadsAivAndUbFromPlatform)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    auto impl = registry->GetOpImpl("TransData");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);
    const std::pair<int, int> specs[] = {
        {TEST_CORE_COUNT, TEST_UB_SIZE_BYTES}, {0, TEST_UB_SIZE_BYTES}, {TEST_CORE_COUNT, 0}};
    for (const auto& [coreCount, ubSize] : specs) {
        SCOPED_TRACE(testing::Message() << "coreCount=" << coreCount << ", ubSize=" << ubSize);
        fe::PlatFormInfos platform;
        platform.Init();
        std::map<std::string, std::string> soc = {{"ai_core_cnt", std::to_string(coreCount)},
                                                  {"core_type_list", "AICore"}};
        std::map<std::string, std::string> core = {{"ub_size", std::to_string(ubSize)}};
        platform.SetPlatformRes("SoCInfo", soc);
        platform.SetPlatformRes("AICoreSpec", core);
        optiling::TransDataCompileInfo compiled{};
        gert::OpTilingParseContextBuilder builder;
        builder.OpType("TransData").OpName("TransData");
        builder.IONum(1, 1);
        builder.InputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.OutputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ);
        builder.CompiledInfo(&compiled);
        builder.CompiledJson("{}");
        builder.PlatformInfo(&platform);
        auto holder = builder.Build();
        ASSERT_NE(holder.GetContext(), nullptr);
        auto ret = impl->tiling_parse(KernelContextAccess::From(holder.GetContext()));
        if (coreCount == 0 || ubSize == 0) {
            EXPECT_EQ(ret, ge::GRAPH_FAILED);
        } else {
            ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
            EXPECT_EQ(compiled.coreNum, coreCount);
            EXPECT_EQ(compiled.ubSize, ubSize);
            EXPECT_EQ(compiled.blockSize, TEST_UB_BLOCK_BYTES);
        }
    }
}

TEST_F(TransDataTilingTest, InfoLoggingPreservesTilingDataInBothDirections)
{
    // 修改仅限 OP 模块，本例结束后恢复日志级别与事件开关。
    struct ScopedOpLog {
        int32_t events = 0;
        int32_t level = dlog_getlevel(OP, &events);
        ~ScopedOpLog() { dlog_setlevel(OP, level, events); }
    } saved;
    ASSERT_GE(saved.level, 0);
    ASSERT_EQ(dlog_setlevel(OP, DLOG_INFO, saved.events), 0);
    const Tensor nd({{17, 33}, {17, 33}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    const Tensor nz({{17, 33}, {3, 2, Tiling::N0_16, Tiling::C0_16}}, ge::DT_FLOAT16, ge::FORMAT_FRACTAL_NZ);
    Check(nd, nz, Tiling::TILING_MODE_SIMT, {Tiling::C0_16, 1, 17, 33, Tiling::tNum512});
    Check(nz, nd, Tiling::TILING_MODE_SIMT_NZ_TO_ND, {Tiling::C0_16, 3, Tiling::N0_16, 2, 1, 17, 33});
}

TEST_F(TransDataTilingTest, NdToNzRequiresShapesAndCompileInfo)
{
    const Tensor nd({{17, 33}, {17, 33}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    const Tensor nz({{17, 33}, {3, 2, Tiling::N0_16, Tiling::C0_16}}, ge::DT_FLOAT16, ge::FORMAT_FRACTAL_NZ);
    const gert::TilingContextPara para("TransData", {nd}, {nz}, &info_);
    // KernelContext 的前三个输入槽依次为 x、y 和编译信息，逐项置空，保留描述符。
    for (size_t slot : {0U, 1U, 2U}) {
        SCOPED_TRACE(slot);
        auto bundle = BuildTilingContext(para);
        ASSERT_NE(bundle.context, nullptr);
        auto* entry = KernelContextAccess::From(bundle.context)->MutableInput(slot);
        ASSERT_NE(entry, nullptr);
        entry->Set(nullptr, nullptr);
        EXPECT_EQ(RunTiling(bundle, para), ge::GRAPH_FAILED);
    }
}

TEST_F(TransDataTilingTest, MissingWorkspaceFailsInEitherDirection)
{
    const Tensor nd({{17, 33}, {17, 33}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    const Tensor nz({{17, 33}, {3, 2, Tiling::N0_16, Tiling::C0_16}}, ge::DT_FLOAT16, ge::FORMAT_FRACTAL_NZ);
    for (bool reverse : {false, true}) {
        SCOPED_TRACE(reverse);
        const gert::TilingContextPara para("TransData", {reverse ? nz : nd}, {reverse ? nd : nz}, &info_);
        auto bundle = BuildTilingContext(para, false);
        ASSERT_NE(bundle.context, nullptr);
        ASSERT_EQ(bundle.context->GetWorkspaceSizes(1), nullptr);
        EXPECT_EQ(RunTiling(bundle, para), ge::GRAPH_FAILED);
    }
}

TEST_F(TransDataTilingTest, FourBitTypesUseHalfTheElementCountInBytes)
{
    for (auto type : {ge::DT_FLOAT4_E1M2, ge::DT_INT4, ge::DT_HIFLOAT4}) {
        SCOPED_TRACE(type);
        Check({{{17, 66}, {17, 66}}, type, ge::FORMAT_ND},
              {{{17, 66}, {3, 2, Tiling::N0_16, Tiling::C0_32}}, type, ge::FORMAT_FRACTAL_NZ_C0_32},
              Tiling::TILING_MODE_SIMT, {Tiling::C0_16, 1, 17, 33, Tiling::tNum512});
    }
    for (auto type : {ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E1M2}) {
        SCOPED_TRACE(type);
        Check({{{17, 66}, {2, 2, Tiling::N0_16, PACKED_C0_64}}, type, ge::FORMAT_FRACTAL_NZ},
              {{{17, 66}, {17, 66}}, type, ge::FORMAT_ND}, Tiling::TILING_MODE_SIMT_NZ_TO_ND,
              {Tiling::C0_32, 2, Tiling::N0_16, 2, 1, 17, 33});
    }
}

TEST_F(TransDataTilingTest, Float32AcceptsDefaultAndExtendedBlockWidth)
{
    const Tensor nd({{17, 33}, {17, 33}}, ge::DT_FLOAT, ge::FORMAT_ND);
    Check(nd, {{{17, 33}, {5, 2, Tiling::N0_16, Tiling::C0_8}}, ge::DT_FLOAT, ge::FORMAT_FRACTAL_NZ},
          Tiling::TILING_MODE_SIMT, {Tiling::C0_8, 1, 17, 33, Tiling::tNum512});
    Check(nd, {{{17, 33}, {3, 2, Tiling::N0_16, Tiling::C0_16}}, ge::DT_FLOAT, ge::FORMAT_FRACTAL_NZ},
          Tiling::TILING_MODE_SIMT, {Tiling::C0_16, 1, 17, 33, Tiling::tNum512});
}

TEST_F(TransDataTilingTest, ParseRejectsMissingResources)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    auto impl = registry->GetOpImpl("TransData");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);
    for (bool omitPlatform : {false, true}) {
        SCOPED_TRACE(omitPlatform);
        fe::PlatFormInfos platform;
        platform.Init();
        optiling::TransDataCompileInfo compiled{};
        gert::OpTilingParseContextBuilder builder;
        builder.OpType("TransData").OpName("TransData");
        builder.IONum(1, 1);
        builder.InputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.OutputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ);
        builder.CompiledInfo(&compiled);
        builder.CompiledJson("{}");
        builder.PlatformInfo(&platform);
        auto holder = builder.Build();
        ASSERT_NE(holder.GetContext(), nullptr);
        auto* ctx = KernelContextAccess::From(holder.GetContext());
        auto* missing = omitPlatform ? ctx->MutableInput(1) : ctx->GetOutput(0);
        ASSERT_NE(missing, nullptr);
        missing->Set(nullptr, nullptr);
        EXPECT_EQ(impl->tiling_parse(ctx), ge::GRAPH_FAILED);
    }
}
} // namespace
