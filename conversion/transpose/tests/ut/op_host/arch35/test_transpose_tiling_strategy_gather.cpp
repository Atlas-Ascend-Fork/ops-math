/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_transpose_tiling_strategy_gather.cpp
 * \brief gather 模板 Host 策略 UT + Kernel 静态模型
 */

#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include "test_transpose_tiling_strategy_common.h"
#include "../../../../op_kernel/arch35/transpose_tiling_data.h"
#include "../../../../op_kernel/arch35/transpose_tiling_key.h"
#include "../../../../op_host/arch35/transpose_tiling_gather_platform.h"
#define private public
#include "../../../../op_host/arch35/transpose_tiling_strategy_gather.h"
#undef private
#include "../../../../op_host/arch35/transpose_tiling_gather_helpers.h"
#include "../../../../op_host/arch35/transpose_tiling_dual_side_tiling.h"
#include "test_transpose_tiling_gather_model.h"

using namespace transpose_strategy_ut;
namespace gatherut = transpose_gather_ut;

namespace optiling {
struct TransposeGatherStrategyTestPeer {
    using Strategy = TransposeGatherStrategy;

    static TransposeGather::GatherPlatformParams ResolvePlatformParams(const Strategy& strategy)
    {
        return strategy.ResolveEffectivePlatformParams();
    }
    static const TransposeGather::GatherPlatformParams& GetResolvedPlatformParams(const Strategy& strategy)
    {
        return strategy.platformParams_;
    }
    static const TransposeGather::CandidateMetrics& GetLastMetrics(const Strategy& strategy)
    {
        return strategy.lastMetrics_;
    }
    static bool InitUbSplitForLayout(const Strategy& strategy, const TransposeGather::AxisSet& axisSet, bool borrow,
                                     uint32_t inFactor, uint32_t outFactor, TransposeGather::UbSplitInfo& ubLayout,
                                     std::vector<int8_t>& axisAtPos, uint8_t& failStage)
    {
        return strategy.InitUbSplitForLayout(axisSet, borrow, inFactor, outFactor, ubLayout, axisAtPos, failStage);
    }
    static bool CheckViewLevelAndContiguousRuns(const Strategy& strategy, const TransposeGather::AxisSet& axisSet,
                                                const std::vector<int8_t>& axisAtPos,
                                                const TransposeGather::UbSplitInfo& ubLayout, uint8_t& failStage)
    {
        return strategy.CheckViewLevelAndContiguousRuns(axisSet, axisAtPos, ubLayout, failStage);
    }
    static bool CheckLayoutResourceGates(const Strategy& strategy, const TransposeGather::AxisSet& axisSet,
                                         const TransposeGather::UbSplitInfo& ubLayout, int64_t inUbBytes,
                                         int64_t inUbElems, int64_t outRows, int64_t pitch, int64_t effectiveBudget,
                                         int64_t indexBytes, TransposeGather::CandidateMetrics& metrics,
                                         uint8_t& failStage)
    {
        return strategy.CheckLayoutResourceGates(axisSet, ubLayout, inUbBytes, inUbElems, outRows, pitch,
                                                 effectiveBudget, indexBytes, metrics, failStage);
    }
    static int64_t CalcBudgetAwareRowPitch(const Strategy& strategy, int64_t outRun, int64_t outRows, int8_t outCutPos,
                                           int64_t eleLen, int64_t elemPerBlock, int64_t dataBudget)
    {
        return strategy.CalcBudgetAwareRowPitch(outRun, outRows, outCutPos, eleLen, elemPerBlock, dataBudget);
    }
    static void CalcRankScore(const Strategy& strategy, int64_t idealHits, int64_t coreNum, int64_t maxBlocksPerCore,
                              TransposeGather::CandidateMetrics& metrics)
    {
        strategy.CalcRankScore(idealHits, coreNum, maxBlocksPerCore, metrics);
    }
    static uint32_t MaxFeasibleGrowFactor(const Strategy& strategy, const TransposeGather::AxisSet& axisSet,
                                          bool borrow, int64_t dataBudget, uint32_t inFactor, uint32_t outFactor,
                                          bool growOut, uint32_t maxValue, int64_t free, uint64_t baseElems)
    {
        return strategy.MaxFeasibleGrowFactor(axisSet, borrow, dataBudget, inFactor, outFactor, growOut, maxValue, free,
                                              baseElems);
    }
};
} // namespace optiling

using TestPeer = optiling::TransposeGatherStrategyTestPeer;

namespace {

struct BoardConfig {
    int64_t coreNum = 56;
    int64_t ubSize = kUbSize;
    int64_t cacheLine = kCacheLineSize;
    int64_t ubBlock = kUbBlockSize;
    int64_t vectorRegBytes = 256;
    int64_t npuArch = static_cast<int64_t>(Ops::Base::DAV_3510);
    bool isSupportSimt = true;
};

void ApplyPlatformConfig(fe::PlatFormInfos* platformInfo, const BoardConfig& boardConfig)
{
    ASSERT_NE(platformInfo, nullptr);
    std::map<std::string, std::string> soc = {
        {"vector_core_cnt", std::to_string(boardConfig.coreNum)},
        {"core_type_list", "CubeCore,VectorCore"},
    };
    std::map<std::string, std::string> vspec = {
        {"vector_reg_width", std::to_string(boardConfig.vectorRegBytes)},
        {"ub_size", std::to_string(boardConfig.ubSize)},
        {"ubblock_size", std::to_string(boardConfig.ubBlock)},
    };
    std::map<std::string, std::string> version = {{"NpuArch", std::to_string(boardConfig.npuArch)},
                                                  {"Short_SoC_version", "Ascend950"}};
    platformInfo->SetPlatformRes("SoCInfo", soc);
    platformInfo->SetPlatformRes("VectorCoreSpec", vspec);
    platformInfo->SetPlatformRes("AICoreSpec", vspec);
    platformInfo->SetPlatformRes("version", version);
}

TilingContextBundle BuildConfiguredContext(const gert::TilingContextPara& para,
                                           const BoardConfig& boardConfig = BoardConfig{})
{
    auto bundle = BuildTilingContext(para);
    ApplyPlatformConfig(bundle.context->GetPlatformInfo(), boardConfig);
    return bundle;
}

gert::StorageShape MakeStorageShape(const std::vector<int64_t>& shape)
{
    gert::StorageShape storage;
    storage.MutableStorageShape().SetDimNum(shape.size());
    storage.MutableOriginShape().SetDimNum(shape.size());
    for (size_t axisIndex = 0; axisIndex < shape.size(); ++axisIndex) {
        storage.MutableStorageShape().SetDim(axisIndex, shape[axisIndex]);
        storage.MutableOriginShape().SetDim(axisIndex, shape[axisIndex]);
    }
    return storage;
}

std::vector<int64_t> MakeOutShape(const std::vector<int64_t>& shape, const std::vector<int64_t>& perm)
{
    std::vector<int64_t> out(perm.size(), 1);
    for (size_t axisIndex = 0; axisIndex < perm.size(); ++axisIndex) {
        out[axisIndex] = shape[static_cast<size_t>(perm[axisIndex])];
    }
    return out;
}

gert::TilingContextPara MakePara(const gatherut::GatherCase& testCase, optiling::TransposeCompilerInfo& compileInfo,
                                 std::vector<int64_t>& permStorage)
{
    permStorage = testCase.perm;
    const auto outShape = MakeOutShape(testCase.shape, testCase.perm);
    const std::vector<int64_t> permShape{static_cast<int64_t>(testCase.perm.size())};
    gert::TilingContextPara::TensorDescription x(MakeStorageShape(testCase.shape), testCase.dtype, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription permDesc(MakeStorageShape(permShape), ge::DT_INT64, ge::FORMAT_ND, true,
                                                        permStorage.data());
    gert::TilingContextPara::TensorDescription y(MakeStorageShape(outShape), testCase.dtype, ge::FORMAT_ND);
    return gert::TilingContextPara("Transpose", {x, permDesc}, {y}, &compileInfo);
}

struct RunResult {
    bool supported = false;
    TilingStatus status = TilingStatus::FAILURE;
    Transpose::TransposeGatherTilingData tilingData{};
    optiling::TransposeGather::GatherPlatformParams params{};
    optiling::TransposeGather::CandidateMetrics metrics{};
    std::vector<std::string> modelFailures;
};

RunResult RunCase(const gatherut::GatherCase& testCase, const BoardConfig& boardConfig, bool forceExactBankMode = false)
{
    RunResult execResult;
    auto compileInfo = MakeCompilerInfo(boardConfig.coreNum, boardConfig.ubSize);
    std::vector<int64_t> permStorage;
    auto para = MakePara(testCase, compileInfo, permStorage);
    auto bundle = BuildTilingContext(para);
    ApplyPlatformConfig(bundle.context->GetPlatformInfo(), boardConfig);
    auto shapeInfo = MakeShape(testCase.shape, testCase.perm, testCase.eleLen);
    auto platformInfo = MakePlatformInfo();
    platformInfo.coreNum = boardConfig.coreNum;
    platformInfo.ubSize = boardConfig.ubSize;
    platformInfo.cacheLineSize = boardConfig.cacheLine;
    platformInfo.ubBlockSize = boardConfig.ubBlock;
    platformInfo.vRegSize = boardConfig.vectorRegBytes;
    platformInfo.npuArch = static_cast<NpuArch>(boardConfig.npuArch);
    platformInfo.isSupportSimt = boardConfig.isSupportSimt;
    optiling::TransposeGatherStrategy strategy(bundle.context, platformInfo, MakeOpParam(shapeInfo));
    execResult.supported = strategy.IsSupport();
    if (!execResult.supported) {
        execResult.status = TilingStatus::FALLBACK;
        return execResult;
    }
    strategy.exactBankMode_ = forceExactBankMode;
    execResult.status = strategy.Execute();
    execResult.params = TestPeer::GetResolvedPlatformParams(strategy);
    if (execResult.status != TilingStatus::SUCCESS) {
        return execResult;
    }
    const auto* data = GetTilingData<Transpose::TransposeGatherTilingData>(bundle.context);
    if (data == nullptr) {
        return execResult;
    }
    execResult.tilingData = *data;
    execResult.metrics = TestPeer::GetLastMetrics(strategy);
    gatherut::GatherPlatform modelPlatform;
    modelPlatform.coreNum = execResult.params.coreNum;
    modelPlatform.ubSize = execResult.params.ubSize;
    modelPlatform.ubBlock = execResult.params.ubBlockSize;
    modelPlatform.vectorRegBytes = execResult.params.vectorRegBytes;
    modelPlatform.subbankPeriod = execResult.params.ubSubbankPeriod;
    modelPlatform.subbankStride = execResult.params.ubSubbankStrideBytes;
    gatherut::GatherModel model(*data, testCase, modelPlatform);
    gatherut::GatherCoverage coverage;
    model.Run(coverage);
    execResult.modelFailures = model.Failures();
    return execResult;
}

void ExpectModelOk(const RunResult& runResult, const std::string& id)
{
    ASSERT_EQ(runResult.status, TilingStatus::SUCCESS) << id;
    for (const auto& failure : runResult.modelFailures) {
        ADD_FAILURE() << failure;
    }
}

std::vector<gatherut::GatherCase> BuildAllCases()
{
    using gatherut::GatherCase;
    // 排序键：eleLen 升序 -> shape 维度数升序 -> 总元素数升序 -> shape 字典序升序 -> perm 字典序升序。
    // 通用回归用例按该顺序连续编号 case001~case066；特殊用途用例使用语义化名称，按同一排序键混排且不占通用编号。
    return {
        {"case001", ge::DT_BOOL, 1, {772, 2500}, {1, 0}},
        {"case002", ge::DT_BOOL, 1, {84, 26100}, {1, 0}},
        {"case003", ge::DT_INT8, 1, {592, 15803}, {1, 0}},
        {"case004", ge::DT_BOOL, 1, {3386, 3921}, {1, 0}},
        {"case005", ge::DT_BOOL, 1, {3306, 5325}, {1, 0}},
        {"case006", ge::DT_BOOL, 1, {4221, 5739}, {1, 0}},
        {"case007", ge::DT_BOOL, 1, {111470, 331}, {1, 0}},
        {"case008", ge::DT_BOOL, 1, {18814, 3926}, {1, 0}},
        {"case009", ge::DT_BOOL, 1, {16, 6, 11526}, {2, 1, 0}},
        {"factor_recovery", ge::DT_BOOL, 1, {1104, 15, 233}, {0, 2, 1}},
        {"case010", ge::DT_BOOL, 1, {3236, 29, 44}, {2, 1, 0}},
        {"case011", ge::DT_BOOL, 1, {213, 241, 191}, {0, 2, 1}},
        {"platform_override", ge::DT_BOOL, 1, {38566, 20, 56}, {2, 1, 0}},
        {"case012", ge::DT_BOOL, 1, {2, 3868, 6371}, {2, 1, 0}},
        {"case013", ge::DT_BOOL, 1, {410, 405, 380}, {2, 1, 0}},
        {"case014", ge::DT_BOOL, 1, {15, 2, 2, 17895}, {3, 2, 1, 0}},
        {"wave_balance_precision", ge::DT_BOOL, 1, {32, 49, 48, 31}, {3, 0, 2, 1}},
        {"case015", ge::DT_BOOL, 1, {7, 3285, 3, 1287}, {3, 1, 0, 2}},
        {"case016", ge::DT_INT8, 1, {25, 842, 1132, 6}, {3, 2, 1, 0}},
        {"case017", ge::DT_BOOL, 1, {287, 3, 37, 4, 4}, {3, 1, 4, 2, 0}},
        {"case018", ge::DT_UINT8, 1, {4255, 3, 3, 3, 192}, {3, 1, 0, 4, 2}},
        {"case019", ge::DT_UINT8, 1, {2, 2, 11112, 2, 693}, {4, 0, 3, 2, 1}},
        {"admission_guard", ge::DT_BOOL, 1, {36, 40, 53, 36, 39}, {4, 2, 1, 0, 3}},
        {"ub_size_scaling", ge::DT_INT8, 1, {3, 3896, 2, 2, 2, 2, 1782}, {3, 2, 6, 0, 5, 4, 1}},
        {"case020", ge::DT_BOOL, 1, {4681, 2, 2, 2, 2, 84, 2, 2}, {7, 3, 6, 1, 5, 0, 2, 4}},
        {"case021", ge::DT_BOOL, 1, {12, 9, 11, 10, 10, 10, 12, 11}, {2, 4, 1, 7, 6, 3, 5, 0}},
        {"merge_axis_merged_fp16", ge::DT_FLOAT16, 2, {667, 31}, {1, 0}},
        {"case022", ge::DT_FLOAT16, 2, {5493, 368}, {1, 0}},
        {"case023", ge::DT_FLOAT16, 2, {1586, 1369}, {1, 0}},
        {"case024", ge::DT_FLOAT16, 2, {1442, 1512}, {1, 0}},
        {"case025", ge::DT_FLOAT16, 2, {19389, 1485}, {1, 0}},
        {"case026", ge::DT_FLOAT16, 2, {15911, 2353}, {1, 0}},
        {"case027", ge::DT_FLOAT16, 2, {4506, 12288}, {1, 0}},
        {"case028", ge::DT_FLOAT16, 2, {13463, 6714}, {1, 0}},
        {"case029", ge::DT_FLOAT16, 2, {10, 11520992}, {1, 0}},
        {"merge_axis_orig_fp16", ge::DT_FLOAT16, 2, {23, 29, 31}, {2, 0, 1}},
        {"case030", ge::DT_FLOAT16, 2, {10, 13, 9301}, {2, 1, 0}},
        {"case031", ge::DT_FLOAT16, 2, {20, 29, 9434}, {2, 1, 0}},
        {"case032", ge::DT_FLOAT16, 2, {3, 1616180, 4}, {2, 1, 0}},
        {"case033", ge::DT_FLOAT16, 2, {82, 80, 5538}, {0, 2, 1}},
        {"case034", ge::DT_INT16, 2, {423, 7, 1128, 7}, {2, 1, 3, 0}},
        {"case035", ge::DT_FLOAT16, 2, {1375, 11, 1232, 2}, {2, 1, 3, 0}},
        {"case036", ge::DT_FLOAT16, 2, {12, 34, 58, 1577}, {3, 0, 2, 1}},
        {"case037", ge::DT_FLOAT16, 2, {51, 50, 2544, 48}, {2, 0, 3, 1}},
        {"case038", ge::DT_FLOAT16, 2, {591, 2, 2, 7745, 2, 2}, {0, 2, 5, 3, 1, 4}},
        {"case039", ge::DT_FLOAT16, 2, {15, 15, 154, 15, 11, 14}, {2, 1, 4, 0, 5, 3}},
        {"case040", ge::DT_INT16, 2, {8, 9, 99, 11, 11, 100}, {4, 1, 0, 3, 5, 2}},
        {"case041", ge::DT_FLOAT16, 2, {11, 10, 11, 8, 9, 10, 9}, {6, 4, 2, 1, 3, 0, 5}},
        {"case042", ge::DT_FLOAT16, 2, {2, 2, 2, 2, 5990, 2, 101}, {6, 2, 4, 1, 3, 5, 0}},
        {"case043", ge::DT_UINT32, 4, {15017, 13453}, {1, 0}},
        {"case044", ge::DT_FLOAT, 4, {128, 25, 16}, {0, 2, 1}},
        {"case045", ge::DT_FLOAT, 4, {86, 80, 69}, {2, 1, 0}},
        {"case046", ge::DT_FLOAT, 4, {7000, 50, 4}, {0, 2, 1}},
        {"case047", ge::DT_FLOAT, 4, {12544, 2, 96}, {0, 2, 1}},
        {"case048", ge::DT_FLOAT, 4, {2400, 128, 8}, {0, 2, 1}},
        {"case049", ge::DT_FLOAT, 4, {285, 3, 2948}, {2, 1, 0}},
        {"case050", ge::DT_FLOAT, 4, {50176, 2, 48}, {0, 2, 1}},
        {"case051", ge::DT_FLOAT, 4, {4608, 12, 115}, {0, 2, 1}},
        {"case052", ge::DT_FLOAT, 4, {1500, 64, 128}, {0, 2, 1}},
        {"case053", ge::DT_FLOAT, 4, {1504, 64, 128}, {0, 2, 1}},
        {"case054", ge::DT_FLOAT, 4, {8, 348, 6784}, {2, 1, 0}},
        {"case055", ge::DT_FLOAT, 4, {1024, 300, 128}, {0, 2, 1}},
        {"case056", ge::DT_FLOAT, 4, {1024, 256, 300}, {0, 2, 1}},
        {"case057", ge::DT_FLOAT, 4, {7000, 128, 100}, {0, 2, 1}},
        {"case058", ge::DT_FLOAT, 4, {2400, 300, 128}, {0, 2, 1}},
        {"case059", ge::DT_FLOAT, 4, {2400, 256, 300}, {0, 2, 1}},
        {"bank_topology", ge::DT_UINT32, 4, {115, 107, 127, 120}, {1, 3, 0, 2}},
        {"case060", ge::DT_FLOAT, 4, {4, 4, 2, 14536, 2, 4}, {5, 4, 3, 0, 2, 1}},
        {"single_path_float", ge::DT_FLOAT, 4, {2, 2, 2, 334, 2, 5074}, {5, 3, 1, 4, 2, 0}},
        {"cap4_quotient_split", ge::DT_FLOAT, 4, {3, 4, 15, 2, 4, 29376, 3}, {6, 5, 0, 2, 4, 1, 3}},
        {"case061", ge::DT_INT64, 8, {553, 3417}, {1, 0}},
        {"case062", ge::DT_INT64, 8, {5673, 4998}, {1, 0}},
        {"case063", ge::DT_INT64, 8, {2084, 15930}, {1, 0}},
        {"case064", ge::DT_INT64, 8, {142, 6, 86, 491}, {3, 1, 0, 2}},
        {"case065", ge::DT_INT64, 8, {5, 71140, 8, 2, 2}, {4, 1, 3, 2, 0}},
        {"case066", ge::DT_UINT64, 8, {8, 30, 2, 2, 12070, 2}, {5, 1, 3, 0, 4, 2}},
        {"single_path_int64", ge::DT_INT64, 8, {2, 2, 272, 2, 2, 726, 2}, {5, 2, 6, 3, 0, 4, 1}},
    };
}

const gatherut::GatherCase* FindCase(const std::vector<gatherut::GatherCase>& cases, const std::string& id)
{
    for (const auto& testCase : cases) {
        if (testCase.id == id) {
            return &testCase;
        }
    }
    return nullptr;
}

int64_t TotalBlocksOf(const Transpose::TransposeGatherTilingData& tilingData)
{
    int64_t blocks = 1;
    for (int8_t axisIndex = 0; axisIndex < tilingData.blkAxesCnt; ++axisIndex) {
        blocks *= tilingData.blkAxes[axisIndex];
    }
    return blocks;
}

int64_t TotalBlocksOf(const RunResult& runResult) { return TotalBlocksOf(runResult.tilingData); }

int64_t TileElemsOf(const RunResult& runResult)
{
    int64_t elems = 1;
    for (int8_t axisIndex = 0; axisIndex < runResult.tilingData.ubAxesCnt; ++axisIndex) {
        elems *= runResult.tilingData.inUbAxes[axisIndex];
    }
    return elems;
}

bool ExpectUint16BurstLoops(const Transpose::TransposeGatherTilingData& tilingData, int64_t eleLen,
                            const optiling::TransposeGather::GatherPlatformParams& params, const std::string& id)
{
    const int64_t idxBytes = std::clamp<int64_t>(eleLen, optiling::TransposeGather::GATHER_INDEX_MIN_BYTES,
                                                 optiling::TransposeGather::GATHER_INDEX_MAX_BYTES);
    const int64_t vlData = std::max<int64_t>(1, params.VregDataElems(eleLen));
    const int64_t vlIdx = std::max<int64_t>(1, params.VregIndexElems(idxBytes));
    const int64_t maxBurst = optiling::TransposeGather::GATHER_MAX_DATACOPY_BLOCK_COUNT;
    bool ok = true;
    const bool hasInTail = (tilingData.blkInUbCutPos != -1) && (tilingData.inTailFactor != 0);
    const bool hasOutTail = (tilingData.blkOutUbCutPos != -1) && (tilingData.outTailFactor != 0);
    for (int64_t phase = optiling::TransposeGather::GATHER_PHASE_MAIN;
         phase < optiling::TransposeGather::GATHER_PHASE_COUNT; ++phase) {
        const bool phaseInTail = (phase & optiling::TransposeGather::GATHER_PHASE_BIT_IN_TAIL) != 0;
        const bool phaseOutTail = (phase & optiling::TransposeGather::GATHER_PHASE_BIT_OUT_TAIL) != 0;
        const bool reachable = (phase == optiling::TransposeGather::GATHER_PHASE_MAIN) ||
                               (phaseInTail && !phaseOutTail && hasInTail) ||
                               (!phaseInTail && phaseOutTail && hasOutTail) ||
                               (phaseInTail && phaseOutTail && hasInTail && hasOutTail);
        if (!reachable) {
            continue;
        }
        int64_t outAxes[Transpose::TP_GATHER_UB_MAX_DIM_NUM] = {1, 1, 1, 1, 1, 1};
        for (int8_t pos = 0; pos < tilingData.ubAxesCnt; ++pos) {
            outAxes[pos] = tilingData.outUbAxes[pos];
        }
        if (phaseInTail) {
            outAxes[tilingData.outUbInCutPos] = tilingData.inTailFactor;
        }
        if (phaseOutTail) {
            outAxes[tilingData.outUbOutCutPos] = tilingData.outTailFactor;
        }
        int64_t outRun = 1;
        bool outRunOverflow = false;
        for (int8_t pos = tilingData.outUbOutCutPos; pos < tilingData.ubAxesCnt; ++pos) {
            const int64_t extent = outAxes[pos];
            if (extent <= 0) {
                outRun = 0;
                break;
            }
            int64_t nextOutRun = 0;
            if (__builtin_mul_overflow(outRun, extent, &nextOutRun)) {
                outRunOverflow = true;
                break;
            }
            outRun = nextOutRun;
        }
        for (int8_t pos = 0;
             pos < tilingData.outUbOutCutPos && pos < optiling::TransposeGather::GATHER_MAX_COPY_LOOP_LEVELS; ++pos) {
            if (outAxes[pos] > maxBurst) {
                ADD_FAILURE() << id << " outUbAxis" << static_cast<int>(pos) << "=" << outAxes[pos] << " exceeds "
                              << maxBurst;
                ok = false;
            }
        }
        int64_t maxDataRun = 0;
        int64_t maxIdxRun = 0;
        const bool dataRunOverflow = __builtin_mul_overflow(vlData, maxBurst, &maxDataRun);
        const bool idxRunOverflow = __builtin_mul_overflow(vlIdx, maxBurst, &maxIdxRun);
        const bool dataBurstExceeded = outRunOverflow || outRun <= 0 || (!dataRunOverflow && outRun > maxDataRun);
        if (dataBurstExceeded) {
            ADD_FAILURE() << id << " phase " << phase << " data burst loop exceeds uint16: outRun=" << outRun;
            ok = false;
        }
        const bool idxBurstExceeded = outRunOverflow || outRun <= 0 || (!idxRunOverflow && outRun > maxIdxRun);
        if (idxBurstExceeded) {
            ADD_FAILURE() << id << " phase " << phase << " index burst loop exceeds uint16: outRun=" << outRun;
            ok = false;
        }
    }
    return ok;
}

struct LayoutExpectation {
    const char* id;
    int64_t minInRunBytes;
    int64_t maxInRows;
    int64_t minOutRun;
    double maxTailFrac;
    double maxVfAvgCore;
    int64_t minUsedCores;
};

struct OutputExpectation {
    const char* id;
    int64_t minOutRun;
    double maxOutSegAvg;
};

struct BalanceExpectation {
    const char* id;
    int64_t outRun;
    double maxInSegAvg;
    double maxOutSegAvg;
};

bool CheckSupportWithPlatform(const gert::TilingContextPara& para, const std::vector<int64_t>& shape,
                              const std::vector<int64_t>& perm, int64_t eleLen,
                              const optiling::TransposePlatformInfo& platform)
{
    ShapeInfo shapeInfo = MakeShape(shape, perm, eleLen);
    auto bundle = BuildTilingContext(para);
    ApplyPlatformConfig(bundle.context->GetPlatformInfo(), BoardConfig{});
    optiling::TransposeGatherStrategy strategy(bundle.context, platform, MakeOpParam(shapeInfo));
    const bool first = strategy.IsSupport();
    EXPECT_EQ(first, strategy.IsSupport());
    return first;
}

optiling::TransposeGather::DualSideTiling BuildDualWithTemporaryInputs()
{
    std::vector<uint64_t> axisSizes = {3, 5, 7, 11};
    std::vector<size_t> outAxisPerm = {3, 2, 1, 0};
    return optiling::TransposeGather::DualSideTiling(4, axisSizes.data(), outAxisPerm.data(), axisSizes.size(),
                                                     optiling::TransposeGather::DST_INVALID_ALIGN_AXIS, 3, 6);
}

} // namespace

class TransposeGatherStrategy : public ::testing::Test {
protected:
    static const std::vector<gatherut::GatherCase> allCases;
};

const std::vector<gatherut::GatherCase> TransposeGatherStrategy::allCases = BuildAllCases();

TEST_F(TransposeGatherStrategy, support_gate_and_purity)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    ShapeInfo shapeInfo = MakeShape({8192, 128}, {1, 0}, 4);
    auto bundle = BuildConfiguredContext(para);
    optiling::TransposeGatherStrategy strategy(bundle.context, MakePlatformInfo(), MakeOpParam(shapeInfo));
    EXPECT_TRUE(strategy.IsSupport());
    EXPECT_TRUE(strategy.IsSupport());

    auto relatedBundle = BuildConfiguredContext(para);
    optiling::TransposeGatherStrategy related(relatedBundle.context, MakePlatformInfo(), MakeOpParam(shapeInfo, true));
    EXPECT_FALSE(related.IsSupport());

    ShapeInfo notLast = MakeShape({128, 64}, {0, 1}, 4);
    auto notLastBundle = BuildConfiguredContext(para);
    optiling::TransposeGatherStrategy notLastStrategy(notLastBundle.context, MakePlatformInfo(), MakeOpParam(notLast));
    EXPECT_FALSE(notLastStrategy.IsSupport());

    ShapeInfo fourBitShape = MakeShape({128, 64}, {1, 0}, ge::kDataTypeSizeBitOffset + 4);
    auto b4Bundle = BuildConfiguredContext(para);
    optiling::TransposeGatherStrategy fourBitStrategy(b4Bundle.context, MakePlatformInfo(), MakeOpParam(fourBitShape));
    EXPECT_FALSE(fourBitStrategy.IsSupport());

    ShapeInfo badDtype = MakeShape({128, 64}, {1, 0}, 3);
    auto badDtypeBundle = BuildConfiguredContext(para);
    optiling::TransposeGatherStrategy badDtypeStrategy(badDtypeBundle.context, MakePlatformInfo(),
                                                       MakeOpParam(badDtype));
    EXPECT_FALSE(badDtypeStrategy.IsSupport());

    ShapeInfo rank1 = MakeShape({128}, {0}, 4);
    auto rank1Bundle = BuildConfiguredContext(para);
    optiling::TransposeGatherStrategy rank1Strategy(rank1Bundle.context, MakePlatformInfo(), MakeOpParam(rank1));
    EXPECT_FALSE(rank1Strategy.IsSupport());

    ShapeInfo rank9 = MakeShape({2, 2, 2, 2, 2, 2, 2, 2, 2}, {8, 0, 1, 2, 3, 4, 5, 6, 7}, 4);
    auto rank9Bundle = BuildConfiguredContext(para);
    optiling::TransposeGatherStrategy rank9Strategy(rank9Bundle.context, MakePlatformInfo(), MakeOpParam(rank9));
    EXPECT_FALSE(rank9Strategy.IsSupport());
}

TEST_F(TransposeGatherStrategy, platform_params_resolution)
{
    const auto& cases = allCases;
    const auto* platformOverride = FindCase(cases, "platform_override");
    ASSERT_NE(platformOverride, nullptr);
    BoardConfig boardConfig;
    auto execResult = RunCase(*platformOverride, boardConfig);
    ExpectModelOk(execResult, "platform_override_prod");
    EXPECT_EQ(execResult.params.coreNum, 56);
    EXPECT_EQ(execResult.params.ubSize, kUbSize);
    EXPECT_EQ(execResult.params.cacheLineSize, 256);
    EXPECT_EQ(execResult.params.ubBlockSize, 32);
    EXPECT_EQ(execResult.params.vectorRegBytes, 256);
    EXPECT_EQ(execResult.params.ubSubbankPeriod, 64);
    EXPECT_EQ(execResult.params.ubSubbankStrideBytes, 8);
    EXPECT_EQ(execResult.params.OutWriteLineBytes(), 512);

    // 平台参数由 TransposePlatformInfo 注入（coreNum/ubSize 变化生效）
    BoardConfig customConfig = boardConfig;
    customConfig.coreNum = 48;
    customConfig.ubSize = 200 * 1024;
    auto customRes = RunCase(*platformOverride, customConfig);
    ExpectModelOk(customRes, "platform_override_custom");
    EXPECT_EQ(customRes.params.coreNum, 48);
    EXPECT_EQ(customRes.params.ubSize, 200 * 1024);
    EXPECT_EQ(customRes.params.vectorRegBytes, 256);
}

TEST_F(TransposeGatherStrategy, platform_params_production_and_null_context)
{
    const auto& cases = allCases;
    const auto* platformOverride = FindCase(cases, "platform_override");
    ASSERT_NE(platformOverride, nullptr);
    auto compileInfo = MakeCompilerInfo(56, kUbSize);
    std::vector<int64_t> permStorage;
    auto para = MakePara(*platformOverride, compileInfo, permStorage);
    auto shapeInfo = MakeShape(platformOverride->shape, platformOverride->perm, platformOverride->eleLen);

    // 生产解析值来自 TransposePlatformInfo，subbank 周期固定、stride 按架构决定
    {
        auto bundle = BuildTilingContext(para);
        optiling::TransposeGatherStrategy strategy(bundle.context, MakePlatformInfo(), MakeOpParam(shapeInfo));
        EXPECT_TRUE(strategy.IsSupport());
        ASSERT_EQ(strategy.Execute(), TilingStatus::SUCCESS);
        const auto& resolved = TestPeer::GetResolvedPlatformParams(strategy);
        EXPECT_EQ(resolved.ubSubbankPeriod, optiling::TransposeGather::GATHER_UB_SUBBANK_PERIOD);
        EXPECT_EQ(resolved.ubSubbankPeriod, 64);
        EXPECT_EQ(resolved.ubSubbankStrideBytes, optiling::TransposeGather::GATHER_UB_SUBBANK_STRIDE_BYTES);
        EXPECT_EQ(resolved.ubSubbankStrideBytes, 8);
    }

    // context 为空：Execute 由基类返回 FAILURE
    {
        optiling::TransposeGatherStrategy strategy(nullptr, MakePlatformInfo(), MakeOpParam(shapeInfo));
        EXPECT_EQ(strategy.Execute(), TilingStatus::FAILURE);
    }
}

TEST_F(TransposeGatherStrategy, subbank_stride_by_arch)
{
    BoardConfig boardConfig;
    boardConfig.coreNum = 56;
    gatherut::GatherCase testCase{"subbank_arch", ge::DT_FLOAT, 4, {8192, 128}, {1, 0}};
    auto compileInfo = MakeCompilerInfo(boardConfig.coreNum, boardConfig.ubSize);
    std::vector<int64_t> permStorage;
    auto para = MakePara(testCase, compileInfo, permStorage);
    const ShapeInfo shapeInfo = MakeShape(testCase.shape, testCase.perm, testCase.eleLen);
    const std::vector<std::pair<int64_t, int64_t>> archExpectations = {
        {static_cast<int64_t>(Ops::Base::DAV_3510), 8},
        {static_cast<int64_t>(Ops::Base::DAV_5102), 8},
        {static_cast<int64_t>(Ops::Base::DAV_9201), 16},
        {static_cast<int64_t>(Ops::Base::DAV_9202), 16},
    };
    for (const auto& [arch, expectedStride] : archExpectations) {
        auto bundle = BuildConfiguredContext(para, boardConfig);
        auto platformInfo = MakePlatformInfo(arch);
        platformInfo.coreNum = boardConfig.coreNum;
        platformInfo.ubSize = boardConfig.ubSize;
        platformInfo.cacheLineSize = boardConfig.cacheLine;
        platformInfo.ubBlockSize = boardConfig.ubBlock;
        platformInfo.vRegSize = boardConfig.vectorRegBytes;
        optiling::TransposeGatherStrategy strategy(bundle.context, platformInfo, MakeOpParam(shapeInfo));
        const auto resolved = TestPeer::ResolvePlatformParams(strategy);
        EXPECT_EQ(resolved.ubSubbankPeriod, optiling::TransposeGather::GATHER_UB_SUBBANK_PERIOD) << arch;
        EXPECT_EQ(resolved.ubSubbankStrideBytes, expectedStride) << arch;
        EXPECT_EQ(resolved.BankPeriod(), optiling::TransposeGather::GATHER_UB_SUBBANK_PERIOD * expectedStride) << arch;
        ASSERT_TRUE(strategy.IsSupport()) << arch;
        ASSERT_EQ(strategy.Execute(), TilingStatus::SUCCESS) << arch;
        const auto& executed = TestPeer::GetResolvedPlatformParams(strategy);
        EXPECT_EQ(executed.ubSubbankStrideBytes, expectedStride) << arch;
    }
}

TEST_F(TransposeGatherStrategy, direct_execute_success_and_deterministic)
{
    gatherut::GatherCase testCase{"direct", ge::DT_FLOAT, 4, {8192, 128}, {1, 0}};
    BoardConfig boardConfig;
    auto firstResult = RunCase(testCase, boardConfig);
    ExpectModelOk(firstResult, "direct");
    const int64_t totalBlocks = TotalBlocksOf(firstResult.tilingData);
    EXPECT_EQ(firstResult.tilingData.blkFactor * firstResult.metrics.usedCores + firstResult.tilingData.blkTailFactor,
              totalBlocks);
    EXPECT_GT(firstResult.tilingData.dataTensorSize, 0U);
    EXPECT_GT(firstResult.tilingData.indexTensorSize, 0U);
    EXPECT_GT(firstResult.tilingData.outRowPitchElems, 0U);
    auto secondResult = RunCase(testCase, boardConfig);
    ASSERT_EQ(secondResult.status, TilingStatus::SUCCESS);
    EXPECT_EQ(firstResult.tilingData.dataTensorSize, secondResult.tilingData.dataTensorSize);
    EXPECT_EQ(firstResult.tilingData.indexTensorSize, secondResult.tilingData.indexTensorSize);
    EXPECT_EQ(firstResult.tilingData.inUbCutAxisFactor, secondResult.tilingData.inUbCutAxisFactor);
    EXPECT_EQ(firstResult.tilingData.outUbCutAxisFactor, secondResult.tilingData.outUbCutAxisFactor);
    EXPECT_EQ(firstResult.tilingData.blkFactor, secondResult.tilingData.blkFactor);
    EXPECT_EQ(firstResult.tilingData.blkTailFactor, secondResult.tilingData.blkTailFactor);
    EXPECT_EQ(firstResult.tilingData.outRowPitchElems, secondResult.tilingData.outRowPitchElems);
}

TEST_F(TransposeGatherStrategy, cap4_quotient_split_56_64)
{
    const auto& cases = allCases;
    const auto* cap4QuotientSplit = FindCase(cases, "cap4_quotient_split");
    ASSERT_NE(cap4QuotientSplit, nullptr);
    for (int64_t core : {56, 64}) {
        BoardConfig boardConfig;
        boardConfig.coreNum = core;
        auto runResult = RunCase(*cap4QuotientSplit, boardConfig);
        ExpectModelOk(runResult, "cap4_quotient_split_" + std::to_string(core));
        const auto& tilingData = runResult.tilingData;
        EXPECT_EQ(tilingData.ubAxesCnt, 5);
        EXPECT_EQ(runResult.metrics.cap, 4);
        EXPECT_EQ(tilingData.inUbCutAxisFactor, 164);
        EXPECT_EQ(tilingData.outUbCutAxisFactor, 4);
        EXPECT_EQ(tilingData.inUbAxes[0], 4);
        EXPECT_EQ(tilingData.inUbAxes[1], 4);
        EXPECT_EQ(tilingData.inUbAxes[2], 2);
        EXPECT_EQ(tilingData.inUbAxes[3], 164);
        EXPECT_EQ(tilingData.inUbAxes[4], 3);
        EXPECT_EQ(tilingData.outUbAxes[0], 3);
        EXPECT_EQ(tilingData.outUbAxes[1], 164);
        EXPECT_EQ(tilingData.outUbAxes[2], 4);
        EXPECT_EQ(tilingData.outUbAxes[3], 4);
        EXPECT_EQ(tilingData.outUbAxes[4], 2);
        int64_t outRun = 1;
        for (int8_t axisPos = tilingData.outUbOutCutPos; axisPos < tilingData.ubAxesCnt; ++axisPos) {
            outRun *= tilingData.outUbAxes[axisPos];
        }
        EXPECT_EQ(outRun, 32);
        int64_t blocks = 1;
        for (int8_t axisPos = 0; axisPos < tilingData.blkAxesCnt; ++axisPos) {
            blocks *= tilingData.blkAxes[axisPos];
        }
        EXPECT_EQ(blocks, 8100);
        EXPECT_EQ(runResult.metrics.usedCores, static_cast<int64_t>(core));
        EXPECT_EQ(tilingData.blkFactor * runResult.metrics.usedCores + tilingData.blkTailFactor, blocks);
        EXPECT_EQ(tilingData.blkTailFactor, core == 56 ? 36 : 36);
        EXPECT_EQ(tilingData.blkFactor, core == 56 ? 144 : 126);
        EXPECT_GT(tilingData.dataTensorSize, 60000U);
        EXPECT_EQ(tilingData.indexPhaseOffsetElems[0], 0U);
        EXPECT_EQ(tilingData.indexTensorSize % optiling::TransposeGather::GATHER_INDEX_SLOT_ALIGN_BYTES, 0U);
        EXPECT_GT(runResult.metrics.laneUtil, 0.49);
        EXPECT_LE(runResult.metrics.laneUtil, 0.51);
        // 单一路径 gather 需保持 VF burst 在合理上界内（多行打包关闭后的约束）
        EXPECT_LT(runResult.metrics.vfBurstAvgCore, 80000.0);
    }
}

TEST_F(TransposeGatherStrategy, admission_guard_and_factor_recovery)
{
    const auto& cases = allCases;
    const auto* admissionGuard = FindCase(cases, "admission_guard");
    const auto* factorRecovery = FindCase(cases, "factor_recovery");
    ASSERT_NE(admissionGuard, nullptr);
    ASSERT_NE(factorRecovery, nullptr);
    for (int64_t core : {56, 64}) {
        BoardConfig boardConfig;
        boardConfig.coreNum = core;
        auto admissionGuardResult = RunCase(*admissionGuard, boardConfig);
        ExpectModelOk(admissionGuardResult, "admission_guard_" + std::to_string(core));
        EXPECT_GE(admissionGuardResult.metrics.usedCores, core / 2);
        EXPECT_GE(admissionGuardResult.tilingData.inUbAxes[0] * admissionGuardResult.tilingData.inUbAxes[1] *
                      admissionGuardResult.tilingData.inUbAxes[2],
                  40000);

        auto factorRecoveryResult = RunCase(*factorRecovery, boardConfig);
        ExpectModelOk(factorRecoveryResult, "factor_recovery_" + std::to_string(core));
        EXPECT_GE(factorRecoveryResult.tilingData.inUbCutAxisFactor, 3);
        EXPECT_GT(factorRecoveryResult.tilingData.inRowPadElems, 0U);
        int64_t blocks = 1;
        for (int8_t axisPos = 0; axisPos < factorRecoveryResult.tilingData.blkAxesCnt; ++axisPos) {
            blocks *= factorRecoveryResult.tilingData.blkAxes[axisPos];
        }
        EXPECT_LE(blocks, 300);
        EXPECT_EQ(factorRecoveryResult.tilingData.blkFactor * factorRecoveryResult.metrics.usedCores +
                      factorRecoveryResult.tilingData.blkTailFactor,
                  blocks);
        EXPECT_GT(factorRecoveryResult.tilingData.outRowPitchElems, 0U);
        EXPECT_EQ(factorRecoveryResult.tilingData.outRowPitchElems % (kUbBlockSize / 1), 0U);
    }
}

TEST_F(TransposeGatherStrategy, v2_layout_regression_assertions)
{
    const auto& cases = allCases;
    const LayoutExpectation expects[] = {
        {"case007", 64, 512, 352, 0.35, 6000.0, 48},          {"case006", 64, 512, 256, 0.15, 4000.0, 48},
        {"case015", 64, 840, 252, 0.18, 15000.0, 48},         {"case062", 256, 128, 64, 0.05, 9000.0, 48},
        {"case064", 256, 256, 128, 0.15, 13000.0, 48},        {"case011", 128, 256, 128, 0.01, 2500.0, 48},
        {"case009", 112, 128, 1024, 0.05, 300.0, 48},         {"cap4_quotient_split", 512, 64, 32, 0.01, 80000.0, 48},
        {"admission_guard", 512, 64, 512, 0.01, 20000.0, 48}, {"case024", 128, 384, 121, 0.35, 500.0, 48},
        {"case023", 128, 320, 122, 0.35, 500.0, 48},          {"case020", 64, 512, 256, 0.05, 4000.0, 48},
        {"case057", 256, 128, 128, 0.01, 30000.0, 48},        {"case027", 128, 384, 128, 0.10, 9000.0, 48},
        {"case056", 128, 256, 128, 0.01, 25000.0, 48},        {"case059", 128, 256, 128, 0.01, 60000.0, 48},
        {"case039", 128, 256, 512, 0.60, 15000.0, 48},        {"factor_recovery", 200, 160, 1024, 0.05, 1000.0, 48},
    };
    // 大索引/多行场景仍须保持单一路径准入与模型正确（小工作量场景归入小工作量 fallback）
    const char* singlePathCaseIds[] = {"single_path_float", "single_path_int64"};
    BoardConfig boardConfig;
    boardConfig.coreNum = 56;
    for (const char* id : singlePathCaseIds) {
        const auto* testCase = FindCase(cases, id);
        ASSERT_NE(testCase, nullptr) << id;
        auto runResult = RunCase(*testCase, boardConfig);
        ExpectModelOk(runResult, std::string(id) + "_single_path");
        EXPECT_GE(runResult.metrics.inSegAvg, 1.0) << id;
        EXPECT_GT(runResult.metrics.vfBurstAvg, 0.0) << id;
    }
    for (const auto& expectation : expects) {
        const auto* testCase = FindCase(cases, expectation.id);
        ASSERT_NE(testCase, nullptr) << expectation.id;
        auto runResult = RunCase(*testCase, boardConfig);
        ExpectModelOk(runResult, expectation.id);
        EXPECT_GE(runResult.metrics.inRunBytes, expectation.minInRunBytes) << expectation.id;
        EXPECT_LE(runResult.metrics.inRows, expectation.maxInRows) << expectation.id;
        EXPECT_GE(runResult.metrics.outRun, expectation.minOutRun) << expectation.id;
        EXPECT_LE(runResult.metrics.tailBlockFrac, expectation.maxTailFrac) << expectation.id;
        EXPECT_LE(runResult.metrics.vfBurstAvgCore, expectation.maxVfAvgCore) << expectation.id;
        EXPECT_GE(runResult.metrics.usedCores, expectation.minUsedCores) << expectation.id;
        EXPECT_GE(runResult.metrics.inSegAvg, 1.0) << expectation.id;
        EXPECT_GT(runResult.metrics.vfBurstAvg, 0.0) << expectation.id;
    }
}

TEST_F(TransposeGatherStrategy, v3_precision_and_output_segment_regressions)
{
    const auto& cases = allCases;
    BoardConfig boardConfig;
    boardConfig.coreNum = 56;
    const char* precisionIds[] = {"wave_balance_precision", "case032", "case014", "case038", "case030", "case066"};
    for (const char* id : precisionIds) {
        const auto* testCase = FindCase(cases, id);
        ASSERT_NE(testCase, nullptr) << id;
        auto runResult = RunCase(*testCase, boardConfig);
        ExpectModelOk(runResult, id);
        const bool hasInTail = (runResult.tilingData.blkInUbCutPos != -1) && (runResult.tilingData.inTailFactor > 0U);
        const bool hasOutTail = (runResult.tilingData.blkOutUbCutPos != -1) &&
                                (runResult.tilingData.outTailFactor > 0U);
        const int64_t idxBytes = std::clamp<int64_t>(testCase->eleLen, 2, 4);
        EXPECT_EQ(runResult.tilingData.indexPhaseOffsetElems[0], 0U) << id;
        EXPECT_EQ(runResult.tilingData.indexTensorSize % optiling::TransposeGather::GATHER_INDEX_SLOT_ALIGN_BYTES, 0U)
            << id;
        if (hasInTail) {
            EXPECT_GT(runResult.tilingData.indexPhaseOffsetElems[1], 0U) << id;
            EXPECT_EQ((runResult.tilingData.indexPhaseOffsetElems[1] * idxBytes) %
                          optiling::TransposeGather::GATHER_INDEX_SLOT_ALIGN_BYTES,
                      0U)
                << id;
        } else {
            EXPECT_EQ(runResult.tilingData.indexPhaseOffsetElems[1], 0U) << id;
        }
        if (hasOutTail) {
            EXPECT_GT(runResult.tilingData.indexPhaseOffsetElems[2], 0U) << id;
            EXPECT_EQ((runResult.tilingData.indexPhaseOffsetElems[2] * idxBytes) %
                          optiling::TransposeGather::GATHER_INDEX_SLOT_ALIGN_BYTES,
                      0U)
                << id;
        } else {
            EXPECT_EQ(runResult.tilingData.indexPhaseOffsetElems[2], 0U) << id;
        }
        if (hasInTail && hasOutTail) {
            EXPECT_GT(runResult.tilingData.indexPhaseOffsetElems[3], 0U) << id;
            EXPECT_EQ((runResult.tilingData.indexPhaseOffsetElems[3] * idxBytes) %
                          optiling::TransposeGather::GATHER_INDEX_SLOT_ALIGN_BYTES,
                      0U)
                << id;
        } else {
            EXPECT_EQ(runResult.tilingData.indexPhaseOffsetElems[3], 0U) << id;
        }
    }
    const OutputExpectation outExpects[] = {
        {"platform_override", 128, 290.0},
        {"case006", 256, 200.0},
        {"case007", 352, 140.0},
        {"case062", 64, 105.0},
        {"case063", 64, 95.0},
        {"case020", 256, 175.0},
        {"case022", 128, 150.0},
        {"case024", 121, 115.0},
        {"case027", 128, 200.0},
    };
    for (const auto& expectation : outExpects) {
        const auto* testCase = FindCase(cases, expectation.id);
        ASSERT_NE(testCase, nullptr) << expectation.id;
        auto runResult = RunCase(*testCase, boardConfig);
        ExpectModelOk(runResult, expectation.id);
        EXPECT_GE(runResult.metrics.outRun, expectation.minOutRun) << expectation.id;
        EXPECT_LE(runResult.metrics.outSegAvg, expectation.maxOutSegAvg) << expectation.id;
    }
}

TEST_F(TransposeGatherStrategy, v4_balanced_segment_cost_assertions)
{
    const auto& cases = allCases;
    BoardConfig boardConfig;
    boardConfig.coreNum = 56;
    const BalanceExpectation expects[] = {
        {"case006", 256, 260.0, 250.0}, {"case015", 252, 260.0, 220.0},           {"case020", 256, 260.0, 175.0},
        {"case019", 256, 260.0, 240.0}, {"platform_override", 128, 520.0, 290.0}, {"case007", 352, 520.0, 120.0},
        {"case062", 128, 135.0, 110.0}, {"case063", 128, 135.0, 100.0},           {"case022", 128, 200.0, 100.0},
        {"case027", 256, 260.0, 200.0}, {"case024", 121, 250.0, 125.0},           {"case023", 122, 130.0, 235.0},
    };
    for (const auto& expectation : expects) {
        const auto* testCase = FindCase(cases, expectation.id);
        ASSERT_NE(testCase, nullptr) << expectation.id;
        auto runResult = RunCase(*testCase, boardConfig);
        ExpectModelOk(runResult, expectation.id);
        EXPECT_EQ(runResult.metrics.outRun, expectation.outRun) << expectation.id;
        EXPECT_LE(runResult.metrics.inSegAvg, expectation.maxInSegAvg) << expectation.id;
        EXPECT_LE(runResult.metrics.outSegAvg, expectation.maxOutSegAvg) << expectation.id;
    }
}

TEST_F(TransposeGatherStrategy, key_and_regression_cases_model_valid)
{
    const auto& cases = allCases;
    BoardConfig boardConfig;
    boardConfig.coreNum = 56;
    int checked = 0;
    int rejected = 0;
    for (const auto& testCase : cases) {
        auto runResult = RunCase(testCase, boardConfig);
        if (!runResult.supported) {
            EXPECT_EQ(runResult.status, TilingStatus::FALLBACK) << testCase.id;
            int64_t workBytes = testCase.eleLen;
            for (auto axisSize : testCase.shape) {
                workBytes *= axisSize;
            }
            EXPECT_LT(workBytes, optiling::TransposeGather::GATHER_MIN_GATHER_WORK_BYTES) << testCase.id;
            ++rejected;
            continue;
        }
        ExpectModelOk(runResult, testCase.id);
        EXPECT_GE(runResult.metrics.usedCores, 1) << testCase.id;
        const int64_t blocks = TotalBlocksOf(runResult.tilingData);
        EXPECT_EQ(runResult.tilingData.blkFactor * runResult.metrics.usedCores + runResult.tilingData.blkTailFactor,
                  blocks)
            << testCase.id;
        EXPECT_LE(static_cast<uint64_t>(optiling::TransposeGather::GATHER_DATA_SLOT_COUNT) *
                          runResult.tilingData.dataTensorSize +
                      runResult.tilingData.indexTensorSize,
                  static_cast<uint64_t>(kUbSize))
            << testCase.id;
        EXPECT_EQ(runResult.tilingData.indexPhaseOffsetElems[0], 0U) << testCase.id;
        EXPECT_EQ(runResult.tilingData.indexTensorSize % optiling::TransposeGather::GATHER_INDEX_SLOT_ALIGN_BYTES, 0U)
            << testCase.id;
        ++checked;
    }
    EXPECT_EQ(checked + rejected, static_cast<int>(cases.size()));
    EXPECT_EQ(rejected, 4);
}

TEST_F(TransposeGatherStrategy, unified_pregen_phase_slot_layout_and_tail_coverage)
{
    const auto& cases = allCases;
    BoardConfig boardConfig;
    boardConfig.coreNum = 56;
    bool sawNoTail = false;
    bool sawInTailOnly = false;
    bool sawOutTailOnly = false;
    bool sawBothTail = false;
    int checked = 0;
    for (const auto& testCase : cases) {
        auto runResult = RunCase(testCase, boardConfig);
        if (!runResult.supported) {
            continue;
        }
        ExpectModelOk(runResult, testCase.id);
        const int64_t idxBytes = std::clamp<int64_t>(testCase.eleLen, 2, 4);
        const bool hasInTail = (runResult.tilingData.blkInUbCutPos != -1) && (runResult.tilingData.inTailFactor > 0U);
        const bool hasOutTail = (runResult.tilingData.blkOutUbCutPos != -1) &&
                                (runResult.tilingData.outTailFactor > 0U);
        if (hasInTail && hasOutTail) {
            sawBothTail = true;
        } else if (hasInTail) {
            sawInTailOnly = true;
        } else if (hasOutTail) {
            sawOutTailOnly = true;
        } else {
            sawNoTail = true;
        }
        const bool reachable[4] = {true, hasInTail, hasOutTail, hasInTail && hasOutTail};
        int64_t prevEndBytes = 0;
        for (int phase = 0; phase < 4; ++phase) {
            const uint32_t offsetElems = runResult.tilingData.indexPhaseOffsetElems[phase];
            if (!reachable[phase]) {
                EXPECT_EQ(offsetElems, 0U) << testCase.id << " phase=" << phase;
                continue;
            }
            const int64_t offsetBytes = static_cast<int64_t>(offsetElems) * idxBytes;
            EXPECT_EQ(offsetBytes % optiling::TransposeGather::GATHER_INDEX_SLOT_ALIGN_BYTES, 0)
                << testCase.id << " phase=" << phase;
            EXPECT_GE(offsetBytes, prevEndBytes) << testCase.id << " phase=" << phase;
            if (phase == 0) {
                EXPECT_EQ(offsetBytes, 0) << testCase.id;
            }
            prevEndBytes = offsetBytes;
        }
        EXPECT_EQ(runResult.tilingData.indexTensorSize % optiling::TransposeGather::GATHER_INDEX_SLOT_ALIGN_BYTES, 0U)
            << testCase.id;
        ++checked;
    }
    EXPECT_GT(checked, 50);
    EXPECT_TRUE(sawNoTail);
    EXPECT_TRUE(sawInTailOnly);
    EXPECT_TRUE(sawOutTailOnly);
    EXPECT_TRUE(sawBothTail);
}

TEST_F(TransposeGatherStrategy, v15_slow_split_layout_regressions)
{
    const auto& cases = allCases;
    struct SlowExpectation {
        const char* id;
        int64_t inFactor;
        int64_t outFactor;
        int64_t outRun;
        int64_t blocks;
        int64_t tileBytes;
        double maxInSegAvg;
        double maxOutSegAvg;
        double maxTailFrac;
        int64_t maxBankHits;
        int64_t maxPhases;
        int64_t maxDataBytes;
    };
    const SlowExpectation expects[] = {
        {"platform_override", 5, 128, 128, 1208, 35840, 128.0, 281.0, 0.01, 2, 2, 42304},
        {"case007", 111, 352, 352, 951, 39072, 352.0, 111.0, 0.34, 3, 4, 42304},
        {"case036", 100, 7, 238, 1728, 47600, 220.0, 99.0, 0.17, 4, 4, 50784},
        {"case061", 84, 64, 64, 369, 43008, 62.0, 84.0, 0.14, 4, 4, 56416},
        {"case024", 108, 121, 121, 168, 26136, 121.0, 109.0, 0.09, 2, 2, 50784},
        {"case062", 60, 128, 128, 3780, 61440, 127.0, 60.0, 0.04, 4, 4, 62080},
        {"case003", 189, 256, 256, 252, 48384, 198.0, 189.0, 0.35, 3, 4, 63104},
    };
    BoardConfig boardConfig;
    boardConfig.coreNum = 56;
    for (const auto& expectation : expects) {
        const auto* testCase = FindCase(cases, expectation.id);
        ASSERT_NE(testCase, nullptr) << expectation.id;
        auto runResult = RunCase(*testCase, boardConfig);
        ExpectModelOk(runResult, expectation.id);
        EXPECT_EQ(runResult.metrics.inFactor, expectation.inFactor) << expectation.id;
        EXPECT_EQ(runResult.metrics.outFactor, expectation.outFactor) << expectation.id;
        EXPECT_EQ(runResult.metrics.outRun, expectation.outRun) << expectation.id;
        EXPECT_EQ(TotalBlocksOf(runResult), expectation.blocks) << expectation.id;
        EXPECT_EQ(runResult.metrics.tileBytes, static_cast<uint64_t>(expectation.tileBytes)) << expectation.id;
        EXPECT_LE(runResult.metrics.inSegAvg, expectation.maxInSegAvg) << expectation.id;
        EXPECT_LE(runResult.metrics.outSegAvg, expectation.maxOutSegAvg) << expectation.id;
        EXPECT_LE(runResult.metrics.tailBlockFrac, expectation.maxTailFrac) << expectation.id;
        EXPECT_LE(runResult.metrics.bankMaxHits, expectation.maxBankHits) << expectation.id;
        EXPECT_LE(runResult.metrics.phaseCount, expectation.maxPhases) << expectation.id;
        EXPECT_LE(runResult.tilingData.dataTensorSize, static_cast<uint32_t>(expectation.maxDataBytes))
            << expectation.id;
        auto repeat = RunCase(*testCase, boardConfig);
        ExpectModelOk(repeat, std::string(expectation.id) + "_repeat");
        EXPECT_EQ(runResult.tilingData.inUbCutAxisFactor, repeat.tilingData.inUbCutAxisFactor) << expectation.id;
        EXPECT_EQ(runResult.tilingData.outUbCutAxisFactor, repeat.tilingData.outUbCutAxisFactor) << expectation.id;
        EXPECT_EQ(runResult.tilingData.blkFactor, repeat.tilingData.blkFactor) << expectation.id;
        EXPECT_EQ(runResult.tilingData.blkTailFactor, repeat.tilingData.blkTailFactor) << expectation.id;
        EXPECT_EQ(runResult.metrics.rankScore, repeat.metrics.rankScore) << expectation.id;
    }
    for (int64_t core : {64, 32}) {
        BoardConfig scaleCfg;
        scaleCfg.coreNum = core;
        for (const auto& expectation : expects) {
            const auto* testCase = FindCase(cases, expectation.id);
            ASSERT_NE(testCase, nullptr) << expectation.id;
            auto runResult = RunCase(*testCase, scaleCfg);
            ExpectModelOk(runResult, std::string(expectation.id) + "_core" + std::to_string(core));
            EXPECT_GT(runResult.tilingData.dataTensorSize, 0U) << expectation.id;
            EXPECT_GE(runResult.metrics.usedCores, 1) << expectation.id;
            EXPECT_LE(runResult.metrics.usedCores, core) << expectation.id;
        }
    }
}

TEST_F(TransposeGatherStrategy, v16_regression_guard_fallbacks_and_key_layouts)
{
    const auto& cases = allCases;
    struct GuardExpectation {
        const char* id;
        int64_t inFactor;
        int64_t outFactor;
        int64_t outRun;
        int64_t blocks;
        int64_t tileBytes;
        double maxInSegAvg;
        double maxOutSegAvg;
        double maxTailFrac;
        int64_t maxBankHits;
        int64_t maxPhases;
        int64_t maxDataBytes;
    };
    const GuardExpectation expects[] = {
        {"case012", 246, 128, 256, 806, 62976, 250.0, 246.0, 0.08, 4, 4, 63104},
        {"case013", 151, 410, 410, 1215, 61910, 411.0, 127.0, 0.34, 3, 2, 62976},
        {"case015", 243, 12, 252, 1644, 61236, 252.0, 215.0, 0.18, 7, 4, 62976},
        {"case010", 2, 256, 256, 195, 22528, 249.0, 86.0, 0.14, 2, 4, 62976},
        {"case025", 123, 256, 256, 988, 62976, 260.0, 115.0, 0.09, 3, 4, 62976},
        {"case026", 118, 256, 256, 1260, 60416, 253.0, 118.0, 0.08, 3, 4, 63104},
        {"case028", 123, 256, 256, 2915, 62976, 255.0, 123.0, 0.04, 4, 4, 62976},
        {"case054", 122, 16, 128, 1232, 62464, 127.0, 122.0, 0.07, 1, 4, 62976},
        {"case063", 60, 128, 128, 4522, 61440, 123.0, 60.0, 0.07, 4, 4, 62080},
        {"case060", 59, 59, 1888, 247, 60416, 33.0, 9.0, 0.01, 4, 2, 60864},
        {"case055", 51, 300, 300, 3072, 61200, 301.0, 43.0, 0.34, 2, 2, 62848},
        {"case058", 51, 300, 300, 7200, 61200, 301.0, 43.0, 0.34, 2, 2, 62848},
        {"case027", 123, 256, 256, 1800, 62976, 251.0, 123.0, 0.07, 3, 4, 62976},
        {"case005", 187, 256, 256, 377, 47872, 255.0, 184.0, 0.11, 6, 4, 62976},
        {"case004", 198, 256, 256, 280, 50688, 242.0, 197.0, 0.13, 4, 4, 63104},
        {"case031", 178, 6, 120, 265, 42720, 117.0, 179.0, 0.20, 4, 2, 63232},
        {"case008", 187, 256, 256, 1554, 47872, 255.0, 187.0, 0.07, 4, 4, 63104},
        {"case065", 33, 33, 2640, 2156, 42240, 6.0, 3.0, 0.01, 4, 2, 58752},
    };
    BoardConfig boardConfig;
    boardConfig.coreNum = 56;
    for (const auto& expectation : expects) {
        const auto* testCase = FindCase(cases, expectation.id);
        ASSERT_NE(testCase, nullptr) << expectation.id;
        auto runResult = RunCase(*testCase, boardConfig);
        ExpectModelOk(runResult, expectation.id);
        EXPECT_EQ(runResult.metrics.inFactor, expectation.inFactor) << expectation.id;
        EXPECT_EQ(runResult.metrics.outFactor, expectation.outFactor) << expectation.id;
        EXPECT_EQ(runResult.metrics.outRun, expectation.outRun) << expectation.id;
        EXPECT_EQ(TotalBlocksOf(runResult), expectation.blocks) << expectation.id;
        EXPECT_EQ(runResult.metrics.tileBytes, static_cast<uint64_t>(expectation.tileBytes)) << expectation.id;
        EXPECT_LE(runResult.metrics.inSegAvg, expectation.maxInSegAvg) << expectation.id;
        EXPECT_LE(runResult.metrics.outSegAvg, expectation.maxOutSegAvg) << expectation.id;
        EXPECT_LE(runResult.metrics.tailBlockFrac, expectation.maxTailFrac) << expectation.id;
        EXPECT_LE(runResult.metrics.bankMaxHits, expectation.maxBankHits) << expectation.id;
        EXPECT_LE(runResult.metrics.phaseCount, expectation.maxPhases) << expectation.id;
        EXPECT_LE(runResult.tilingData.dataTensorSize, static_cast<uint32_t>(expectation.maxDataBytes))
            << expectation.id;
    }
}

TEST_F(TransposeGatherStrategy, v17_residual_layout_rollbacks_and_anchor_guard)
{
    const auto& cases = allCases;
    struct ResidualExpectation {
        const char* id;
        int64_t coreNum;
        int64_t inFactor;
        int64_t outFactor;
        int64_t outRun;
        int64_t blocks;
        int64_t tileBytes;
        int64_t phases;
        int64_t bankMaxHits;
    };
    const ResidualExpectation residualExpects[] = {
        {"case013", 56, 151, 410, 410, 1215, 61910, 2, 3}, {"case013", 64, 151, 410, 410, 1215, 61910, 2, 3},
        {"case010", 56, 2, 256, 256, 195, 22528, 4, 2},    {"case010", 64, 3, 125, 125, 260, 16500, 4, 2},
        {"case025", 56, 123, 256, 256, 988, 62976, 4, 3},  {"case025", 64, 123, 256, 256, 988, 62976, 4, 3},
        {"case035", 56, 61, 256, 256, 1386, 62464, 4, 4},  {"case035", 64, 61, 256, 256, 1386, 62464, 4, 4},
        {"case028", 56, 123, 256, 256, 2915, 62976, 4, 4}, {"case028", 64, 123, 256, 256, 2915, 62976, 4, 4},
        {"case001", 56, 330, 128, 128, 56, 42240, 4, 3},   {"case001", 64, 164, 256, 256, 64, 41984, 4, 2},
        {"case034", 56, 20, 224, 224, 798, 62720, 4, 4},   {"case034", 64, 20, 224, 224, 798, 62720, 4, 4},
    };
    for (const auto& expectation : residualExpects) {
        const auto* testCase = FindCase(cases, expectation.id);
        ASSERT_NE(testCase, nullptr) << expectation.id;
        BoardConfig boardConfig;
        boardConfig.coreNum = expectation.coreNum;
        auto runResult = RunCase(*testCase, boardConfig);
        const std::string tag = std::string(expectation.id) + "_c" + std::to_string(expectation.coreNum);
        ExpectModelOk(runResult, tag);
        EXPECT_EQ(runResult.metrics.inFactor, expectation.inFactor) << tag;
        EXPECT_EQ(runResult.metrics.outFactor, expectation.outFactor) << tag;
        EXPECT_EQ(runResult.metrics.outRun, expectation.outRun) << tag;
        EXPECT_EQ(TotalBlocksOf(runResult), expectation.blocks) << tag;
        EXPECT_EQ(runResult.metrics.tileBytes, static_cast<uint64_t>(expectation.tileBytes)) << tag;
        EXPECT_EQ(runResult.metrics.phaseCount, expectation.phases) << tag;
        EXPECT_EQ(runResult.metrics.bankMaxHits, expectation.bankMaxHits) << tag;
    }
    struct KeepExpectation {
        const char* id;
        int64_t inFactor;
        int64_t outFactor;
        int64_t outRun;
        int64_t blocks;
        int64_t tileBytes;
    };
    const KeepExpectation keepExpects[] = {
        {"platform_override", 5, 128, 128, 1208, 35840}, {"case007", 111, 352, 352, 951, 39072},
        {"case036", 100, 7, 238, 1728, 47600},           {"case061", 84, 64, 64, 369, 43008},
        {"case024", 108, 121, 121, 168, 26136},          {"case003", 189, 256, 256, 252, 48384},
    };
    BoardConfig cfg56;
    cfg56.coreNum = 56;
    for (const auto& expectation : keepExpects) {
        const auto* testCase = FindCase(cases, expectation.id);
        ASSERT_NE(testCase, nullptr) << expectation.id;
        auto runResult = RunCase(*testCase, cfg56);
        ExpectModelOk(runResult, expectation.id);
        EXPECT_EQ(runResult.metrics.inFactor, expectation.inFactor) << expectation.id;
        EXPECT_EQ(runResult.metrics.outFactor, expectation.outFactor) << expectation.id;
        EXPECT_EQ(runResult.metrics.outRun, expectation.outRun) << expectation.id;
        EXPECT_EQ(TotalBlocksOf(runResult), expectation.blocks) << expectation.id;
        EXPECT_EQ(runResult.metrics.tileBytes, static_cast<uint64_t>(expectation.tileBytes)) << expectation.id;
    }
}

TEST_F(TransposeGatherStrategy, v7_simplified_wave_balance)
{
    gatherut::GatherCase waveBalanceLocal{"wave_balance_local", ge::DT_FLOAT16, 2, {19, 14, 17204}, {0, 2, 1}};
    const auto& cases = allCases;
    const auto* waveBalancePrecision = FindCase(cases, "wave_balance_precision");
    ASSERT_NE(waveBalancePrecision, nullptr);
    BoardConfig boardConfig;
    boardConfig.coreNum = 56;
    auto waveBalanceLocalResult = RunCase(waveBalanceLocal, boardConfig);
    ExpectModelOk(waveBalanceLocalResult, "wave_balance_local");
    EXPECT_GE(TotalBlocksOf(waveBalanceLocalResult), 300);
    EXPECT_LE(waveBalanceLocalResult.metrics.outRun, 15000);
    auto waveBalancePrecisionResult = RunCase(*waveBalancePrecision, boardConfig);
    ExpectModelOk(waveBalancePrecisionResult, "wave_balance_precision");
    EXPECT_GE(TotalBlocksOf(waveBalancePrecisionResult), 120);
    EXPECT_LE(waveBalancePrecisionResult.metrics.outRun, 700);

    // 默认 wave 惩罚开启/关闭（waveTargetBlocksPerCore=0）的行为由纯函数 ApplyWavePenalty 直接覆盖
    namespace og = optiling::TransposeGather;
    og::CandidateMetrics waveMetrics{};
    waveMetrics.vfBurstAvgCore = og::GATHER_DEFAULT_WAVE_MIN_BURST_CORE + 100.0;
    const double baseScore = 10.0;
    const double penalized = og::ApplyWavePenalty(baseScore, waveMetrics, 2.0, 2, og::GatherHeuristics{});
    EXPECT_GT(penalized, baseScore);
    EXPECT_NEAR(penalized, baseScore * (1.0 + og::GATHER_DEFAULT_WAVE_SHORTFALL_WEIGHT * 0.5), 1e-9);
    EXPECT_NEAR(og::ApplyWavePenalty(baseScore, waveMetrics, 2.0, 4, og::GatherHeuristics{}),
                baseScore * (1.0 + og::GATHER_DEFAULT_WAVE_SHORTFALL_WEIGHT * 0.5), 1e-9);
    og::GatherHeuristics waveOff{};
    waveOff.waveTargetBlocksPerCore = 0.0;
    EXPECT_DOUBLE_EQ(og::ApplyWavePenalty(baseScore, waveMetrics, 2.0, 2, waveOff), baseScore);
    og::CandidateMetrics lowBurstMetrics{};
    lowBurstMetrics.vfBurstAvgCore = og::GATHER_DEFAULT_WAVE_MIN_BURST_CORE - 1.0;
    EXPECT_DOUBLE_EQ(og::ApplyWavePenalty(baseScore, lowBurstMetrics, 2.0, 2, og::GatherHeuristics{}), baseScore);
}

TEST_F(TransposeGatherStrategy, small_work_fallback_and_key_cases)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    const auto simtPlat = MakePlatformInfo();
    auto nonSimtPlat = MakePlatformInfo();
    nonSimtPlat.isSupportSimt = false;

    // 小工作量 fallback：总量 < GATHER_MIN_GATHER_WORK_BYTES(默认 1,000,000B) 在 SIMT 平台拒绝，
    // 不限定 2D/perm/dsize/cols，覆盖 2D/3D/5D 与不同 perm
    EXPECT_FALSE(CheckSupportWithPlatform(para, {2, 5}, {1, 0}, 1, simtPlat));                      // 10B
    EXPECT_FALSE(CheckSupportWithPlatform(para, {128, 127}, {1, 0}, 1, simtPlat));                  // 16KB
    EXPECT_FALSE(CheckSupportWithPlatform(para, {128, 127}, {1, 0}, 2, simtPlat));                  // 32KB
    EXPECT_FALSE(CheckSupportWithPlatform(para, {128, 127}, {1, 0}, 4, simtPlat));                  // 65KB
    EXPECT_FALSE(CheckSupportWithPlatform(para, {128, 127}, {1, 0}, 8, simtPlat));                  // 130KB
    EXPECT_FALSE(CheckSupportWithPlatform(para, {1024, 4}, {1, 0}, 4, simtPlat));                   // 16KB cols<=4
    EXPECT_FALSE(CheckSupportWithPlatform(para, {667, 31}, {1, 0}, 2, simtPlat));                   // 41KB
    EXPECT_FALSE(CheckSupportWithPlatform(para, {16, 16, 16}, {2, 1, 0}, 1, simtPlat));             // 4KB 高维
    EXPECT_FALSE(CheckSupportWithPlatform(para, {128, 25, 16}, {0, 2, 1}, 4, simtPlat));            // 204,800B
    EXPECT_FALSE(CheckSupportWithPlatform(para, {287, 3, 37, 4, 4}, {3, 1, 4, 2, 0}, 1, simtPlat)); // 509,712B

    // 阈值边界 & 同工作量不同形状/perm 行为一致：<1,000,000 拒；>=1,000,000 准
    EXPECT_FALSE(CheckSupportWithPlatform(para, {999, 1001}, {1, 0}, 1, simtPlat));      // 999,999B 2D
    EXPECT_FALSE(CheckSupportWithPlatform(para, {999, 7, 143}, {0, 2, 1}, 1, simtPlat)); // 999,999B 3D
    EXPECT_TRUE(CheckSupportWithPlatform(para, {500000, 2}, {1, 0}, 1, simtPlat));       // 1,000,000B 2D
    EXPECT_TRUE(CheckSupportWithPlatform(para, {250, 2000, 2}, {0, 2, 1}, 1, simtPlat)); // 1,000,000B 3D
    EXPECT_TRUE(CheckSupportWithPlatform(para, {101, 9901}, {1, 0}, 1, simtPlat));       // 1,000,001B 2D

    // 大一点 case（>=1MB）准入，不再因 perm/2D/dsize 被拒；大 shape 高维同样准入
    EXPECT_TRUE(CheckSupportWithPlatform(para, {90, 6404}, {1, 0}, 2, simtPlat));        // 1,152,720B
    EXPECT_TRUE(CheckSupportWithPlatform(para, {1024, 1024}, {1, 0}, 4, simtPlat));      // 4MB 2D
    EXPECT_TRUE(CheckSupportWithPlatform(para, {128, 128, 64}, {0, 2, 1}, 4, simtPlat)); // 4MB 3D

    // 非 SIMT 平台不 fallback（无下游小 shape 策略）：小 2D/3D 仍由 gather 准入
    EXPECT_TRUE(CheckSupportWithPlatform(para, {128, 127}, {1, 0}, 2, nonSimtPlat));
    EXPECT_TRUE(CheckSupportWithPlatform(para, {128, 25, 16}, {0, 2, 1}, 4, nonSimtPlat));

    // 默认阈值常量与 SIMT 门控：40,000B 在 SIMT 平台按默认阈值拒绝，非 SIMT 平台不受阈值限制
    EXPECT_EQ(optiling::TransposeGather::GATHER_MIN_GATHER_WORK_BYTES, 1000000);
    EXPECT_FALSE(CheckSupportWithPlatform(para, {100, 100}, {1, 0}, 4, simtPlat));
    EXPECT_TRUE(CheckSupportWithPlatform(para, {100, 100}, {1, 0}, 4, nonSimtPlat));

    // 关键场景准入：重点、回归与守卫场景（小工作量场景预期 fallback）
    const auto& cases = allCases;
    const char* stillAdmitted[] = {"admission_guard", "cap4_quotient_split",
                                   "factor_recovery", "platform_override",
                                   "case007",         "case062",
                                   "case024",         "case009",
                                   "case006",         "case022",
                                   "case023",         "case063",
                                   "ub_size_scaling", "case027",
                                   "bank_topology",   "wave_balance_precision",
                                   "case032",         "case014",
                                   "case038",         "case030",
                                   "case066",         "case015",
                                   "case054",         "case020",
                                   "case021",         "case037",
                                   "case039",         "case056",
                                   "case059",         "case018",
                                   "case019",         "case051",
                                   "case041",         "case042",
                                   "case050",         "case047",
                                   "case040",         "case033",
                                   "case060",         "case046",
                                   "case045",         "case057",
                                   "case011",         "case048",
                                   "case052",         "case053",
                                   "case029",         "case016",
                                   "case064",         "case049",
                                   "case043"};
    for (const char* id : stillAdmitted) {
        const auto* testCase = FindCase(cases, id);
        ASSERT_NE(testCase, nullptr) << id;
        EXPECT_TRUE(CheckSupportWithPlatform(para, testCase->shape, testCase->perm, testCase->eleLen, simtPlat)) << id;
    }
    // 小工作量场景预期 fallback
    const char* expectedSmallWorkFallback[] = {"case017", "case044", "merge_axis_orig_fp16", "merge_axis_merged_fp16"};
    for (const char* id : expectedSmallWorkFallback) {
        const auto* testCase = FindCase(cases, id);
        ASSERT_NE(testCase, nullptr) << id;
        EXPECT_FALSE(CheckSupportWithPlatform(para, testCase->shape, testCase->perm, testCase->eleLen, simtPlat)) << id;
    }
}

TEST_F(TransposeGatherStrategy, cross_platform_parameter_scaling)
{
    const auto& cases = allCases;
    const auto* platformOverride = FindCase(cases, "platform_override");
    const auto* ubSizeScaling = FindCase(cases, "ub_size_scaling");
    const auto* cap4QuotientSplit = FindCase(cases, "cap4_quotient_split");
    const auto* bankTopology = FindCase(cases, "bank_topology");
    ASSERT_NE(platformOverride, nullptr);
    ASSERT_NE(ubSizeScaling, nullptr);
    ASSERT_NE(cap4QuotientSplit, nullptr);
    ASSERT_NE(bankTopology, nullptr);

    // coreNum 缩放
    BoardConfig config32Cores;
    config32Cores.coreNum = 32;
    BoardConfig config64Cores;
    config64Cores.coreNum = 64;
    BoardConfig config128Cores;
    config128Cores.coreNum = 128;
    auto result32Cores = RunCase(*platformOverride, config32Cores);
    auto result64Cores = RunCase(*platformOverride, config64Cores);
    auto result128Cores = RunCase(*platformOverride, config128Cores);
    ExpectModelOk(result32Cores, "platform_override_32");
    ExpectModelOk(result64Cores, "platform_override_64");
    ExpectModelOk(result128Cores, "platform_override_128");
    EXPECT_LE(result32Cores.metrics.usedCores, 32);
    EXPECT_LE(result64Cores.metrics.usedCores, 64);
    EXPECT_LE(result128Cores.metrics.usedCores, 128);
    EXPECT_GE(result128Cores.metrics.usedCores, 64);

    // ubSize 缩放
    BoardConfig config192Ub;
    config192Ub.ubSize = 192 * 1024;
    BoardConfig config256Ub;
    config256Ub.ubSize = 256 * 1024;
    BoardConfig config512Ub;
    config512Ub.ubSize = 512 * 1024;
    auto result192Ub = RunCase(*ubSizeScaling, config192Ub);
    auto result256Ub = RunCase(*ubSizeScaling, config256Ub);
    auto result512Ub = RunCase(*ubSizeScaling, config512Ub);
    ExpectModelOk(result192Ub, "ub_size_scaling_192");
    ExpectModelOk(result256Ub, "ub_size_scaling_256");
    ExpectModelOk(result512Ub, "ub_size_scaling_512");
    EXPECT_LT(result192Ub.tilingData.dataTensorSize, result256Ub.tilingData.dataTensorSize);
    EXPECT_LT(result256Ub.tilingData.dataTensorSize, result512Ub.tilingData.dataTensorSize);

    // vectorRegBytes 缩放（通过 TransposePlatformInfo 注入）
    BoardConfig baseCfg;
    BoardConfig vectorReg128Cfg = baseCfg;
    vectorReg128Cfg.vectorRegBytes = 128;
    BoardConfig vectorReg512Cfg = baseCfg;
    vectorReg512Cfg.vectorRegBytes = 512;
    auto result128VectorReg = RunCase(*cap4QuotientSplit, vectorReg128Cfg);
    auto result256VectorReg = RunCase(*cap4QuotientSplit, baseCfg);
    auto result512VectorReg = RunCase(*cap4QuotientSplit, vectorReg512Cfg);
    ExpectModelOk(result128VectorReg, "cap4_quotient_split_v128");
    ExpectModelOk(result256VectorReg, "cap4_quotient_split_v256");
    ExpectModelOk(result512VectorReg, "cap4_quotient_split_v512");
    EXPECT_NEAR(result128VectorReg.metrics.laneUtil, 1.0, 1e-6);
    EXPECT_NEAR(result256VectorReg.metrics.laneUtil, 0.5, 1e-6);
    EXPECT_GE(result128VectorReg.metrics.vfBurstAvg, result256VectorReg.metrics.vfBurstAvg);
    EXPECT_GE(result256VectorReg.metrics.vfBurstAvg, result512VectorReg.metrics.vfBurstAvg);

    // bank 拓扑按架构决定
    BoardConfig arch9201Cfg;
    arch9201Cfg.npuArch = static_cast<int64_t>(Ops::Base::DAV_9201);
    auto resultBankTopology = RunCase(*bankTopology, arch9201Cfg);
    ExpectModelOk(resultBankTopology, "bank_topology_9201");
    EXPECT_EQ(resultBankTopology.params.ubSubbankPeriod, 64);
    EXPECT_EQ(resultBankTopology.params.ubSubbankStrideBytes, 16);
    // cacheLine/ubBlock 变化不崩溃且模型保持有效
    BoardConfig lineCfg;
    lineCfg.cacheLine = 128;
    lineCfg.ubBlock = 64;
    auto resultCacheLine = RunCase(*platformOverride, lineCfg);
    ExpectModelOk(resultCacheLine, "platform_override_line");
    EXPECT_EQ(resultCacheLine.params.cacheLineSize, 128);
    EXPECT_EQ(resultCacheLine.params.ubBlockSize, 64);
    EXPECT_EQ(resultCacheLine.params.OutWriteLineBytes(), 256);
}

TEST_F(TransposeGatherStrategy, heuristics_defaults_are_valid)
{
    namespace og = optiling::TransposeGather;
    const og::GatherHeuristics defaults{};
    EXPECT_EQ(defaults.bankReplayLimit, og::GATHER_DEFAULT_BANK_REPLAY_LIMIT);
    EXPECT_GE(defaults.bankReplayLimit, 1);
    EXPECT_EQ(defaults.byte1CapDivisor, og::GATHER_DEFAULT_BYTE1_CAP_DIVISOR);
    EXPECT_GE(defaults.byte1CapDivisor, 1);
    EXPECT_EQ(defaults.rowPadMaxSteps, og::GATHER_DEFAULT_ROW_PAD_MAX_STEPS);
    EXPECT_GE(defaults.rowPadMaxSteps, 0);
    EXPECT_EQ(defaults.rowPadMaxRatio, og::GATHER_DEFAULT_ROW_PAD_MAX_RATIO);
    EXPECT_GE(defaults.rowPadMaxRatio, 1);
    EXPECT_EQ(defaults.maxShrinkSteps, og::GATHER_DEFAULT_MAX_SHRINK_STEPS);
    EXPECT_GE(defaults.maxShrinkSteps, 0);
    EXPECT_EQ(defaults.minCoreUtilRatio, og::GATHER_DEFAULT_MIN_CORE_UTIL_RATIO);
    EXPECT_GT(defaults.minCoreUtilRatio, 0.0);
    EXPECT_EQ(defaults.waveTargetBlocksPerCore, og::GATHER_DEFAULT_WAVE_TARGET_BLOCKS_PER_CORE);
    EXPECT_GE(defaults.waveTargetBlocksPerCore, 0.0);
    EXPECT_EQ(defaults.waveShortfallWeight, og::GATHER_DEFAULT_WAVE_SHORTFALL_WEIGHT);
    EXPECT_GE(defaults.waveShortfallWeight, 0.0);
    EXPECT_EQ(defaults.waveMinBurstCore, og::GATHER_DEFAULT_WAVE_MIN_BURST_CORE);
    EXPECT_GE(defaults.waveMinBurstCore, 0.0);
    EXPECT_EQ(defaults.waveMinTileBytes, og::GATHER_DEFAULT_WAVE_MIN_TILE_BYTES);
    EXPECT_GE(defaults.waveMinTileBytes, 0);
}

TEST_F(TransposeGatherStrategy, helper_utility_and_ranker_edge_coverage)
{
    namespace og = optiling::TransposeGather;
    EXPECT_EQ(og::CalcAlignedRowPad(0, 4, 0), 0);
    EXPECT_EQ(og::CalcAlignedRowPad(3, 4, 1), 5);
    bool blkAxis[og::GATHER_MAX_TRANS_AXIS_NUM] = {false, true, false, false, false, false, false, false};
    EXPECT_FALSE(og::IsBlkAxis(0, nullptr));
    EXPECT_FALSE(og::IsBlkAxis(-1, blkAxis));
    EXPECT_FALSE(og::IsBlkAxis(og::GATHER_MAX_TRANS_AXIS_NUM, blkAxis));
    EXPECT_TRUE(og::IsBlkAxis(1, blkAxis));

    og::UbSplitInfo ub;
    ub.ubAxesCnt = 1;
    ub.inUbAxes[0] = 3;
    ub.outUbAxes[0] = 0;
    ub.outUbOutCutPos = 0;
    EXPECT_EQ(og::CalcIndexPhaseEnd(ub, 4, 4, og::GATHER_PHASE_MAIN, 1, 1), 4);

    og::AxisSet axisSet;
    axisSet.axisCount = 2;
    axisSet.eleLen = 4;
    axisSet.curInAxis = 0;
    axisSet.curOutAxis = 1;
    axisSet.sameCutAxis = false;
    axisSet.axisAtPos = {0, 1};
    axisSet.outOrdered = {1, 0};
    axisSet.outPosOfAxis[0] = 1;
    axisSet.outPosOfAxis[1] = 0;
    axisSet.ubAxesCnt = 2;
    std::array<int64_t, Transpose::TP_MAX_AXIS_NUM> inShape = {3, 5, 0, 0, 0, 0, 0, 0};
    og::UbSplitInfo splitUb;
    splitUb.ubAxesCnt = 2;
    og::InitUbSplitAxes(axisSet, 2, 3, inShape, splitUb);
    EXPECT_EQ(splitUb.inUbAxes[0], 2);
    EXPECT_EQ(splitUb.inUbAxes[1], 3);
    EXPECT_EQ(splitUb.outUbAxes[0], 3);
    EXPECT_EQ(splitUb.outUbAxes[1], 2);
    int8_t axisPosInUb[og::GATHER_MAX_TRANS_AXIS_NUM] = {0, 1, 0, 0, 0, 0, 0, 0};
    EXPECT_TRUE(og::FillUbCutPositions(axisSet, axisPosInUb, splitUb));
    axisSet.outOrdered = {0, 0};
    EXPECT_FALSE(og::FillUbCutPositions(axisSet, axisPosInUb, splitUb));
    splitUb.outUbInCutPos = 0;
    splitUb.outUbOutCutPos = 0;
    axisSet.outOrdered = {2, 2};
    EXPECT_FALSE(og::FillUbCutPositions(axisSet, axisPosInUb, splitUb));
    EXPECT_EQ(splitUb.outUbInCutPos, og::GATHER_INVALID_CUT_POS);
    EXPECT_EQ(splitUb.outUbOutCutPos, og::GATHER_INVALID_CUT_POS);
    axisSet.outOrdered = {1, 0};

    og::UbSplitInfo costUb;
    costUb.ubAxesCnt = 2;
    costUb.inUbInCutPos = 1;
    costUb.outUbInCutPos = 0;
    costUb.outUbOutCutPos = 1;
    costUb.inUbAxes[0] = 4;
    costUb.inUbAxes[1] = 3;
    costUb.outUbAxes[0] = 4;
    costUb.outUbAxes[1] = 3;
    og::PhaseCostAccum accum;
    og::AccumulatePhaseCost(costUb, og::GATHER_PHASE_MAIN, 4, 64, 32, 1, 1, 1.0, accum);
    og::AccumulatePhaseCost(costUb, og::GATHER_PHASE_IN_TAIL, 4, 64, 32, 2, 1, 0.5, accum);
    og::AccumulatePhaseCost(costUb, og::GATHER_PHASE_BOTH_TAIL, 4, 64, 32, 2, 2, 0.5, accum);
    EXPECT_GT(accum.vfAvg, 0.0);
    costUb.inRowPadElems = 1;
    costUb.outUbOutCutPos = 0;
    og::PhaseCostAccum rowPadAccum;
    og::AccumulatePhaseCost(costUb, og::GATHER_PHASE_MAIN, 4, 64, 64, 1, 1, 1.0, rowPadAccum);
    EXPECT_GT(rowPadAccum.vfAvg, 0.0);
    EXPECT_EQ(rowPadAccum.mainInRunBytes, (3 + 1) * 4);

    EXPECT_TRUE(og::BuildShrinkLadder(1, 10).empty());
    const auto ladder = og::BuildShrinkLadder(16, 4);
    EXPECT_EQ(ladder.size(), 4U);
    EXPECT_EQ(ladder[0], 15U);
    EXPECT_TRUE(og::BuildShrinkLadder(8, 0).empty());

    EXPECT_EQ(og::FindDivisorLE(10, 0, 2), 0);
    EXPECT_EQ(og::FindDivisorLE(60, 10, 2), 10);
    EXPECT_EQ(og::FindDivisorLE(60, 14, 2), 12);
    EXPECT_EQ(og::FindDivisorLE(60, 32, 2), 30);

    std::vector<int64_t> targets;
    og::AddUniqueTarget(0, 10, targets);
    og::AddUniqueTarget(20, 10, targets);
    og::AddUniqueTarget(10, 10, targets);
    og::AddUniqueTarget(10, 10, targets);
    EXPECT_EQ(targets.size(), 1U);
    std::vector<uint32_t> budgets;
    og::AddUniqueBudget(0, budgets);
    og::AddUniqueBudget((1ULL << 33), budgets);
    og::AddUniqueBudget(128, budgets);
    og::AddUniqueBudget(128, budgets);
    EXPECT_EQ(budgets.size(), 1U);
    std::vector<int64_t> startBudgets;
    og::AddUniqueStartBudget(0, false, 100, startBudgets);
    og::AddUniqueStartBudget(200, true, 100, startBudgets);
    og::AddUniqueStartBudget(100, true, 100, startBudgets);
    EXPECT_EQ(startBudgets.size(), 1U);
    EXPECT_EQ(startBudgets[0], 100);

    std::vector<std::pair<uint32_t, uint32_t>> pairs;
    std::set<std::pair<uint32_t, uint32_t>> triedPairs;
    int candCount = 0;
    og::AddCandidatePair(0, 1, 4, 4, false, 2, pairs, triedPairs, candCount);
    og::AddCandidatePair(2, 1, 4, 4, true, 2, pairs, triedPairs, candCount);
    og::AddCandidatePair(2, 3, 4, 4, false, 2, pairs, triedPairs, candCount);
    og::AddCandidatePair(2, 3, 4, 4, false, 2, pairs, triedPairs, candCount);
    og::AddCandidatePair(4, 4, 4, 4, true, 2, pairs, triedPairs, candCount);
    EXPECT_EQ(candCount, 2);
    EXPECT_EQ(og::BuildCapModes(1).size(), 2U);
    EXPECT_EQ(og::BuildCapModes(2).size(), 1U);

    const auto refined = og::BuildRefinedOutTargets(32, 24, 4);
    EXPECT_FALSE(refined.empty());
    EXPECT_FALSE(og::BuildRefinedOutTargets(1, 0, 2).empty());

    og::DeterministicRanker ranker;
    og::CandidateMetrics baseMetrics;
    baseMetrics.rankScore = 100;
    og::CandidateMetrics other = baseMetrics;
    other.rankScore = 99;
    EXPECT_TRUE(ranker.Better(other, baseMetrics));
    other = baseMetrics;
    other.laneUtil = baseMetrics.laneUtil + 0.2;
    EXPECT_TRUE(ranker.Better(other, baseMetrics));
    other = baseMetrics;
    other.laneUtil = baseMetrics.laneUtil + 0.05;
    other.outBurstScore = baseMetrics.outBurstScore + 1;
    EXPECT_TRUE(ranker.Better(other, baseMetrics));
    other = baseMetrics;
    other.tileBytes = 1000;
    baseMetrics.tileBytes = 100;
    EXPECT_TRUE(ranker.Better(other, baseMetrics));
    // tile 差异在 10% 容差内且其余决胜键相同时视为等价
    other = baseMetrics;
    other.tileBytes = 105;
    EXPECT_FALSE(ranker.Better(other, baseMetrics));
    EXPECT_FALSE(ranker.Better(baseMetrics, other));
    other = baseMetrics;
    other.totalBlocks = baseMetrics.totalBlocks + 1;
    EXPECT_TRUE(ranker.Better(baseMetrics, other));
    other = baseMetrics;
    other.bankMaxHits = baseMetrics.bankMaxHits + 1;
    EXPECT_TRUE(ranker.Better(baseMetrics, other));
    other = baseMetrics;
    other.phaseCount = baseMetrics.phaseCount + 1;
    EXPECT_TRUE(ranker.Better(baseMetrics, other));
    other = baseMetrics;
    other.indexBytes = baseMetrics.indexBytes + 1;
    EXPECT_TRUE(ranker.Better(baseMetrics, other));
    other = baseMetrics;
    other.cap = baseMetrics.cap + 1;
    EXPECT_TRUE(ranker.Better(other, baseMetrics));
    other = baseMetrics;
    other.inFactor = baseMetrics.inFactor + 1;
    EXPECT_TRUE(ranker.Better(baseMetrics, other));
    other = baseMetrics;
    other.outFactor = baseMetrics.outFactor + 1;
    EXPECT_TRUE(ranker.Better(baseMetrics, other));
    other = baseMetrics;
    EXPECT_FALSE(ranker.Better(other, baseMetrics));

    og::OverallCandidateLess overallLess;
    og::CandidateMetrics primary = baseMetrics;
    primary.fallbackCore = false;
    og::CandidateMetrics fallback = baseMetrics;
    fallback.fallbackCore = true;
    EXPECT_TRUE(overallLess(primary, fallback));
    EXPECT_FALSE(overallLess(fallback, primary));
    EXPECT_FALSE(overallLess(primary, primary));
    og::GreedyResultLess greedyLess;
    og::GreedyResult left;
    og::GreedyResult right;
    left.metrics.rankScore = 1;
    right.metrics.rankScore = 2;
    EXPECT_TRUE(greedyLess(left, right));
    EXPECT_FALSE(greedyLess(right, left));

    axisSet.sameCutAxis = true;
    og::InitUbSplitAxes(axisSet, 4, 9, inShape, splitUb);
    EXPECT_EQ(splitUb.inUbAxes[0], 4);
    EXPECT_EQ(splitUb.inUbAxes[1], 4);
    axisSet.sameCutAxis = false;

    og::UbSplitInfo singleAxis;
    singleAxis.ubAxesCnt = 1;
    singleAxis.inUbInCutPos = 0;
    singleAxis.outUbInCutPos = 0;
    singleAxis.outUbOutCutPos = 0;
    singleAxis.inRowPadElems = 1;
    singleAxis.inUbAxes[0] = 2;
    singleAxis.outUbAxes[0] = 2;
    og::PhaseCostAccum singleAccum;
    og::AccumulatePhaseCost(singleAxis, og::GATHER_PHASE_MAIN, 4, 64, 64, 1, 1, 1.0, singleAccum);
    EXPECT_GT(singleAccum.vfAvg, 0.0);
    EXPECT_EQ(singleAccum.mainInRunBytes, (2 + 1) * 4);

    for (uint32_t factor : {2U, 3U, 4U, 7U, 8U, 16U, 31U, 100U}) {
        for (int64_t steps : {0, 1, 3, 5, 12}) {
            const auto shrink = og::BuildShrinkLadder(factor, steps);
            EXPECT_LE(static_cast<int64_t>(shrink.size()), steps);
        }
    }
    for (const auto& value :
         std::vector<std::pair<std::pair<int64_t, int64_t>, std::pair<int64_t, int64_t>>>{{{60, 29}, {2, 2}},
                                                                                          {{70, 39}, {2, 35}},
                                                                                          {{97, 10}, {2, 1}},
                                                                                          {{100, 50}, {3, 50}},
                                                                                          {{12, 12}, {1, 12}},
                                                                                          {{5, 1}, {1, 1}}}) {
        EXPECT_EQ(og::FindDivisorLE(value.first.first, value.first.second, value.second.first), value.second.second);
    }
    for (int64_t maxOut = 1; maxOut <= 40; maxOut += 7) {
        for (int64_t maxFeasible = 0; maxFeasible <= maxOut; maxFeasible += 5) {
            for (int64_t stepOut = 1; stepOut <= maxOut + 2; stepOut += 3) {
                const auto refinedTargets = og::BuildRefinedOutTargets(maxOut, maxFeasible, stepOut);
                (void)refinedTargets;
            }
        }
    }
    og::OverallCandidateLess sameClassLess;
    og::CandidateMetrics rankA = baseMetrics;
    og::CandidateMetrics rankB = baseMetrics;
    rankA.rankScore = 1;
    rankB.rankScore = 2;
    EXPECT_TRUE(sameClassLess(rankA, rankB));
    EXPECT_FALSE(sameClassLess(rankB, rankA));
}

TEST_F(TransposeGatherStrategy, init_ub_split_rejects_missing_cut_positions)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    const ShapeInfo shapeInfo = MakeShape({3, 5}, {1, 0}, 4);
    auto bundle = BuildConfiguredContext(para);
    optiling::TransposeGatherStrategy strategy(bundle.context, MakePlatformInfo(), MakeOpParam(shapeInfo));
    optiling::TransposeGather::AxisSet axisSet;
    axisSet.axisCount = 2;
    axisSet.eleLen = 4;
    axisSet.elemPerBlock = 8;
    axisSet.curInAxis = 0;
    axisSet.curOutAxis = 1;
    axisSet.sameCutAxis = false;
    axisSet.ubAxesCnt = 2;
    axisSet.axisAtPos = {0, 1};
    axisSet.outOrdered = {2, 2};
    axisSet.outPosOfAxis[0] = 1;
    axisSet.outPosOfAxis[1] = 0;
    axisSet.inAxisSize = 3;
    axisSet.outAxisSize = 5;
    optiling::TransposeGather::UbSplitInfo ubLayout;
    std::vector<int8_t> axisAtPos;
    uint8_t failStage = optiling::TransposeGather::GATHER_STAGE_NONE;
    EXPECT_FALSE(TestPeer::InitUbSplitForLayout(strategy, axisSet, false, 1, 1, ubLayout, axisAtPos, failStage));
    EXPECT_EQ(failStage, optiling::TransposeGather::GATHER_STAGE_VIEW_LEVEL);
    EXPECT_EQ(ubLayout.outUbInCutPos, optiling::TransposeGather::GATHER_INVALID_CUT_POS);
    EXPECT_EQ(ubLayout.outUbOutCutPos, optiling::TransposeGather::GATHER_INVALID_CUT_POS);
}

TEST_F(TransposeGatherStrategy, dual_side_tiling_edge_branches)
{
    const int16_t invalidAlignAxis = optiling::TransposeGather::DST_INVALID_ALIGN_AXIS;
    {
        optiling::TransposeGather::DualSideTiling dual(4, nullptr, nullptr, 0, invalidAlignAxis, invalidAlignAxis, 0);
        dual.DoTiling(64);
        EXPECT_EQ(dual.totalCount_, 1U);
        EXPECT_EQ(dual.inFactor_, 1U);
        EXPECT_EQ(dual.outFactor_, 1U);
    }
    struct DualCase {
        std::vector<uint64_t> axes;
        std::vector<size_t> perm;
        int16_t inAlign;
        int16_t outAlign;
        size_t maxUbAxes;
        uint32_t maxBuf;
    };
    std::vector<DualCase> cases = {
        {{2, 3}, {0, 1}, invalidAlignAxis, 1, 4, 64},
        {{2, 3}, {0, 1}, invalidAlignAxis, 1, 1, 64},
        {{2, 3}, {0, 1}, invalidAlignAxis, 1, 4, 4},
        {{2, 3}, {0, 1}, invalidAlignAxis, 0, 4, 12},
        {{2, 3}, {1, 0}, invalidAlignAxis, 1, 4, 64},
        {{5, 33}, {0, 1}, invalidAlignAxis, 1, 4, 100},
        {{3, 5}, {0, 1}, 1, 1, 4, 10},
        {{5, 7, 11}, {0, 1, 2}, invalidAlignAxis, 2, 6, 128},
        {{5, 7, 11}, {2, 1, 0}, invalidAlignAxis, 2, 6, 128},
        {{5, 7, 11}, {1, 2, 0}, 2, 2, 3, 96},
        {{5, 7, 11}, {0, 2, 1}, 1, 2, 2, 64},
        {{3, 5, 7, 11}, {3, 2, 1, 0}, invalidAlignAxis, 3, 6, 256},
        {{3, 5, 7, 11}, {0, 3, 1, 2}, 2, 3, 4, 192},
        {{3, 5, 7, 11}, {1, 0, 3, 2}, 3, 3, 2, 160},
        {{4, 6, 8}, {2, 0, 1}, invalidAlignAxis, invalidAlignAxis, 0, 64},
        {{2, 2, 2}, {1, 0, 2}, 0, 2, 6, 8},
        {{17, 19}, {1, 0}, 0, 0, 4, 32},
        {{17, 19}, {0, 1}, 1, 0, 4, 36},
        {{13, 17, 19}, {2, 1, 0}, 1, 2, 6, 48},
        {{13, 17, 19}, {0, 1, 2}, 2, 2, 6, 48},
    };
    for (const auto& testCase : cases) {
        const uint64_t* axes = testCase.axes.data();
        const size_t* perm = testCase.perm.data();
        optiling::TransposeGather::DualSideTiling dual(4, axes, perm, testCase.axes.size(), testCase.inAlign,
                                                       testCase.outAlign, testCase.maxUbAxes);
        dual.DoTiling(testCase.maxBuf);
        EXPECT_GE(dual.totalCount_, 1U);
        EXPECT_GE(dual.inFactor_, 1U);
        EXPECT_GE(dual.outFactor_, 1U);
        EXPECT_LT(dual.inAxis_, testCase.axes.size());
        EXPECT_LT(dual.outAxis_, testCase.axes.size());
    }
    const std::vector<uint64_t> axes3 = {3, 5, 7};
    const std::vector<uint64_t> axes4 = {3, 4, 5, 7};
    std::vector<std::vector<size_t>> perms;
    std::vector<size_t> perm3 = {0, 1, 2};
    do {
        perms.push_back(perm3);
    } while (std::next_permutation(perm3.begin(), perm3.end()));
    std::vector<size_t> perm4 = {0, 1, 2, 3};
    do {
        perms.push_back(perm4);
    } while (std::next_permutation(perm4.begin(), perm4.end()));
    const std::vector<std::vector<uint64_t>> asymmetricAxes = {{2, 97},    {97, 2},     {2, 3, 97}, {97, 2, 3},
                                                               {2, 97, 3}, {5, 101, 7}, {101, 5, 7}};
    for (const auto& axes : asymmetricAxes) {
        std::vector<size_t> perm(axes.size());
        for (size_t i = 0; i < perm.size(); ++i) {
            perm[i] = i;
        }
        do {
            for (uint32_t maxBuf : {8U, 16U, 32U, 64U, 128U, 256U, 512U, 1024U}) {
                for (int16_t outAlign : {invalidAlignAxis, static_cast<int16_t>(axes.size() - 1)}) {
                    optiling::TransposeGather::DualSideTiling dual(4, axes.data(), perm.data(), axes.size(),
                                                                   invalidAlignAxis, outAlign, 0);
                    dual.DoTiling(maxBuf);
                    EXPECT_GE(dual.totalCount_, 1U);
                }
            }
        } while (std::next_permutation(perm.begin(), perm.end()));
    }
    for (const auto& perm : perms) {
        const bool rank4 = perm.size() == 4;
        const auto& axes = rank4 ? axes4 : axes3;
        const size_t rank = perm.size();
        for (uint32_t maxBuf : {4U, 8U, 12U, 24U, 48U, 96U, 192U}) {
            for (size_t maxUb : {size_t{0}, size_t{2}, size_t{3}, size_t{4}, size_t{6}}) {
                for (int16_t alignMode = 0; alignMode < 3; ++alignMode) {
                    const int16_t inAlign = alignMode == 0 ? invalidAlignAxis : static_cast<int16_t>(rank - 1);
                    const int16_t outAlign = alignMode == 2 ? invalidAlignAxis : static_cast<int16_t>(rank - 1);
                    optiling::TransposeGather::DualSideTiling dual(4, axes.data(), perm.data(), rank, inAlign, outAlign,
                                                                   maxUb);
                    dual.DoTiling(maxBuf);
                    EXPECT_GE(dual.totalCount_, 1U);
                    EXPECT_GE(dual.inFactor_, 1U);
                    EXPECT_GE(dual.outFactor_, 1U);
                    EXPECT_LT(dual.inAxis_, rank);
                    EXPECT_LT(dual.outAxis_, rank);
                }
            }
        }
    }
}

TEST_F(TransposeGatherStrategy, dual_side_tiling_owns_input_storage)
{
    optiling::TransposeGather::DualSideTiling ownedDual = BuildDualWithTemporaryInputs();
    ownedDual.DoTiling(256);

    std::vector<uint64_t> axisSizes = {3, 5, 7, 11};
    std::vector<size_t> outAxisPerm = {3, 2, 1, 0};
    optiling::TransposeGather::DualSideTiling directDual(4, axisSizes.data(), outAxisPerm.data(), axisSizes.size(),
                                                         optiling::TransposeGather::DST_INVALID_ALIGN_AXIS, 3, 6);
    directDual.DoTiling(256);

    EXPECT_EQ(ownedDual.totalCount_, directDual.totalCount_);
    EXPECT_EQ(ownedDual.inAxis_, directDual.inAxis_);
    EXPECT_EQ(ownedDual.outAxis_, directDual.outAxis_);
    EXPECT_EQ(ownedDual.inFactor_, directDual.inFactor_);
    EXPECT_EQ(ownedDual.outFactor_, directDual.outFactor_);
    EXPECT_GE(ownedDual.totalCount_, 1U);
    EXPECT_GE(ownedDual.inFactor_, 1U);
    EXPECT_GE(ownedDual.outFactor_, 1U);
    EXPECT_LT(ownedDual.inAxis_, axisSizes.size());
    EXPECT_LT(ownedDual.outAxis_, axisSizes.size());
}

TEST_F(TransposeGatherStrategy, model_ub_mte_and_64k_limit_checks)
{
    BoardConfig boardConfig;
    boardConfig.coreNum = 56;
    gatherut::GatherCase baseCase{"model_base", ge::DT_FLOAT, 4, {1024, 512}, {1, 0}};
    auto baseRun = RunCase(baseCase, boardConfig);
    ExpectModelOk(baseRun, "model_base");
    ASSERT_EQ(baseRun.status, TilingStatus::SUCCESS);
    gatherut::GatherPlatform baseModelPlatform;
    baseModelPlatform.coreNum = baseRun.params.coreNum;
    baseModelPlatform.ubSize = baseRun.params.ubSize;
    baseModelPlatform.ubBlock = baseRun.params.ubBlockSize;
    baseModelPlatform.vectorRegBytes = baseRun.params.vectorRegBytes;
    baseModelPlatform.subbankPeriod = baseRun.params.ubSubbankPeriod;
    baseModelPlatform.subbankStride = baseRun.params.ubSubbankStrideBytes;

    auto expectModelFailure = [&](const Transpose::TransposeGatherTilingData& mutated, const char* label) {
        gatherut::GatherModel model(mutated, baseCase, baseModelPlatform);
        gatherut::GatherCoverage coverage;
        model.Run(coverage);
        EXPECT_FALSE(model.Failures().empty()) << label;
    };
    const auto& tilingData = baseRun.tilingData;
    {
        auto mutated = tilingData;
        mutated.dataTensorSize = 0;
        expectModelFailure(mutated, "zero_data_slot");
        mutated = tilingData;
        mutated.dataTensorSize += 1;
        expectModelFailure(mutated, "unaligned_data_slot");
        mutated = tilingData;
        mutated.indexTensorSize += 1;
        expectModelFailure(mutated, "unaligned_index_slot");
        mutated = tilingData;
        mutated.dataTensorSize = static_cast<uint32_t>(
            ((boardConfig.ubSize / optiling::TransposeGather::GATHER_DATA_SLOT_COUNT) / boardConfig.ubBlock + 1) *
            boardConfig.ubBlock);
        expectModelFailure(mutated, "total_ub_overflow");
        mutated = tilingData;
        mutated.inUbInCutPos = static_cast<int8_t>(mutated.ubAxesCnt);
        expectModelFailure(mutated, "invalid_ub_cut_pos");
        mutated = tilingData;
        mutated.blkAxes[0] = 0;
        expectModelFailure(mutated, "invalid_blk_axis");
        mutated = tilingData;
        mutated.blkFactor = 0;
        expectModelFailure(mutated, "invalid_blk_factor");
        mutated = tilingData;
        mutated.outRowPitchElems = 0;
        expectModelFailure(mutated, "zero_out_pitch");
        mutated = tilingData;
        mutated.outRowPitchElems += static_cast<uint32_t>(boardConfig.ubBlock / baseCase.eleLen);
        expectModelFailure(mutated, "pitch_mismatch");
        mutated = tilingData;
        mutated.indexPhaseOffsetElems[0] = 1;
        expectModelFailure(mutated, "phase0_offset");
        mutated = tilingData;
        mutated.axis0OutDstStride = -1;
        expectModelFailure(mutated, "negative_output_stride");
        mutated = tilingData;
        mutated.axis0InSrcStride = -1;
        expectModelFailure(mutated, "negative_input_stride");
        mutated = tilingData;
        mutated.blkAxesInAOffset[0] = mutated.blkAxesInAOffset[0] * 1000000000 + 1;
        expectModelFailure(mutated, "gm_oob");
    }

    auto runLargeUb = [&](const gatherut::GatherCase& testCase, int64_t ubSize, bool max16BitIndex) {
        BoardConfig largeUbConfig = boardConfig;
        largeUbConfig.ubSize = ubSize;
        auto runResult = RunCase(testCase, largeUbConfig);
        EXPECT_TRUE(runResult.supported);
        if (runResult.status == TilingStatus::SUCCESS) {
            ExpectModelOk(runResult, testCase.id);
            gatherut::GatherPlatform modelPlatform = baseModelPlatform;
            modelPlatform.ubSize = ubSize;
            gatherut::GatherModel model(runResult.tilingData, testCase, modelPlatform);
            if (max16BitIndex) {
                EXPECT_LE(model.MaxPhaseInputUbElems(), optiling::TransposeGather::GATHER_MAX_16BIT_INDEX_ELEMS)
                    << testCase.id;
            }
            EXPECT_LE(model.MaxMteBlockCount(), optiling::TransposeGather::GATHER_MAX_DATACOPY_BLOCK_COUNT)
                << testCase.id;
        } else {
            EXPECT_EQ(runResult.status, TilingStatus::FALLBACK) << testCase.id;
        }
    };
    const int64_t megabyte = 1024 * 1024;
    runLargeUb({"large_ub_1b", ge::DT_BOOL, 1, {65536, 32}, {1, 0}}, megabyte, true);
    runLargeUb({"large_ub_2b", ge::DT_FLOAT16, 2, {65536, 16}, {1, 0}}, megabyte, true);
    runLargeUb({"large_ub_4b", ge::DT_FLOAT, 4, {131072, 16}, {1, 0}}, 2 * megabyte, false);
    runLargeUb({"large_ub_8b", ge::DT_INT64, 8, {131072, 16}, {1, 0}}, 4 * megabyte, false);
}

TEST_F(TransposeGatherStrategy, synthetic_search_paths_and_tiny_platform_fallback)
{
    auto compileInfo = MakeCompilerInfo(56, kUbSize);
    auto para = MakeDummyPara(compileInfo);
    BoardConfig boardConfig;
    boardConfig.coreNum = 56;
    // 非 SIMT 平台不触发小工作量 fallback，用于覆盖小 shape 的布局/搜索路径
    boardConfig.isSupportSimt = false;
    std::vector<gatherut::GatherCase> cases;
    for (int64_t eleLen : {1, 2, 4, 8}) {
        ge::DataType dtype = eleLen == 1 ? ge::DT_BOOL :
                                           (eleLen == 2 ? ge::DT_FLOAT16 : (eleLen == 4 ? ge::DT_FLOAT : ge::DT_INT64));
        cases.push_back({"syn2", dtype, eleLen, {64, 48}, {1, 0}});
        cases.push_back({"syn3a", dtype, eleLen, {7, 11, 13}, {0, 2, 1}});
        cases.push_back({"syn3b", dtype, eleLen, {7, 11, 13}, {1, 0, 2}});
        cases.push_back({"syn3c", dtype, eleLen, {7, 11, 13}, {1, 2, 0}});
        cases.push_back({"syn3d", dtype, eleLen, {7, 11, 13}, {2, 0, 1}});
        cases.push_back({"syn4a", dtype, eleLen, {5, 7, 11, 13}, {0, 2, 3, 1}});
        cases.push_back({"syn4b", dtype, eleLen, {5, 7, 11, 13}, {2, 3, 0, 1}});
        cases.push_back({"syn4c", dtype, eleLen, {5, 7, 11, 13}, {3, 1, 0, 2}});
        cases.push_back({"syn4d", dtype, eleLen, {5, 7, 11, 13}, {1, 3, 2, 0}});
        cases.push_back({"syn5", dtype, eleLen, {2, 3, 1000, 5, 7}, {4, 2, 0, 3, 1}});
        cases.push_back({"syn5b", dtype, eleLen, {3, 2, 11, 7, 5}, {2, 0, 4, 1, 3}});
        cases.push_back({"syn6", dtype, eleLen, {2, 3, 5, 7, 11, 13}, {5, 4, 0, 2, 1, 3}});
        cases.push_back({"syn7", dtype, eleLen, {2, 3, 2, 5, 7, 11, 13}, {6, 0, 5, 1, 3, 2, 4}});
        cases.push_back({"syn8", dtype, eleLen, {2, 2, 3, 5, 2, 7, 11, 13}, {7, 6, 0, 5, 1, 4, 2, 3}});
        cases.push_back({"tiny2", dtype, eleLen, {8, 8}, {1, 0}});
        cases.push_back({"tiny3", dtype, eleLen, {2, 3, 4}, {2, 0, 1}});
    }
    // 退化单 burst/大首轴/跨 core 混合场景：覆盖 MTE 对齐、固定点与核心门禁分支。
    for (int64_t eleLen : {1, 2, 4, 8}) {
        ge::DataType dtype = eleLen == 1 ? ge::DT_BOOL :
                                           (eleLen == 2 ? ge::DT_FLOAT16 : (eleLen == 4 ? ge::DT_FLOAT : ge::DT_INT64));
        cases.push_back({"deg3a", dtype, eleLen, {1000, 1000, 2}, {1, 2, 0}});
        cases.push_back({"deg3b", dtype, eleLen, {1000, 2, 1000}, {1, 2, 0}});
        cases.push_back({"deg5", dtype, eleLen, {1000, 2, 2, 2, 2}, {1, 2, 4, 0, 3}});
        cases.push_back({"mid3", dtype, eleLen, {1500, 7, 13}, {2, 1, 0}});
        cases.push_back({"mid4", dtype, eleLen, {400, 300, 2, 2}, {2, 1, 0, 3}});
    }
    for (const auto& testCase : cases) {
        auto runResult = RunCase(testCase, boardConfig);
        if (!runResult.supported) {
            EXPECT_EQ(runResult.status, TilingStatus::FALLBACK) << testCase.id;
            continue;
        }
        if (runResult.status == TilingStatus::SUCCESS) {
            ExpectModelOk(runResult, testCase.id);
        } else {
            EXPECT_EQ(runResult.status, TilingStatus::FALLBACK) << testCase.id;
        }
    }

    const int64_t ubSizes[] = {16, 32, 64, 128, 256, 512};
    for (int64_t eleLen : {1, 2, 4, 8}) {
        for (const auto& tinyShape : std::vector<std::pair<std::vector<int64_t>, std::vector<int64_t>>>{
                 {{8192, 128}, {1, 0}}, {{1000, 1000, 2}, {1, 2, 0}}, {{64, 48}, {1, 0}}, {{5, 7, 11}, {2, 1, 0}}}) {
            const ShapeInfo shapeInfo = MakeShape(tinyShape.first, tinyShape.second, eleLen);
            for (int64_t ubSize : ubSizes) {
                auto bundle = BuildConfiguredContext(para);
                auto tinyPlatform = MakePlatformInfo();
                tinyPlatform.ubSize = ubSize;
                tinyPlatform.isSupportSimt = false;
                optiling::TransposeGatherStrategy strategy(bundle.context, tinyPlatform, MakeOpParam(shapeInfo));
                const auto status = strategy.Execute();
                EXPECT_TRUE(status == TilingStatus::SUCCESS || status == TilingStatus::FALLBACK)
                    << "ele=" << eleLen << " ub=" << ubSize;
            }
        }
    }

    {
        auto tinyTilingPara = MakeDummyPara(compileInfo);
        tinyTilingPara.tilingDataSize_ = 1;
        auto bundle = BuildTilingContext(tinyTilingPara);
        ApplyPlatformConfig(bundle.context->GetPlatformInfo(), BoardConfig{});
        const ShapeInfo shapeInfo = MakeShape({8192, 128}, {1, 0}, 4);
        auto tinyPlatform = MakePlatformInfo();
        tinyPlatform.isSupportSimt = false;
        optiling::TransposeGatherStrategy strategy(bundle.context, tinyPlatform, MakeOpParam(shapeInfo));
        const auto status = strategy.Execute();
        EXPECT_NE(status, TilingStatus::SUCCESS);
    }

    for (int64_t coreNum : {8, 16, 32, 56, 64, 128, 256}) {
        BoardConfig coreCfg;
        coreCfg.coreNum = coreNum;
        coreCfg.isSupportSimt = false;
        for (const auto& testCase :
             std::vector<gatherut::GatherCase>{{"mix4", ge::DT_FLOAT, 4, {64, 64, 64}, {0, 2, 1}},
                                               {"mix5", ge::DT_FLOAT, 4, {8, 8, 8, 8, 8}, {4, 3, 1, 2, 0}},
                                               {"mix6", ge::DT_FLOAT, 4, {4, 6, 8, 10, 12, 14}, {5, 0, 4, 1, 3, 2}},
                                               {"mix7", ge::DT_FLOAT, 4, {300, 5, 7, 11}, {2, 3, 0, 1}},
                                               {"mix8", ge::DT_BOOL, 1, {2000, 3, 5, 7}, {3, 2, 1, 0}},
                                               {"mix9", ge::DT_INT64, 8, {40, 30, 2, 3}, {2, 0, 3, 1}}}) {
            auto runResult = RunCase(testCase, coreCfg);
            if (runResult.supported && runResult.status == TilingStatus::SUCCESS) {
                ExpectModelOk(runResult, testCase.id);
            }
        }
    }

    // 不同架构的 bank 拓扑均保持模型有效。
    for (int64_t arch : {static_cast<int64_t>(Ops::Base::DAV_3510), static_cast<int64_t>(Ops::Base::DAV_5102),
                         static_cast<int64_t>(Ops::Base::DAV_9201), static_cast<int64_t>(Ops::Base::DAV_9202)}) {
        BoardConfig archConfig = boardConfig;
        archConfig.npuArch = arch;
        const int64_t expectedStride = (arch == static_cast<int64_t>(Ops::Base::DAV_9201) ||
                                        arch == static_cast<int64_t>(Ops::Base::DAV_9202)) ?
                                           16 :
                                           8;
        for (const auto& testCase :
             std::vector<gatherut::GatherCase>{{"bank3a", ge::DT_FLOAT, 4, {3, 5, 7}, {0, 2, 1}},
                                               {"bank3b", ge::DT_FLOAT, 4, {3, 5, 7}, {2, 0, 1}},
                                               {"bank4", ge::DT_FLOAT, 4, {3, 5, 7, 11}, {0, 2, 3, 1}}}) {
            auto runResult = RunCase(testCase, archConfig);
            if (runResult.supported && runResult.status == TilingStatus::SUCCESS) {
                ExpectModelOk(runResult, testCase.id);
                EXPECT_EQ(runResult.params.ubSubbankStrideBytes, expectedStride) << testCase.id;
            }
        }
    }
}

TEST_F(TransposeGatherStrategy, large_axis_platform_layouts)
{
    BoardConfig boardConfig;
    boardConfig.coreNum = 56;
    struct BigCase {
        const char* id;
        int64_t eleLen;
        ge::DataType dtype;
        std::vector<int64_t> shape;
        std::vector<int64_t> perm;
        int64_t ubSize;
    };
    const int64_t megabyte = 1024 * 1024;
    const std::vector<BigCase> bigCases = {
        {"bc3a", 4, ge::DT_FLOAT, {70000, 2, 32}, {0, 2, 1}, 2 * megabyte},
        {"bc3b", 4, ge::DT_FLOAT, {70000, 2, 32}, {1, 2, 0}, 2 * megabyte},
        {"bc3c", 4, ge::DT_FLOAT, {70000, 2, 32}, {2, 0, 1}, 2 * megabyte},
        {"bc3d", 4, ge::DT_FLOAT, {70000, 2, 32}, {2, 1, 0}, 2 * megabyte},
        {"bc3e", 8, ge::DT_INT64, {70000, 2, 32}, {1, 2, 0}, 4 * megabyte},
        {"bc3f", 8, ge::DT_INT64, {32, 2, 70000}, {1, 0, 2}, 4 * megabyte},
        {"bc4a", 4, ge::DT_FLOAT, {70000, 4, 3, 2}, {1, 2, 3, 0}, 2 * megabyte},
        {"bc4b", 4, ge::DT_FLOAT, {70000, 4, 3, 2}, {2, 0, 3, 1}, 2 * megabyte},
        {"bc4c", 4, ge::DT_FLOAT, {70000, 4, 3, 2}, {3, 1, 0, 2}, 2 * megabyte},
        {"bc4d", 8, ge::DT_INT64, {4, 3, 2, 70000}, {2, 1, 0, 3}, 4 * megabyte},
        {"bc2a", 4, ge::DT_FLOAT, {70000, 2}, {1, 0}, 2 * megabyte},
        {"bc2b", 8, ge::DT_INT64, {2, 70000}, {1, 0}, 4 * megabyte},
    };
    for (const auto& testCase : bigCases) {
        BoardConfig bigConfig = boardConfig;
        bigConfig.ubSize = testCase.ubSize;
        gatherut::GatherCase gatherCase{testCase.id, testCase.dtype, testCase.eleLen, testCase.shape, testCase.perm};
        auto runResult = RunCase(gatherCase, bigConfig);
        if (runResult.supported && runResult.status == TilingStatus::SUCCESS) {
            ExpectModelOk(runResult, testCase.id);
        }
    }
}

TEST_F(TransposeGatherStrategy, large_axis_over_uint32)
{
    BoardConfig boardConfig;
    boardConfig.coreNum = 56;
    auto compileInfo = MakeCompilerInfo(boardConfig.coreNum, boardConfig.ubSize);
    auto para = MakeDummyPara(compileInfo);
    for (int64_t axisLen : {4294967296LL, 5000000000LL}) {
        auto bundle = BuildConfiguredContext(para, boardConfig);
        auto platformInfo = MakePlatformInfo();
        platformInfo.coreNum = boardConfig.coreNum;
        platformInfo.ubSize = boardConfig.ubSize;
        platformInfo.cacheLineSize = boardConfig.cacheLine;
        platformInfo.ubBlockSize = boardConfig.ubBlock;
        platformInfo.vRegSize = boardConfig.vectorRegBytes;
        const ShapeInfo shapeInfo = MakeShape({axisLen, 2}, {1, 0}, 1);
        optiling::TransposeGatherStrategy strategy(bundle.context, platformInfo, MakeOpParam(shapeInfo));
        ASSERT_TRUE(strategy.IsSupport()) << axisLen;
        ASSERT_EQ(strategy.Execute(), TilingStatus::SUCCESS) << axisLen;
        const auto* data = GetTilingData<Transpose::TransposeGatherTilingData>(bundle.context);
        ASSERT_NE(data, nullptr) << axisLen;
        EXPECT_EQ(data->inUbCutAxisSize, axisLen) << axisLen;
        EXPECT_EQ(data->outUbCutAxisSize, axisLen) << axisLen;
        EXPECT_GT(data->inUbCutAxisFactor, 1) << axisLen;
        EXPECT_GT(data->outUbCutAxisFactor, 1) << axisLen;
        int64_t totalBlocks = 1;
        for (int8_t axisIndex = 0; axisIndex < data->blkAxesCnt; ++axisIndex) {
            totalBlocks *= data->blkAxes[axisIndex];
        }
        EXPECT_GE(static_cast<int64_t>(data->inUbCutAxisFactor) * totalBlocks, axisLen) << axisLen;
        EXPECT_LT(totalBlocks, 1000000) << axisLen;
    }
}

TEST_F(TransposeGatherStrategy, grid_candidate_overflow_large_axis)
{
    BoardConfig boardConfig;
    boardConfig.coreNum = 56;
    auto compileInfo = MakeCompilerInfo(boardConfig.coreNum, boardConfig.ubSize);
    auto para = MakeDummyPara(compileInfo);
    const int64_t axisLen = 6100000000LL;
    auto bundle = BuildConfiguredContext(para, boardConfig);
    auto platformInfo = MakePlatformInfo();
    platformInfo.coreNum = boardConfig.coreNum;
    platformInfo.ubSize = boardConfig.ubSize;
    platformInfo.cacheLineSize = boardConfig.cacheLine;
    platformInfo.ubBlockSize = boardConfig.ubBlock;
    platformInfo.vRegSize = boardConfig.vectorRegBytes;
    const ShapeInfo shapeInfo = MakeShape({axisLen, 2}, {1, 0}, 1);
    optiling::TransposeGatherStrategy strategy(bundle.context, platformInfo, MakeOpParam(shapeInfo));
    EXPECT_TRUE(strategy.IsSupport());
    const auto status = strategy.Execute();
    ASSERT_TRUE(status == TilingStatus::SUCCESS || status == TilingStatus::FALLBACK);
    if (status == TilingStatus::SUCCESS) {
        const auto* data = GetTilingData<Transpose::TransposeGatherTilingData>(bundle.context);
        ASSERT_NE(data, nullptr);
        EXPECT_GT(data->inUbCutAxisFactor, 0);
        EXPECT_GT(data->outUbCutAxisFactor, 0);
        EXPECT_LE(data->inUbCutAxisFactor, axisLen);
        EXPECT_LE(data->outUbCutAxisFactor, axisLen);
        EXPECT_GT(data->dataTensorSize, 0U);
        EXPECT_EQ(data->dataTensorSize % boardConfig.ubBlock, 0U);
        EXPECT_GT(data->indexTensorSize, 0U);
        EXPECT_EQ(data->indexTensorSize % boardConfig.ubBlock, 0U);
        EXPECT_GT(data->outRowPitchElems, 0U);
        EXPECT_GE(data->ubAxesCnt, 1);
        for (int8_t axisIndex = 0; axisIndex < data->ubAxesCnt; ++axisIndex) {
            EXPECT_GT(data->inUbAxes[axisIndex], 0) << axisIndex;
            EXPECT_GT(data->outUbAxes[axisIndex], 0) << axisIndex;
        }
        EXPECT_GT(data->blkFactor, 0);
        EXPECT_GE(data->blkTailFactor, 0);
    }
}

TEST_F(TransposeGatherStrategy, layout_resource_gate_ub_limits)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    const ShapeInfo shapeInfo = MakeShape({3, 5}, {1, 0}, 4);
    auto bundle = BuildConfiguredContext(para);
    optiling::TransposeGatherStrategy strategy(bundle.context, MakePlatformInfo(), MakeOpParam(shapeInfo));
    optiling::TransposeGather::AxisSet axisSet;
    axisSet.axisCount = 0;
    axisSet.eleLen = 8;
    optiling::TransposeGather::UbSplitInfo ubLayout;
    ubLayout.ubAxesCnt = 1;
    ubLayout.inUbInCutPos = 0;
    ubLayout.inUbOutCutPos = 0;
    ubLayout.outUbInCutPos = 0;
    ubLayout.outUbOutCutPos = 0;
    ubLayout.inUbAxes[0] = 1;
    ubLayout.outUbAxes[0] = 1;
    optiling::TransposeGather::CandidateMetrics metrics{};
    uint8_t failStage = optiling::TransposeGather::GATHER_STAGE_NONE;
    EXPECT_FALSE(TestPeer::CheckLayoutResourceGates(strategy, axisSet, ubLayout, 8, 1, 1LL << 57, 8, 100, 4, metrics,
                                                    failStage));
    EXPECT_EQ(failStage, optiling::TransposeGather::GATHER_STAGE_OUTPUT_UB);
    metrics = optiling::TransposeGather::CandidateMetrics{};
    failStage = optiling::TransposeGather::GATHER_STAGE_NONE;
    EXPECT_FALSE(
        TestPeer::CheckLayoutResourceGates(strategy, axisSet, ubLayout, 8, 1, 10, 8, 100, 4, metrics, failStage));
    EXPECT_EQ(failStage, optiling::TransposeGather::GATHER_STAGE_OUTPUT_UB);
}

TEST_F(TransposeGatherStrategy, platform_params_safe_arithmetic)
{
    optiling::TransposeGather::GatherPlatformParams extreme;
    extreme.ubSubbankPeriod = std::numeric_limits<int64_t>::max() / 2;
    extreme.ubSubbankStrideBytes = 4;
    EXPECT_GT(extreme.BankPeriod(), 0);
    EXPECT_EQ(extreme.BankPeriod(), std::numeric_limits<int64_t>::max());
    extreme.ubSubbankPeriod = std::numeric_limits<int64_t>::max() / 4;
    extreme.ubSubbankStrideBytes = 8;
    EXPECT_GT(extreme.BankPeriod(), 0);
    EXPECT_EQ(extreme.BankPeriod(), std::numeric_limits<int64_t>::max());
    extreme.ubSubbankPeriod = std::numeric_limits<int64_t>::max();
    extreme.ubSubbankStrideBytes = std::numeric_limits<int64_t>::max();
    EXPECT_EQ(extreme.BankPeriod(), std::numeric_limits<int64_t>::max());

    optiling::TransposeGather::GatherPlatformParams lineParams;
    lineParams.cacheLineSize = std::numeric_limits<int64_t>::max();
    lineParams.ubBlockSize = 32;
    EXPECT_GT(lineParams.OutWriteLineBytes(), 0);
    EXPECT_EQ(lineParams.OutWriteLineBytes(), std::numeric_limits<int64_t>::max());
    lineParams.cacheLineSize = std::numeric_limits<int64_t>::max() / 2;
    EXPECT_GT(lineParams.OutWriteLineBytes(), 0);
    for (int64_t eleLen : {1, 2, 4, 8}) {
        EXPECT_GT(lineParams.OutLineElems(eleLen), 0) << eleLen;
    }
    lineParams.cacheLineSize = 256;
    lineParams.vectorRegBytes = std::numeric_limits<int64_t>::max() / 2;
    for (int64_t eleLen : {1, 2, 4, 8}) {
        EXPECT_GT(lineParams.VregDataElems(eleLen), 0) << eleLen;
    }
    EXPECT_GT(lineParams.VregIndexElems(2), 0);
}

TEST_F(TransposeGatherStrategy, odd_row_pitch_ub_alignment)
{
    BoardConfig boardConfig;
    boardConfig.coreNum = 56;
    auto compileInfo = MakeCompilerInfo(boardConfig.coreNum, boardConfig.ubSize);
    auto para = MakeDummyPara(compileInfo);
    auto bundle = BuildConfiguredContext(para, boardConfig);
    const ShapeInfo shapeInfo = MakeShape({8192, 128}, {1, 0}, 4);
    optiling::TransposeGatherStrategy strategy(bundle.context, MakePlatformInfo(), MakeOpParam(shapeInfo));
    ASSERT_TRUE(strategy.IsSupport());
    const auto status = strategy.Execute();
    ASSERT_TRUE(status == TilingStatus::SUCCESS || status == TilingStatus::FALLBACK);
    const int64_t elemPerBlock = boardConfig.ubBlock / 4;
    const int64_t pitch = TestPeer::CalcBudgetAwareRowPitch(strategy, 8, 1, 1, 4, elemPerBlock, 100000);
    EXPECT_GT(pitch, 0);
    EXPECT_EQ(pitch % elemPerBlock, 0) << "pitch=" << pitch;
    const int64_t tightPitch = TestPeer::CalcBudgetAwareRowPitch(strategy, 8, 1, 1, 4, elemPerBlock, 8 * 4);
    EXPECT_EQ(tightPitch, 8);
    // 默认架构（stride=8，bankPeriod=512）：行距字节为 bank 半周期整数倍时走奇数对齐。
    EXPECT_EQ(TestPeer::CalcBudgetAwareRowPitch(strategy, 256, 1, 1, 4, elemPerBlock, 100000), 320);
    // DAV_9201/9202：同样触发奇数对齐。
    for (int64_t arch : {static_cast<int64_t>(Ops::Base::DAV_9201), static_cast<int64_t>(Ops::Base::DAV_9202)}) {
        auto archBundle = BuildConfiguredContext(para, boardConfig);
        auto archPlatform = MakePlatformInfo(arch);
        archPlatform.coreNum = boardConfig.coreNum;
        archPlatform.ubSize = boardConfig.ubSize;
        archPlatform.cacheLineSize = boardConfig.cacheLine;
        archPlatform.ubBlockSize = boardConfig.ubBlock;
        archPlatform.vRegSize = boardConfig.vectorRegBytes;
        optiling::TransposeGatherStrategy archStrategy(archBundle.context, archPlatform, MakeOpParam(shapeInfo));
        ASSERT_TRUE(archStrategy.IsSupport());
        (void)archStrategy.Execute();
        EXPECT_EQ(TestPeer::CalcBudgetAwareRowPitch(archStrategy, 512, 1, 1, 4, elemPerBlock, 100000), 640);
    }
    BoardConfig nonSimtConfig = boardConfig;
    nonSimtConfig.isSupportSimt = false;
    for (const auto& testCase :
         std::vector<gatherut::GatherCase>{{"bank3a_align", ge::DT_FLOAT, 4, {3, 5, 7}, {0, 2, 1}},
                                           {"bank3b_align", ge::DT_FLOAT, 4, {3, 5, 7}, {2, 0, 1}},
                                           {"bank4_align", ge::DT_FLOAT, 4, {3, 5, 7, 11}, {0, 2, 3, 1}},
                                           {"bank2_align", ge::DT_FLOAT, 4, {8, 16}, {1, 0}}}) {
        auto runResult = RunCase(testCase, nonSimtConfig);
        if (runResult.supported && runResult.status == TilingStatus::SUCCESS) {
            ExpectModelOk(runResult, testCase.id);
            EXPECT_EQ(runResult.tilingData.outRowPitchElems % elemPerBlock, 0U) << testCase.id;
        }
    }
}

TEST_F(TransposeGatherStrategy, rank_score_saturation_and_huge_total_elements)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    {
        const ShapeInfo shapeInfo = MakeShape({8192, 128}, {1, 0}, 4);
        auto bundle = BuildConfiguredContext(para);
        optiling::TransposeGatherStrategy strategy(bundle.context, MakePlatformInfo(), MakeOpParam(shapeInfo));
        optiling::TransposeGather::CandidateMetrics metrics{};
        metrics.totalBlocks = std::numeric_limits<int64_t>::max() / 4;
        metrics.usedCores = 1;
        metrics.phaseCount = 1;
        metrics.tileBytes = 1024;
        TestPeer::CalcRankScore(strategy, 1, 56, 1, metrics);
        EXPECT_GE(metrics.rawRankScore, 0);
        EXPECT_GE(metrics.rankScore, 0);
        EXPECT_GE(metrics.legacyRankScore, 0);
        EXPECT_NE(metrics.rawRankScore, std::numeric_limits<int64_t>::min());
    }
    {
        BoardConfig boardConfig;
        boardConfig.coreNum = 56;
        auto bigCompileInfo = MakeCompilerInfo(boardConfig.coreNum, boardConfig.ubSize);
        auto bigPara = MakeDummyPara(bigCompileInfo);
        const int64_t axisLen = 3037000499LL;
        auto bundle = BuildConfiguredContext(bigPara, boardConfig);
        auto platformInfo = MakePlatformInfo();
        platformInfo.coreNum = boardConfig.coreNum;
        platformInfo.ubSize = boardConfig.ubSize;
        platformInfo.cacheLineSize = boardConfig.cacheLine;
        platformInfo.ubBlockSize = boardConfig.ubBlock;
        platformInfo.vRegSize = boardConfig.vectorRegBytes;
        const ShapeInfo shapeInfo = MakeShape({axisLen, axisLen}, {1, 0}, 1);
        optiling::TransposeGatherStrategy strategy(bundle.context, platformInfo, MakeOpParam(shapeInfo));
        EXPECT_TRUE(strategy.IsSupport());
        const auto status = strategy.Execute();
        ASSERT_TRUE(status == TilingStatus::SUCCESS || status == TilingStatus::FALLBACK);
        if (status == TilingStatus::SUCCESS) {
            const auto* data = GetTilingData<Transpose::TransposeGatherTilingData>(bundle.context);
            ASSERT_NE(data, nullptr);
            EXPECT_GT(data->dataTensorSize, 0U);
            EXPECT_GT(data->indexTensorSize, 0U);
            EXPECT_GT(data->inUbCutAxisFactor, 0);
            EXPECT_GT(data->outUbCutAxisFactor, 0);
            EXPECT_GT(data->outRowPitchElems, 0U);
            EXPECT_GT(data->blkFactor, 0);
            const auto& metrics = TestPeer::GetLastMetrics(strategy);
            EXPECT_GE(metrics.rawRankScore, 0);
            EXPECT_GE(metrics.rankScore, 0);
            EXPECT_GE(metrics.legacyRankScore, 0);
        }
    }
}

TEST_F(TransposeGatherStrategy, grow_factor_uint32_boundary_no_wrap)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    const ShapeInfo shapeInfo = MakeShape({3, 5}, {1, 0}, 4);
    auto bundle = BuildConfiguredContext(para);
    optiling::TransposeGatherStrategy strategy(bundle.context, MakePlatformInfo(), MakeOpParam(shapeInfo));
    optiling::TransposeGather::AxisSet axisSet;
    axisSet.axisCount = 2;
    axisSet.eleLen = 4;
    axisSet.elemPerBlock = 8;
    axisSet.curInAxis = 1;
    axisSet.curOutAxis = 0;
    axisSet.sameCutAxis = false;
    axisSet.ubAxesCnt = 2;
    axisSet.axisAtPos = {0, 1};
    axisSet.outOrdered = {1, 0};
    axisSet.outPosOfAxis[0] = 1;
    axisSet.outPosOfAxis[1] = 0;
    axisSet.inAxisSize = 5;
    axisSet.outAxisSize = 3;
    const uint32_t high = std::numeric_limits<uint32_t>::max();
    const uint32_t result = TestPeer::MaxFeasibleGrowFactor(strategy, axisSet, false, 1000, 1, high - 1, true, high,
                                                            1000, 1);
    EXPECT_GE(result, 1U);
    EXPECT_LE(result, high);
}

TEST_F(TransposeGatherStrategy, uint16_kernel_vf_gate_and_large_ub)
{
    BoardConfig boardConfig;
    boardConfig.coreNum = 56;
    const int64_t megabyte = 1024 * 1024;
    for (int64_t ubSize : {megabyte, 4 * megabyte, 64 * megabyte}) {
        BoardConfig largeUbConfig = boardConfig;
        largeUbConfig.ubSize = ubSize;
        largeUbConfig.isSupportSimt = false;
        for (const auto& testCase :
             std::vector<gatherut::GatherCase>{{"u16_multi3", ge::DT_FLOAT, 4, {70000, 3, 2}, {2, 1, 0}},
                                               {"u16_multi4", ge::DT_BOOL, 1, {65536, 2, 2, 2}, {3, 2, 1, 0}},
                                               {"u16_bigout", ge::DT_BOOL, 1, {20000000, 2}, {1, 0}},
                                               {"u16_bigout4", ge::DT_FLOAT, 4, {40000000, 2}, {1, 0}}}) {
            auto runResult = RunCase(testCase, largeUbConfig);
            if (!runResult.supported) {
                continue;
            }
            if (runResult.status == TilingStatus::SUCCESS) {
                const auto& tilingData = runResult.tilingData;
                for (int8_t pos = 0;
                     pos < tilingData.outUbOutCutPos && pos < optiling::TransposeGather::GATHER_MAX_COPY_LOOP_LEVELS;
                     ++pos) {
                    EXPECT_LE(tilingData.outUbAxes[pos], optiling::TransposeGather::GATHER_MAX_DATACOPY_BLOCK_COUNT)
                        << testCase.id << " pos=" << static_cast<int>(pos);
                }
                EXPECT_TRUE(ExpectUint16BurstLoops(tilingData, testCase.eleLen, runResult.params, testCase.id));
                uint64_t totalBlocks = 1;
                for (int8_t axisIndex = 0; axisIndex < tilingData.blkAxesCnt; ++axisIndex) {
                    totalBlocks *= static_cast<uint64_t>(tilingData.blkAxes[axisIndex]);
                }
                if (totalBlocks <= 100000U) {
                    ExpectModelOk(runResult, testCase.id);
                }
            } else {
                EXPECT_EQ(runResult.status, TilingStatus::FALLBACK) << testCase.id;
            }
        }
    }
}

TEST_F(TransposeGatherStrategy, gm_stride_64bit_roundtrip_and_truncation_detection)
{
    BoardConfig boardConfig;
    boardConfig.coreNum = 56;
    auto compileInfo = MakeCompilerInfo(boardConfig.coreNum, boardConfig.ubSize);
    auto para = MakeDummyPara(compileInfo);
    auto runHugeCase = [&](const gatherut::GatherCase& testCase) {
        auto bundle = BuildConfiguredContext(para, boardConfig);
        auto platformInfo = MakePlatformInfo();
        platformInfo.coreNum = boardConfig.coreNum;
        platformInfo.ubSize = boardConfig.ubSize;
        platformInfo.cacheLineSize = boardConfig.cacheLine;
        platformInfo.ubBlockSize = boardConfig.ubBlock;
        platformInfo.vRegSize = boardConfig.vectorRegBytes;
        const ShapeInfo shapeInfo = MakeShape(testCase.shape, testCase.perm, testCase.eleLen);
        optiling::TransposeGatherStrategy strategy(bundle.context, platformInfo, MakeOpParam(shapeInfo));
        EXPECT_TRUE(strategy.IsSupport()) << testCase.id;
        EXPECT_EQ(strategy.Execute(), TilingStatus::SUCCESS) << testCase.id;
        const auto* data = GetTilingData<Transpose::TransposeGatherTilingData>(bundle.context);
        EXPECT_NE(data, nullptr) << testCase.id;
        optiling::TransposeGather::GatherPlatformParams params = TestPeer::GetResolvedPlatformParams(strategy);
        gatherut::GatherPlatform modelPlatform;
        modelPlatform.coreNum = params.coreNum;
        modelPlatform.ubSize = params.ubSize;
        modelPlatform.ubBlock = params.ubBlockSize;
        modelPlatform.vectorRegBytes = params.vectorRegBytes;
        modelPlatform.subbankPeriod = params.ubSubbankPeriod;
        modelPlatform.subbankStride = params.ubSubbankStrideBytes;
        return std::make_tuple(*data, modelPlatform);
    };

    {
        const gatherut::GatherCase inStrideCase{
            "gm_in_stride_64", ge::DT_BOOL, 1, {2, 5000000000LL, 3, 4}, {1, 3, 0, 2}};
        auto result = runHugeCase(inStrideCase);
        const auto& tilingData = std::get<0>(result);
        const auto& modelPlatform = std::get<1>(result);
        const int64_t expectedAxis0Stride = 5000000000LL * 3LL * 4LL;
        EXPECT_GT(tilingData.axis0InSrcStride, static_cast<int64_t>(UINT32_MAX));
        EXPECT_EQ(tilingData.axis0InSrcStride, expectedAxis0Stride);
        EXPECT_EQ(tilingData.axis0InSrcStride * inStrideCase.eleLen, expectedAxis0Stride);
        gatherut::GatherModel model(tilingData, inStrideCase, modelPlatform);
        model.ValidateLayoutOnly();
        EXPECT_TRUE(model.Failures().empty()) << (model.Failures().empty() ? "" : model.Failures().front());

        auto truncated = tilingData;
        truncated.axis0InSrcStride = static_cast<int64_t>(static_cast<uint32_t>(tilingData.axis0InSrcStride));
        gatherut::GatherModel truncatedModel(truncated, inStrideCase, modelPlatform);
        truncatedModel.ValidateLayoutOnly();
        EXPECT_FALSE(truncatedModel.Failures().empty());
    }
    {
        const gatherut::GatherCase outStrideCase{"gm_out_stride_64", ge::DT_BOOL, 1, {5000000000LL, 2}, {1, 0}};
        auto result = runHugeCase(outStrideCase);
        const auto& tilingData = std::get<0>(result);
        const auto& modelPlatform = std::get<1>(result);
        const int64_t maxOutStride = std::max(
            {tilingData.axis0OutDstStride, tilingData.axis1OutDstStride, tilingData.axis2OutDstStride});
        EXPECT_GT(maxOutStride, static_cast<int64_t>(UINT32_MAX));
        gatherut::GatherModel model(tilingData, outStrideCase, modelPlatform);
        model.ValidateLayoutOnly();
        EXPECT_TRUE(model.Failures().empty()) << (model.Failures().empty() ? "" : model.Failures().front());
        auto truncated = tilingData;
        if (truncated.axis0OutDstStride > static_cast<int64_t>(UINT32_MAX)) {
            truncated.axis0OutDstStride = static_cast<int64_t>(static_cast<uint32_t>(truncated.axis0OutDstStride));
        } else if (truncated.axis1OutDstStride > static_cast<int64_t>(UINT32_MAX)) {
            truncated.axis1OutDstStride = static_cast<int64_t>(static_cast<uint32_t>(truncated.axis1OutDstStride));
        } else {
            truncated.axis2OutDstStride = static_cast<int64_t>(static_cast<uint32_t>(truncated.axis2OutDstStride));
        }
        gatherut::GatherModel truncatedModel(truncated, outStrideCase, modelPlatform);
        truncatedModel.ValidateLayoutOnly();
        EXPECT_FALSE(truncatedModel.Failures().empty());
    }
}

TEST_F(TransposeGatherStrategy, rowpad_row_stride_64bit_gate)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    const ShapeInfo shapeInfo = MakeShape({3, 5}, {1, 0}, 4);
    auto bundle = BuildConfiguredContext(para);
    optiling::TransposeGatherStrategy strategy(bundle.context, MakePlatformInfo(), MakeOpParam(shapeInfo));
    optiling::TransposeGather::AxisSet axisSet;
    axisSet.axisCount = 2;
    axisSet.eleLen = 4;
    axisSet.elemPerBlock = 8;
    axisSet.curInAxis = 0;
    axisSet.curOutAxis = 1;
    axisSet.sameCutAxis = false;
    axisSet.ubAxesCnt = 2;
    axisSet.axisAtPos = {0, 1};
    axisSet.outOrdered = {1, 0};
    axisSet.outPosOfAxis[0] = 1;
    axisSet.outPosOfAxis[1] = 0;
    optiling::TransposeGather::UbSplitInfo baseUb;
    baseUb.ubAxesCnt = 2;
    baseUb.inUbInCutPos = 1;
    baseUb.inUbOutCutPos = 0;
    baseUb.outUbInCutPos = 0;
    baseUb.outUbOutCutPos = 1;
    baseUb.inUbAxes[0] = 2;
    baseUb.inUbAxes[1] = 4;
    baseUb.outUbAxes[0] = 1;
    baseUb.outUbAxes[1] = 1;
    baseUb.ubPerm[0] = 1;
    baseUb.ubPerm[1] = 0;
    baseUb.inRowPadElems = 1;
    baseUb.inRowPadRowSrcStride = 4;

    auto runGate = [&](int64_t rowStride) {
        auto ub = baseUb;
        ub.inRowPadRowSrcStride = rowStride;
        optiling::TransposeGather::CandidateMetrics metrics{};
        uint8_t failStage = optiling::TransposeGather::GATHER_STAGE_NONE;
        const bool ok = TestPeer::CheckLayoutResourceGates(strategy, axisSet, ub, 64, 16, 1, 8, 256, 256, metrics,
                                                           failStage);
        return std::make_pair(ok, failStage);
    };
    auto okResult = runGate(4);
    EXPECT_TRUE(okResult.first);
    EXPECT_EQ(okResult.second, optiling::TransposeGather::GATHER_STAGE_NONE);
    // 行距超过 UINT32（arch35 int64 跨步）仍合法。
    auto bigStrideResult = runGate(5000000000LL);
    EXPECT_TRUE(bigStrideResult.first);
    EXPECT_EQ(bigStrideResult.second, optiling::TransposeGather::GATHER_STAGE_NONE);
    // 行距小于最内轴元素数（行字节差为负）被门禁拦截。
    auto undersizedResult = runGate(3);
    EXPECT_FALSE(undersizedResult.first);
    EXPECT_EQ(undersizedResult.second, optiling::TransposeGather::GATHER_STAGE_MTE_GATE);
    // 跨步乘元素字节溢出 int64 被门禁拦截。
    auto overflowResult = runGate(std::numeric_limits<int64_t>::max() / 2);
    EXPECT_FALSE(overflowResult.first);
    EXPECT_EQ(overflowResult.second, optiling::TransposeGather::GATHER_STAGE_MTE_GATE);
}

TEST_F(TransposeGatherStrategy, ub_copy_param_alignment_gate)
{
    // UB 侧 copy 参数对齐门禁：数据槽基址（effectiveBudget）、输出行距、rowPad 行宽须按 UB block 对齐。
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    const ShapeInfo shapeInfo = MakeShape({3, 5}, {1, 0}, 4);
    auto bundle = BuildConfiguredContext(para);
    optiling::TransposeGatherStrategy strategy(bundle.context, MakePlatformInfo(), MakeOpParam(shapeInfo));
    strategy.platformParams_ = TestPeer::ResolvePlatformParams(strategy);
    optiling::TransposeGather::AxisSet axisSet;
    axisSet.axisCount = 2;
    axisSet.eleLen = 4;
    axisSet.elemPerBlock = 8;
    axisSet.curInAxis = 0;
    axisSet.curOutAxis = 1;
    axisSet.sameCutAxis = false;
    axisSet.ubAxesCnt = 2;
    axisSet.axisAtPos = {0, 1};
    axisSet.outOrdered = {1, 0};
    axisSet.outPosOfAxis[0] = 1;
    axisSet.outPosOfAxis[1] = 0;
    optiling::TransposeGather::UbSplitInfo baseUb;
    baseUb.ubAxesCnt = 2;
    baseUb.inUbInCutPos = 1;
    baseUb.inUbOutCutPos = 0;
    baseUb.outUbInCutPos = 0;
    baseUb.outUbOutCutPos = 1;
    baseUb.inUbAxes[0] = 2;
    baseUb.inUbAxes[1] = 4;
    baseUb.outUbAxes[0] = 1;
    baseUb.outUbAxes[1] = 1;
    baseUb.ubPerm[0] = 1;
    baseUb.ubPerm[1] = 0;

    auto runGate = [&](const optiling::TransposeGather::UbSplitInfo& ub, int64_t pitch, int64_t effectiveBudget) {
        optiling::TransposeGather::CandidateMetrics metrics{};
        uint8_t failStage = optiling::TransposeGather::GATHER_STAGE_NONE;
        const bool ok = TestPeer::CheckLayoutResourceGates(strategy, axisSet, ub, 64, 16, 1, pitch, effectiveBudget,
                                                           256, metrics, failStage);
        return std::make_pair(ok, failStage);
    };
    auto okResult = runGate(baseUb, 8, 256);
    EXPECT_TRUE(okResult.first);
    EXPECT_EQ(okResult.second, optiling::TransposeGather::GATHER_STAGE_NONE);
    // 数据槽基址（由 effectiveBudget 推算）未按 32B 对齐：kernel LocalTensor 槽基址会失配。
    auto budgetResult = runGate(baseUb, 8, 100);
    EXPECT_FALSE(budgetResult.first);
    EXPECT_EQ(budgetResult.second, optiling::TransposeGather::GATHER_STAGE_MTE_GATE);
    // 输出行距未按 UB block 对齐：kernel 以 block 为单位换算 srcStride 会截断。
    auto pitchResult = runGate(baseUb, 7, 256);
    EXPECT_FALSE(pitchResult.first);
    EXPECT_EQ(pitchResult.second, optiling::TransposeGather::GATHER_STAGE_MTE_GATE);
    // rowPad 后行宽 (cols + pad) * eleLen 未按 32B 对齐。
    auto badPadUb = baseUb;
    badPadUb.inRowPadElems = 1;
    badPadUb.inRowPadRowSrcStride = 4;
    auto badPadResult = runGate(badPadUb, 8, 256);
    EXPECT_FALSE(badPadResult.first);
    EXPECT_EQ(badPadResult.second, optiling::TransposeGather::GATHER_STAGE_MTE_GATE);
    // rowPad 后行宽按 32B 对齐时通过。
    auto goodPadUb = baseUb;
    goodPadUb.inRowPadElems = 4;
    goodPadUb.inRowPadRowSrcStride = 4;
    auto goodPadResult = runGate(goodPadUb, 8, 256);
    EXPECT_TRUE(goodPadResult.first);
    EXPECT_EQ(goodPadResult.second, optiling::TransposeGather::GATHER_STAGE_NONE);
}

TEST_F(TransposeGatherStrategy, gm_offset_non_32b_aligned_is_legal)
{
    // DataCopyPad 支持非 32B 对齐的 GM 起始偏移：退化单 burst 布局下块级 GM 偏移非 32B 对齐同样合法，
    // 不再作为门禁或排序项（仅 UB 侧 copy 参数要求 block 对齐，见 ub_copy_param_alignment_gate）。
    BoardConfig boardConfig;
    boardConfig.isSupportSimt = false;
    const std::vector<gatherut::GatherCase> cases = {
        {"gm_unaligned_f32", ge::DT_FLOAT, 4, {100000, 3, 5}, {0, 2, 1}},
        {"gm_unaligned_i64", ge::DT_INT64, 8, {100000, 3, 5}, {0, 2, 1}},
    };
    bool sawDegenerateUnaligned = false;
    for (const auto& testCase : cases) {
        auto runResult = RunCase(testCase, boardConfig);
        ASSERT_EQ(runResult.status, TilingStatus::SUCCESS) << testCase.id;
        ExpectModelOk(runResult, testCase.id);
        const auto& tilingData = runResult.tilingData;
        const bool degenerate = (tilingData.inUbInCutPos == 0 && tilingData.outUbOutCutPos == 0);
        int64_t totalBlocks = 1;
        for (int8_t axisIndex = 0; axisIndex < tilingData.blkAxesCnt; ++axisIndex) {
            totalBlocks *= tilingData.blkAxes[axisIndex];
        }
        bool anyUnaligned = false;
        for (int64_t blk = 0; blk < totalBlocks && !anyUnaligned; ++blk) {
            int64_t inAddr = 0;
            int64_t outAddr = 0;
            for (int8_t axisIndex = 0; axisIndex < tilingData.blkAxesCnt; ++axisIndex) {
                int64_t axisOffset = 1;
                for (int8_t inner = static_cast<int8_t>(axisIndex + 1); inner < tilingData.blkAxesCnt; ++inner) {
                    axisOffset *= tilingData.blkAxes[inner];
                }
                const int64_t coord = (blk / axisOffset) % tilingData.blkAxes[axisIndex];
                inAddr += coord * tilingData.blkAxesInAOffset[axisIndex];
                outAddr += coord * tilingData.blkAxesOutAOffset[axisIndex];
            }
            if ((inAddr * testCase.eleLen) % kUbBlockSize != 0 || (outAddr * testCase.eleLen) % kUbBlockSize != 0) {
                anyUnaligned = true;
            }
        }
        if (degenerate && anyUnaligned) {
            sawDegenerateUnaligned = true;
        }
    }
    EXPECT_TRUE(sawDegenerateUnaligned)
        << "expected at least one degenerate single-burst layout with non-32B-aligned GM block offset";
}

TEST_F(TransposeGatherStrategy, exact_bank_mode_search_and_selection)
{
    BoardConfig boardConfig;
    boardConfig.coreNum = 56;
    gatherut::GatherCase testCase{"exact_bank", ge::DT_FLOAT, 4, {8192, 128}, {1, 0}};
    auto normalResult = RunCase(testCase, boardConfig);
    ExpectModelOk(normalResult, "exact_bank_normal");

    // 强制 exact 模式（关闭 burst 采样）重跑：应同样成功、模型校验通过且结果确定。
    auto firstExact = RunCase(testCase, boardConfig, true);
    ExpectModelOk(firstExact, "exact_bank_exact_first");
    auto secondExact = RunCase(testCase, boardConfig, true);
    ExpectModelOk(secondExact, "exact_bank_exact_second");
    EXPECT_EQ(firstExact.tilingData.dataTensorSize, secondExact.tilingData.dataTensorSize);
    EXPECT_EQ(firstExact.tilingData.indexTensorSize, secondExact.tilingData.indexTensorSize);
    EXPECT_EQ(firstExact.tilingData.inUbCutAxisFactor, secondExact.tilingData.inUbCutAxisFactor);
    EXPECT_EQ(firstExact.tilingData.outUbCutAxisFactor, secondExact.tilingData.outUbCutAxisFactor);
    EXPECT_EQ(firstExact.metrics.bankMaxHits, secondExact.metrics.bankMaxHits);

    // SelectExactBankCandidate：普通模式按精确统计复核（超限候选提前返回），exact 模式复用搜索期精确值。
    auto compileInfo = MakeCompilerInfo(boardConfig.coreNum, boardConfig.ubSize);
    std::vector<int64_t> permStorage;
    auto para = MakePara(testCase, compileInfo, permStorage);
    auto bundle = BuildTilingContext(para);
    ApplyPlatformConfig(bundle.context->GetPlatformInfo(), boardConfig);
    auto shapeInfo = MakeShape(testCase.shape, testCase.perm, testCase.eleLen);
    auto platformInfo = MakePlatformInfo();
    platformInfo.coreNum = boardConfig.coreNum;
    platformInfo.ubSize = boardConfig.ubSize;
    platformInfo.cacheLineSize = boardConfig.cacheLine;
    platformInfo.ubBlockSize = boardConfig.ubBlock;
    platformInfo.vRegSize = boardConfig.vectorRegBytes;
    optiling::TransposeGatherStrategy strategy(bundle.context, platformInfo, MakeOpParam(shapeInfo));
    strategy.platformParams_ = TestPeer::ResolvePlatformParams(strategy);
    const int64_t eleLen = testCase.eleLen;
    const int64_t elemPerBlock = std::max<int64_t>(1, boardConfig.ubBlock / eleLen);
    const int64_t exactHits = normalResult.metrics.bankMaxHits;
    ASSERT_GT(exactHits, 0);
    optiling::TransposeGather::CandidateMetrics chosen{};
    std::vector<optiling::TransposeGather::CandidateMetrics> candidates{normalResult.metrics};
    strategy.exactBankMode_ = false;
    EXPECT_FALSE(strategy.SelectExactBankCandidate(candidates, eleLen, elemPerBlock, exactHits - 1, chosen));
    EXPECT_TRUE(strategy.SelectExactBankCandidate(candidates, eleLen, elemPerBlock, exactHits, chosen));
    EXPECT_EQ(chosen.bankMaxHits, exactHits);
    // 相同 UB 布局的重复候选只统计一次，结果保持一致。
    std::vector<optiling::TransposeGather::CandidateMetrics> duplicateCandidates{normalResult.metrics,
                                                                                 normalResult.metrics};
    EXPECT_TRUE(strategy.SelectExactBankCandidate(duplicateCandidates, eleLen, elemPerBlock, exactHits, chosen));
    EXPECT_EQ(chosen.bankMaxHits, exactHits);
    // exact 模式直接复用搜索期的精确 bank 统计值。
    strategy.exactBankMode_ = true;
    std::vector<optiling::TransposeGather::CandidateMetrics> exactCandidates{normalResult.metrics};
    EXPECT_FALSE(strategy.SelectExactBankCandidate(exactCandidates, eleLen, elemPerBlock, exactHits - 1, chosen));
    EXPECT_TRUE(strategy.SelectExactBankCandidate(exactCandidates, eleLen, elemPerBlock, exactHits, chosen));
    EXPECT_EQ(chosen.bankMaxHits, exactHits);
}
