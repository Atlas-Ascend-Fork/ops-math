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
 * \file test_strided_slice_assign_v2_tiling_arch35.cpp
 * \brief A5 (arch35) StridedSliceAssignV2 Tiling UT：路由判据 + T1/T2/T3/T4 四模板切分
 *
 * 平台口径：Ascend950DT_9582（A5 / arch35），AIV 64 核、UB 253952B。
 * 路由顺序（命中即定）：① 正负混合 → T1；② 极稀疏（192B 窗口内有效元素 ≤1）→ T1；
 * ③ 连续段达标（≥32B，n'≥3 时 256B；段首非对齐时要求 ≥1KB）→ T2；
 * ④ sliceElemNum ≤1024 → T1；⑤ 其余 → T3；var 或切片为空 → T4。
 *
 * T1/T3 关键用例经 ExecuteTiling 校验 TilingData 字段，其余仅校验 tilingKey 与 blockDim。
 */

#include <iostream>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch35/strided_slice_assign_v2_tiling_arch35.h"

using namespace std;
using namespace ge;

namespace {

constexpr uint64_t SSA_UT_CORE_NUM = 64;    // A5 AIV 核数
constexpr uint64_t SSA_UT_UB_SIZE = 253952; // A5 UB 248KB
constexpr size_t SSA_UT_WORKSPACE = 0;      // 无 GM 中间结果，workspace 分配 0

gert::StorageShape ShapeOf(const std::vector<int64_t>& dims)
{
    gert::StorageShape storageShape;
    for (int64_t dim : dims) {
        storageShape.MutableOriginShape().AppendDim(dim);
        storageShape.MutableStorageShape().AppendDim(dim);
    }
    return storageShape;
}

// begin/end/strides/axes 是「1 维、长度 N」的常量张量，shape 必须是 {N}
gert::StorageShape VecShape(size_t len) { return ShapeOf({static_cast<int64_t>(len)}); }

// 用例封装：持有 begin/end/strides/axes 常量数据，保证 constValue_ 指针生命周期
class SsaTilingCase {
public:
    SsaTilingCase(std::vector<int64_t> varShape, std::vector<int64_t> valueShape, std::vector<int64_t> begin,
                  std::vector<int64_t> end, std::vector<int64_t> strides, std::vector<int64_t> axes = {},
                  ge::DataType dtype = ge::DT_FLOAT, bool constInputs = true, int64_t ubUsable = SSA_UT_UB_SIZE)
        : varShape_(std::move(varShape)),
          valueShape_(std::move(valueShape)),
          begin_(std::move(begin)),
          end_(std::move(end)),
          strides_(std::move(strides)),
          axes_(std::move(axes)),
          dtype_(dtype),
          constInputs_(constInputs)
    {
        // 核数 / UB 经 TilingContextPara 注入（tiling 侧经 PlatformAscendC 实时查询，不读 compileInfo）
        std::vector<gert::TilingContextPara::TensorDescription> inputs = {
            {ShapeOf(varShape_), dtype_, ge::FORMAT_ND},
            {ShapeOf(valueShape_), dtype_, ge::FORMAT_ND},
            {VecShape(begin_.size()), ge::DT_INT64, ge::FORMAT_ND, constInputs_, begin_.data()},
            {VecShape(end_.size()), ge::DT_INT64, ge::FORMAT_ND, constInputs_, end_.data()},
            {VecShape(strides_.size()), ge::DT_INT64, ge::FORMAT_ND, constInputs_, strides_.data()},
        };
        if (!axes_.empty()) {
            inputs.push_back({VecShape(axes_.size()), ge::DT_INT64, ge::FORMAT_ND, constInputs_, axes_.data()});
        }
        std::vector<gert::TilingContextPara::TensorDescription> outputs = {
            {ShapeOf(varShape_), dtype_, ge::FORMAT_ND},
        };
        para_ = std::make_unique<gert::TilingContextPara>("StridedSliceAssignV2", inputs, outputs, &compileInfo_,
                                                          SSA_UT_CORE_NUM, static_cast<uint64_t>(ubUsable));
    }

    const gert::TilingContextPara& Para() const { return *para_; }

private:
    std::vector<int64_t> varShape_;
    std::vector<int64_t> valueShape_;
    std::vector<int64_t> begin_;
    std::vector<int64_t> end_;
    std::vector<int64_t> strides_;
    std::vector<int64_t> axes_;
    ge::DataType dtype_;
    bool constInputs_;
    // 仅满足 UT 框架非空指针要求（tiling 侧不读 compileInfo）
    optiling::StridedSliceAssignV2CompileInfo compileInfo_ = {};
    std::unique_ptr<gert::TilingContextPara> para_;
};

// T3 断言：tilingKey / blockDim / ubAxis / ubFactor / tileElemNum / ubTotalCount
void ExpectScatterTiling(const gert::TilingContextPara& para, uint64_t expectKey, int64_t expectUbAxis,
                         int64_t expectUbFactor, int64_t expectTileElemNum, int64_t expectTotal, size_t expectBlockNum)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, expectKey);
    EXPECT_EQ(info.blockNum, expectBlockNum);
    ASSERT_GE(info.tilingDataSize, sizeof(StridedSliceAssignV2ScatterTilingData));
    const auto* td = reinterpret_cast<const StridedSliceAssignV2ScatterTilingData*>(info.tilingData.get());
    EXPECT_EQ(static_cast<int64_t>(td->ubAxis), expectUbAxis);
    EXPECT_EQ(static_cast<int64_t>(td->ubFactor), expectUbFactor);
    EXPECT_EQ(static_cast<int64_t>(td->tileElemNum), expectTileElemNum);
    EXPECT_EQ(static_cast<int64_t>(td->ubTotalCount), expectTotal);
    EXPECT_LE(static_cast<int64_t>(td->rows), optiling::SSA_MAX_DMA_BLOCK_COUNT); // blockCount = rows
}

// T1 断言：tilingKey / blockDim / 核间切分 / varBase / 约简形状 / ubFactor
void ExpectHybridTiling(const gert::TilingContextPara& para, uint64_t expectKey, size_t expectBlockNum,
                        int64_t expectElemPerCore, int64_t expectLastCoreElemNum, int64_t expectVarBase,
                        int64_t expectUbFactor, const std::vector<int64_t>& expectSliceShape,
                        const std::vector<int64_t>& expectAxisStep)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, expectKey);
    EXPECT_EQ(info.blockNum, expectBlockNum);
    ASSERT_GE(info.tilingDataSize, sizeof(StridedSliceAssignV2HybridTilingData));
    const auto* td = reinterpret_cast<const StridedSliceAssignV2HybridTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->dimNum, static_cast<int64_t>(expectSliceShape.size()));
    EXPECT_EQ(td->sliceElemNum, expectElemPerCore * static_cast<int64_t>(expectBlockNum - 1) + expectLastCoreElemNum);
    EXPECT_EQ(static_cast<int64_t>(td->blockDim), static_cast<int64_t>(expectBlockNum));
    EXPECT_EQ(td->elemPerCore, expectElemPerCore);
    EXPECT_EQ(td->lastCoreElemNum, expectLastCoreElemNum);
    EXPECT_EQ(td->varBase, expectVarBase);
    EXPECT_EQ(static_cast<int64_t>(td->ubFactor), expectUbFactor);
    for (size_t d = 0; d < expectSliceShape.size(); d++) {
        EXPECT_EQ(td->sliceShape[d], expectSliceShape[d]);
        EXPECT_EQ(td->axisStep[d], expectAxisStep[d]);
    }
}

} // namespace

class StridedSliceAssignV2TilingArch35 : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "StridedSliceAssignV2TilingArch35 SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "StridedSliceAssignV2TilingArch35 TearDown" << std::endl; }
};

// ===========================================================================
// T3 Scatter（key=2）：非混合、非稀疏、非小 shape、连续段不足
// ===========================================================================

// 1. var{4,1024}[1:4, 0:1024:2] → n'=1、S'=[1536]、T'=[2] ⇒ T3；单任务可容纳 ⇒ 1 核
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Scatter_StridedInnerDim)
{
    SsaTilingCase c({4, 1024}, {3, 512}, {1, 0}, {4, 1024}, {1, 2}, {0, 1});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 2, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// 2. var{256,2048}, end=1025 → S'=[256,129]、T'=[2048,8]（不可合轴）⇒ T3；铺满 64 核
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Scatter_TwoDimSplit)
{
    SsaTilingCase c({256, 2048}, {256, 129}, {0, 0}, {256, 1025}, {1, 8}, {0, 1});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 2, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// 3. var{64,256} 全负整取 → S'=[16384]、T'=[-1]、varBase=16383；
//    段首非对齐但段长 ≥1KB ⇒ T2（全负走 GatherReverse）
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Scatter_NegativeUnaligned)
{
    SsaTilingCase c({64, 256}, {64, 256}, {63, 255}, {-65, -257}, {-1, -1}, {0, 1});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 1, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// 4. var{2,16384} 全负整取 → n'=1、S'=[32768]、T'=[-1]、varBase=32767；
//    段长 32768 元素 ≥1KB ⇒ T2
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Scatter_NegativeSplitF)
{
    SsaTilingCase c({2, 16384}, {2, 16384}, {1, 16383}, {-3, -16385}, {-1, -1}, {0, 1});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 1, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// 5. var{8,288,2048}, strides{1,2,8} → S'=[8,72,256]、T'=[589824,4096,8] ⇒ T3
//    PickAxis: a=1、f=MaxF(1)=12 ⇒ total=48、usedCore=48（达 0.75 核数比）⇒ Balance 不动，
//    a 保持 n'-2 ⇒ rowStepVar[1] ≠ 0 的行内迭代路径
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Scatter_InnerRowIter)
{
    SsaTilingCase c({8, 288, 2048}, {8, 72, 256}, {0, 0, 0}, {8, 144, 2048}, {1, 2, 8}, {0, 1, 2});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 2, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// 6. 1D var{820041}, begin={1} → S'=[820040]、T'=[1]、varBase=1；
//    段首非对齐但段长 ≥1KB ⇒ T2；total=65 > 64 核 ⇒ 33 核 × 2 任务（尾槽余量）
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Scatter_MainTailRemainder)
{
    SsaTilingCase c({820041}, {820040}, {1}, {820041}, {1}, {0});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 1, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// ===========================================================================
// T3 择轴：a=n'-2 时 rows=f（与 S'[n'-2] 无关），f 仅受 SSA_MAX_DMA_BLOCK_COUNT 限制；
// a≤n'-3 时 rows=f·S'[n'-2] 超限会被 MaxF 拒绝。
// ===========================================================================

// 7. var{4096,320}, 内维步长 6 → S'=[4096,54]、T'=[320,6]（不可合轴）
//    S'[0]=4096 > 4095，但 a=0 时 rows=f 不受限 ⇒ a=0、f=MaxF(0)=40
//    ⇒ tile=40·54=2160、total=103、blockDim=52
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Scatter_OuterAxisBeyondBlockCount)
{
    SsaTilingCase c({4096, 320}, {4096, 54}, {0, 0}, {4096, 320}, {1, 6}, {0, 1});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 2, std::vector<size_t>{SSA_UT_WORKSPACE});
    ExpectScatterTiling(c.Para(), /*key=*/2, /*ubAxis=*/0, /*ubFactor=*/40, /*tileElemNum=*/40 * 54,
                        /*total=*/103, /*blockNum=*/52);
}

// 8. var{2048,5000,16}, strides{1,1,3} → S'=[2048,4999,6]、T'=[80000,16,3]（三维不合并）
//    中间轴 S'[1]=4999 > 4095 落在 blockCount：a=0 被 DmaLevelsFit 拒绝（MaxF(0)=0），
//    可行切分轴自 a=1 起（rows=f 不受 S'[1] 限制）
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Scatter_MidAxisBeyondBlockCount)
{
    SsaTilingCase c({2048, 5000, 16}, {2048, 4999, 6}, {0, 0, 0}, {2048, 4999, 16}, {1, 1, 3}, {0, 1, 2});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 2, std::vector<size_t>{SSA_UT_WORKSPACE});
    ExpectScatterTiling(c.Para(), /*key=*/2, /*ubAxis=*/1, /*ubFactor=*/661, /*tileElemNum=*/661 * 6,
                        /*total=*/16384, /*blockNum=*/64);
}

// ===========================================================================
// T2 Contig（key=1）：连续段达标（≥32B，n'≥3 时 256B；段首非对齐时要求 ≥1KB）
// ===========================================================================

// 9. var{16,1024} 全切 → S'=[16384]、T'=[1] ⇒ T2；单段，chunksPerSeg 由核数反推
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Contig_FullSlice)
{
    SsaTilingCase c({16, 1024}, {16, 1024}, {0, 0}, {16, 1024}, {1, 1}, {0, 1});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 1, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// 10. var{256,2048}, end={256,1024} → S'=[256,1024]、T'=[2048,1] ⇒ T2；segNum=256 多段铺核
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Contig_MultiSeg)
{
    SsaTilingCase c({256, 2048}, {256, 1024}, {0, 0}, {256, 1024}, {1, 1}, {0, 1});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 1, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// 11. axes 缺省：前导轴切片、其余整轴 → S'=[8]、T'=[1] ⇒ T2
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Contig_NoAxesInput)
{
    SsaTilingCase c({2, 8}, {1, 8}, {1}, {2}, {1});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 1, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// ===========================================================================
// T1 Hybrid（key=0）
// ===========================================================================

// 12. var{8,16} 内维步长 2 → S'=[64]、T'=[2]；sliceElemNum=64 ≤1024 ⇒ T1
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Hybrid_SmallShape)
{
    SsaTilingCase c({8, 16}, {8, 8}, {0, 0}, {8, 16}, {1, 2}, {0, 1});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 0, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// 13. var{2,4} 全负整取 → S'=[8]、T'=[-1]；sliceElemNum=8 ≤1024 ⇒ T1
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Hybrid_SmallNegative)
{
    SsaTilingCase c({2, 4}, {2, 4}, {1, 3}, {-3, -5}, {-1, -1}, {0, 1});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 0, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// 14. var{4,8} 轴 0 负步长 → S'=[4,8]、T'=[-8,1]，正负混合 ⇒ T1（判据①）
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Hybrid_MixedDirection)
{
    SsaTilingCase c({4, 8}, {4, 8}, {3, 0}, {-5, 8}, {-1, 1}, {0, 1});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 0, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// 15. var{64,4096} 内维步长 64 → S'=[4096]、T'=[64]；
//     validNum=ceil(32/64)=1 ⇒ T1（判据②；sliceElemNum=4096 >1024，判据④不命中）
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Hybrid_ExtremelySparse)
{
    SsaTilingCase c({64, 4096}, {64, 64}, {0, 0}, {64, 4096}, {1, 64}, {0, 1});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 0, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// ===========================================================================
// T1 全字段断言：核间切分 / varBase / 约简形状 / ubFactor
// ubFactor = AlignDown((ubUsable − 32768 − 512) / (2·elemSize), 16)，下限 16
// （32768 = SIMT DCache 预留，512 = paramBuf，2 = 双缓冲槽位）
// ===========================================================================

// 16. var{8,20,6} 全负 → S'=[8,1,6]、T'=[-120,-18,-1]、varBase=935；
//     sliceElemNum=48 ≤1024 ⇒ T1、单核；ubFactor(fp32)=27584
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Hybrid_AllNegativeFullFields)
{
    SsaTilingCase c({8, 20, 6}, {8, 1, 6}, {7, 15, 5}, {-9, 13, -7}, {-1, -3, -1}, {0, 1, 2});
    ExpectHybridTiling(c.Para(), /*key=*/0, /*blockNum=*/1, /*elemPerCore=*/48, /*lastCoreElemNum=*/48,
                       /*varBase=*/935, /*ubFactor=*/27584, /*sliceShape=*/{8, 1, 6},
                       /*axisStep=*/{-120, -18, -1});
}

// 17. var{350,200}, strides={1,-1} → S'=[350,200]、T'=[200,-1]、varBase=199，正负混合；
//     判据①命中 ⇒ T1；70000 元素 ⇒ 64 核、elemPerCore=1094、lastCoreElemNum=1078
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Hybrid_MixedMultiCoreSplit)
{
    SsaTilingCase c({350, 200}, {350, 200}, {0, 199}, {350, -201}, {1, -1}, {0, 1});
    ExpectHybridTiling(c.Para(), /*key=*/0, /*blockNum=*/64, /*elemPerCore=*/1094, /*lastCoreElemNum=*/1078,
                       /*varBase=*/199, /*ubFactor=*/27584, /*sliceShape=*/{350, 200},
                       /*axisStep=*/{200, -1});
}

// 18. ubUsable=253448（非 16 倍数预算）⇒ ubFactor 向下取整到 16 元素粒度：27520
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Hybrid_UbFactorAlignDownTo16Elems)
{
    SsaTilingCase c({8, 16}, {8, 8}, {0, 0}, {8, 16}, {1, 2}, {0, 1}, ge::DT_FLOAT, true, /*ubUsable=*/253448);
    ExpectHybridTiling(c.Para(), /*key=*/0, /*blockNum=*/1, /*elemPerCore=*/64, /*lastCoreElemNum=*/64,
                       /*varBase=*/0, /*ubFactor=*/27520, /*sliceShape=*/{64}, /*axisStep=*/{2});
}

// 19. ubUsable=600 预算不足 ⇒ ubFactor 钳到下限 16
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Hybrid_UbFactorFloorClamp)
{
    SsaTilingCase c({8, 16}, {8, 8}, {0, 0}, {8, 16}, {1, 2}, {0, 1}, ge::DT_FLOAT, true, /*ubUsable=*/600);
    ExpectHybridTiling(c.Para(), /*key=*/0, /*blockNum=*/1, /*elemPerCore=*/64, /*lastCoreElemNum=*/64,
                       /*varBase=*/0, /*ubFactor=*/16, /*sliceShape=*/{64}, /*axisStep=*/{2});
}

// 20. fp16 ⇒ ubFactor = AlignDown((253952−32768−512)/4, 16) = 55168
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Hybrid_UbFactorFp16)
{
    SsaTilingCase c({8, 16}, {8, 8}, {0, 0}, {8, 16}, {1, 2}, {0, 1}, ge::DT_FLOAT16);
    ExpectHybridTiling(c.Para(), /*key=*/0, /*blockNum=*/1, /*elemPerCore=*/64, /*lastCoreElemNum=*/64,
                       /*varBase=*/0, /*ubFactor=*/55168, /*sliceShape=*/{64}, /*axisStep=*/{2});
}

// 21. int8 ⇒ ubFactor = AlignDown((253952−32768−512)/2, 16) = 110336
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Hybrid_UbFactorInt8)
{
    SsaTilingCase c({8, 16}, {8, 8}, {0, 0}, {8, 16}, {1, 2}, {0, 1}, ge::DT_INT8);
    ExpectHybridTiling(c.Para(), /*key=*/0, /*blockNum=*/1, /*elemPerCore=*/64, /*lastCoreElemNum=*/64,
                       /*varBase=*/0, /*ubFactor=*/110336, /*sliceShape=*/{64}, /*axisStep=*/{2});
}

// ===========================================================================
// T4 Empty（key=3）
// ===========================================================================

// 22. var 含 0 长度维 ⇒ 无元素可写
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Empty_VarZeroDim)
{
    SsaTilingCase c({0, 4}, {0, 4}, {0, 0}, {0, 4}, {1, 1}, {0, 1});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 3, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// 23. 切片区域为空（begin == end）⇒ 退化为空模板
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Empty_SliceEmpty)
{
    SsaTilingCase c({4, 8}, {0, 8}, {2, 0}, {2, 8}, {1, 1}, {0, 1});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 3, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// ===========================================================================
// 失败路径
// ===========================================================================

// 24. begin 非 const 输入（ValueDepend REQUIRED 未满足）⇒ 取不到常量值
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Failed_BeginNotConst)
{
    SsaTilingCase c({4, 8}, {4, 8}, {0, 0}, {4, 8}, {1, 1}, {0, 1}, ge::DT_FLOAT, /*constInputs=*/false);
    ExecuteTestCase(c.Para(), ge::GRAPH_FAILED);
}

// 25. strides 含 0 ⇒ 报错
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Failed_ZeroStride)
{
    SsaTilingCase c({4, 8}, {4, 8}, {0, 0}, {4, 8}, {1, 0}, {0, 1});
    ExecuteTestCase(c.Para(), ge::GRAPH_FAILED);
}

// 26. axes 归一化后重复（1 与 -1 在 2 维下同轴）⇒ 报错
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Failed_DuplicateAxes)
{
    SsaTilingCase c({4, 3}, {4, 3}, {1, 0}, {4, 2}, {2, 1}, {-1, 1});
    ExecuteTestCase(c.Para(), ge::GRAPH_FAILED);
}

// 27. axes 越界 ⇒ 报错
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Failed_AxesOutOfRange)
{
    SsaTilingCase c({4, 8}, {4, 8}, {1}, {4}, {1}, {99});
    ExecuteTestCase(c.Para(), ge::GRAPH_FAILED);
}

// 28. input_value 形状与切片形状不符（不支持广播）：切片 S=[3,8]，value 给 {4,8} ⇒ 报错
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Failed_ValueShapeMismatch)
{
    SsaTilingCase c({4, 8}, {4, 8}, {1, 0}, {4, 8}, {1, 1}, {0, 1});
    ExecuteTestCase(c.Para(), ge::GRAPH_FAILED);
}

// 29. input_value 秩与 var 不等 ⇒ 报错
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Failed_ValueDimMismatch)
{
    SsaTilingCase c({4, 8}, {4}, {0, 0}, {4, 8}, {1, 1}, {0, 1});
    ExecuteTestCase(c.Para(), ge::GRAPH_FAILED);
}

// 30. 不支持 dtype：uint8（不在白名单）⇒ 报错
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Failed_UnsupportedDtypeUint8)
{
    SsaTilingCase c({4, 8}, {4, 8}, {0, 0}, {4, 8}, {1, 1}, {0, 1}, ge::DT_UINT8);
    ExecuteTestCase(c.Para(), ge::GRAPH_FAILED);
}

// 31. 不支持 dtype：bool ⇒ 报错
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Failed_UnsupportedDtypeBool)
{
    SsaTilingCase c({4, 8}, {4, 8}, {0, 0}, {4, 8}, {1, 1}, {0, 1}, ge::DT_BOOL);
    ExecuteTestCase(c.Para(), ge::GRAPH_FAILED);
}

// ===========================================================================
// 补充用例（白盒 CSV 挑选，覆盖负向 / 阈值 / 对齐回落 / axes 子集等路由分支）
// ===========================================================================

// 32. 1D 全负 1025 元素 ⇒ T2
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Contig_Negative1D)
{
    SsaTilingCase c({2048}, {1025}, {1024}, {-2049}, {-1}, {0});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 1, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// 33. 1D 连续 2047 元素、段首非 32B 对齐但段长 ≥1KB ⇒ T2
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Scatter_AlignFallback1D)
{
    SsaTilingCase c({2048}, {2047}, {1}, {2048}, {1}, {0});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 1, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// 34. axes=[0,2] 子集 → S'=[40,5]、T'=[30,1]，连续段 20B < 32B ⇒ T1
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Hybrid_AxesSubset)
{
    SsaTilingCase c({10, 20, 30}, {2, 20, 5}, {2, 5}, {4, 10}, {1, 1}, {0, 2});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 0, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// 35. 小 shape 判据上界：sliceElem=1025（>1024）且连续 ⇒ T2
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Contig_ThresholdUpper)
{
    SsaTilingCase c({1025}, {1025}, {0}, {1025}, {1}, {0});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 1, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// 36. 1D 全负 32 元素 ⇒ sliceElemNum ≤1024 ⇒ T1
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Hybrid_AllNegative1D)
{
    SsaTilingCase c({32}, {32}, {31}, {-33}, {-1}, {0});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 0, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// 37. int32 3D 连续 100 元素；n'=3 时连续段 40B < 256B ⇒ T1
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Hybrid_Int32_3D)
{
    SsaTilingCase c({10, 20, 30}, {2, 5, 10}, {2, 5, 10}, {4, 10, 20}, {1, 1, 1}, {0, 1, 2}, ge::DT_INT32);
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 0, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// 38. 单元素：连续 4B < 32B ⇒ T1
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Hybrid_SingleElem)
{
    SsaTilingCase c({1, 1}, {1, 1}, {0, 0}, {1, 1}, {1, 1}, {0, 1});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 0, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// 39. 1D 连续 65793 元素 ⇒ T2；元素数不整除核数，覆盖尾核余量
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Contig_MultiCoreTail)
{
    SsaTilingCase c({65793}, {65793}, {0}, {65793}, {1}, {0});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 1, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// 40. 2D 全负可合轴 → n'=1、连续段 9153 元素 ⇒ T2
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Contig_Negative2DMerged)
{
    SsaTilingCase c({16, 1017}, {9, 1017}, {8, 1016}, {-18, -1019}, {-1, -1}, {0, 1});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 1, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// 41. 正负混合大 shape ⇒ 判据① T1
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Hybrid_MixedBigtile)
{
    SsaTilingCase c({4200, 1000}, {4200, 1000}, {0, 999}, {4200, -1001}, {1, -1}, {0, 1});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 0, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// 42. 1D 全负 2050 元素、varBase=2049（非对齐）但 ≥1KB ⇒ T2
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Scatter_Negative1D)
{
    SsaTilingCase c({4096}, {2050}, {2049}, {-4097}, {-1}, {0});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 1, std::vector<size_t>{SSA_UT_WORKSPACE});
}

// 43. 3D 外层步长 {3,2,1} → 连续段 1024 元素 = 4096B ≥256B 且对齐 ⇒ T2
TEST_F(StridedSliceAssignV2TilingArch35, ascend950_Contig_Ndim3)
{
    SsaTilingCase c({16, 8, 2048}, {6, 4, 1024}, {0, 0, 0}, {16, 8, 1024}, {3, 2, 1}, {0, 1, 2});
    ExecuteTestCase(c.Para(), ge::GRAPH_SUCCESS, 1, std::vector<size_t>{SSA_UT_WORKSPACE});
}
