/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file stateless_bernoulli_tiling_arch35.cpp
 * \brief StatelessBernoulli SIMD tiling：CRTP 基类公共流程 + 本文件仅含配置构建
 *        （outputSize/vec/totalThreads/buffer 表）、probMode 语义分支（标量校验 / 段表）与注册。
 */
#include "stateless_bernoulli_tiling_arch35.h"
#include <string>
#include "log/log.h"
#include "register/op_def_registry.h"
#include "../../../random_common/op_host/arch35/random_tiling_base.h"

namespace optiling {
namespace {
constexpr uint16_t INPUT_IDX_SHAPE = 0;
constexpr uint16_t INPUT_IDX_PROB = 1;
constexpr uint16_t INPUT_IDX_SEED = 2;
constexpr uint16_t INPUT_IDX_OFFSET = 3;
constexpr uint16_t OUTPUT_IDX_Y = 0;
constexpr uint16_t ATTR_IDX_PROB_MODE = 1; // def 属性声明顺序：dtype(0), probMode(1)
constexpr int64_t PROB_MODE_SCALAR = 1;
constexpr uint64_t TILING_KEY_SCALAR = 100;
constexpr uint64_t TILING_KEY_TENSOR_DENSE = 101;
constexpr uint64_t TILING_KEY_TENSOR_BCAST = 102;
constexpr int32_t MAX_BROADCAST_DIMS = 8;            // probSizes/probStrides 定长
constexpr int64_t UINT32_COUNTER_LIMIT = 4294967295; // counter 字宽上限 2^32-1（张量语义 totalThreads）
constexpr int64_t TENSOR_ADDR_DOMAIN_LIMIT = UINT32_COUNTER_LIMIT * 4; // 张量语义寻址域：vec=4 × counter 字宽
constexpr int64_t NUM_2 = 2;
constexpr int64_t DEFAULT_SIZEOF_FLOAT = 4; // dtype 获取失败时的字节兜底（与 sizeof(float) 一致）

// probMode：读取显式属性（1=标量，0=张量），缺省为张量语义；
// 注意与 def 属性声明顺序耦合：dtype(0)，probMode(1)（gert 属性仅支持按下标读取）
bool IsScalarProbMode(gert::TilingContext* context)
{
    const auto* attrs = context->GetAttrs();
    const auto* probModeAttr = (attrs != nullptr) ? attrs->GetAttrPointer<int64_t>(ATTR_IDX_PROB_MODE) : nullptr;
    return (probModeAttr != nullptr) && (*probModeAttr == PROB_MODE_SCALAR);
}
} // namespace

StatelessBernoulliTiling::StatelessBernoulliTiling(gert::TilingContext* context)
    : RandomSimdTilingBase(context, BuildOpConfig(context))
{
    isScalarProb_ = IsScalarProbMode(context);
}

RandomSimdTilingConfig StatelessBernoulliTiling::BuildOpConfig(gert::TilingContext* context)
{
    RandomSimdTilingConfig config;

    // —— outputSize：rank-0/空列表 shape 输入按 rank0 输出语义解析（outputSize=1）——
    int64_t outputSize = -1;
    const auto* shapeInfo = context->GetInputShape(INPUT_IDX_SHAPE);
    if (shapeInfo != nullptr) {
        const auto& logicalShape = shapeInfo->GetOriginShape();
        const auto& storageShape = shapeInfo->GetStorageShape();
        // GE 可能将逻辑标量提升为 storage [1]；此处按逻辑 shape 与 InferShape 一致解读，
        // 不取提升后的占位值。空列表（logical 0 元素）的 storage 提升为 [1] 占位同样合法
        // （torchair 图模式静态场景，shape 输入未物化）。
        if (logicalShape.GetDimNum() == 0 || logicalShape.GetShapeSize() == 0) {
            bool validRankZero = logicalShape.GetShapeSize() == storageShape.GetShapeSize() ||
                                 (logicalShape.GetShapeSize() == 0 && storageShape.GetShapeSize() == 1);
            const auto* outputShape = context->GetOutputShape(OUTPUT_IDX_Y);
            // 解析失败仅置 -1 哨兵（0 为合法空输出）：BuildOpConfig 无错误返回通道不做首报，
            // 失败根因由 FillOpTilingData::ReportOutputSizeParseFailure 延迟首报
            outputSize = (validRankZero && outputShape != nullptr && outputShape->GetOriginShape().GetDimNum() == 0 &&
                          outputShape->GetStorageShape().GetShapeSize() == 1) ?
                             1 :
                             -1;
        } else {
            // 正常路径：shape 值乘积与输出元素数一致性校验（空输出 0 允许）。仅对下方
            // inputCheckRules 放行的 dtype（INT32/INT64，与规则表保持同步）进入值提取——
            // 值提取工具（ExtractTensorValue）对非法 dtype 会做构造期首报，与 CheckTensorList
            // 的 dtype 规则首报重复；非法 dtype 仅置哨兵，由 DoTiling 第 1 步首报后失败返回。
            const auto* shapeDesc = context->GetRequiredInputDesc(INPUT_IDX_SHAPE);
            const bool dtypeExtractable = (shapeDesc != nullptr) && (shapeDesc->GetDataType() == ge::DT_INT32 ||
                                                                     shapeDesc->GetDataType() == ge::DT_INT64);
            if (dtypeExtractable) {
                if (RandomUtils::GetAndCheckOutputSize<INPUT_IDX_SHAPE, OUTPUT_IDX_Y, false>(context, outputSize) !=
                    ge::GRAPH_SUCCESS) {
                    outputSize = -1; // 值提取/一致性校验失败（基类工具已在根因层正式上报）
                }
            } else {
                outputSize = -1;
            }
        }
    }
    config.outputSize = outputSize;

    config.inputCheckRules = {
        // 接受 rank-0 GEIR 占位与 rank-1 维度列表两种形态。
        {INPUT_IDX_SHAPE, {{ge::DT_INT32, ge::DT_INT64}, -1, {0, 1}, nullptr}},
        {INPUT_IDX_PROB, {{ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}, -1, {}, nullptr}},
        {INPUT_IDX_SEED, {{ge::DT_INT64}, 1, {}, nullptr}},
        {INPUT_IDX_OFFSET, {{ge::DT_INT64}, 1, {}, nullptr}},
    };
    config.outputCheckRules = {
        {OUTPUT_IDX_Y,
         {{ge::DT_INT8, ge::DT_UINT8, ge::DT_INT16, ge::DT_UINT16, ge::DT_INT32, ge::DT_UINT32, ge::DT_INT64,
           ge::DT_UINT64, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BOOL},
          -1,
          {},
          nullptr}},
    };

    const auto* yDescPtr = context->GetOutputDesc(OUTPUT_IDX_Y);
    int64_t ySizeofT = DEFAULT_SIZEOF_FLOAT;
    if (yDescPtr != nullptr) {
        ySizeofT = static_cast<int64_t>(ge::GetSizeByDataType(yDescPtr->GetDataType()));
    }
    config.outSizeofT = ySizeofT;

    const bool isScalarProb = IsScalarProbMode(context);

    if (isScalarProb) {
        // 标量语义：交织映射（vec 非连续，randNum=4）；prob 由 kernel 直接读 GM 标量，无搬运 buffer
        // totalThreads 用 config 默认 159744（序列对齐基准，不得用张量语义的 2^32-1 覆盖）
        config.vec = 1;
        config.enableSplitBlocks = true;
    } else {
        // 张量语义：STEP=4 组映射（vec 连续，randNum=4）；prob 按输出分片搬运，双 buffer。
        // T 取 counter 字宽上限 2^32-1：vthread 永不回绕，ctr0（call 分量）恒 0；
        // 寻址域上限 4×(2^32-1)，超域 shape 直接拒绝（标量语义须保持默认 159744）
        if (outputSize > TENSOR_ADDR_DOMAIN_LIMIT) {
            config.outputSize = -1; // 张量语义寻址域超限：仅置哨兵，根因延迟首报
            return config;
        }
        config.vec = 4;
        config.totalThreads = UINT32_COUNTER_LIMIT;
        const auto* probDescPtr = context->GetRequiredInputDesc(INPUT_IDX_PROB);
        int64_t probSizeofT = DEFAULT_SIZEOF_FLOAT;
        if (probDescPtr != nullptr) {
            probSizeofT = static_cast<int64_t>(ge::GetSizeByDataType(probDescPtr->GetDataType()));
        }
        config.ubBuffers = {{probSizeofT, 1, NUM_2}};
    }
    return config;
}

// 一趟扫描状态机：从最内维向外逐维计算 prob 步长并做连续轴合并。
// 段表按内→外序暂存于 segSizes/segStrides，段数经 segCnt 传出。
ge::graphStatus StatelessBernoulliTiling::ScanAndCoalesce(const gert::Shape& outputDims, const gert::Shape& probShape,
                                                          int64_t segSizes[], int64_t segStrides[], int32_t& segCnt,
                                                          bool& hasBroadcastDim)
{
    int64_t segSize = 0; // 当前合并段 size(0=尚无段)
    int64_t segStride = 0;
    int64_t probStride = 1;
    int64_t probIdx = static_cast<int32_t>(probShape.GetDimNum()) - 1;
    segCnt = 0;
    const int32_t outDimNum = static_cast<int32_t>(outputDims.GetDimNum());
    for (int32_t i = outDimNum - 1; i >= 0; --i) {
        const int64_t outDim = outputDims.GetDim(i);
        int64_t curStride = 0;
        if (probIdx >= 0) {
            const int64_t probDim = probShape.GetDim(probIdx);
            if (probDim == 1 && outDim != 1) {
                curStride = 0; // 广播维
                hasBroadcastDim = true;
            } else if (probDim == outDim) {
                curStride = probStride; // 连续维
                probStride *= probDim;
            } else {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    RandomBase::context_->GetNodeName(), "prob",
                    ("prob dim " + std::to_string(probDim) + ", output dim " + std::to_string(outDim)).c_str(),
                    "prob shape is not broadcastable to output shape at this dimension");
                return ge::GRAPH_FAILED;
            }
            --probIdx;
        } // 前导广播维 curStride = 0
        if (segSize == 0) {
            segSize = outDim; // 开新段
            segStride = curStride;
        } else if (curStride == segSize * segStride || outDim == 1) {
            segSize *= outDim; // 并入当前段（坐标折叠，段内侧 stride 不变）
        } else if (segSize == 1) {
            segSize = outDim; // 段 size1 坐标恒 0，段退化为本维（stride 取本维）
            segStride = curStride;
        } else {
            segSizes[segCnt] = segSize; // 段边界：暂存当前段（内→外序）
            segStrides[segCnt] = segStride;
            ++segCnt;
            segSize = outDim;
            segStride = curStride;
        }
    }
    if (segSize != 0) { // 落盘最外段
        segSizes[segCnt] = segSize;
        segStrides[segCnt] = segStride;
        ++segCnt;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus StatelessBernoulliTiling::ComputeProbBroadcastTable(const gert::Shape& outputDims,
                                                                    const gert::Shape& probShape, bool& hasBroadcastDim)
{
    // probSizes/probStrides 定长 8：超 8 维会越界写 tiling 并在 kernel 侧除零，须显式校验拒绝
    const int32_t outDimNum = static_cast<int32_t>(outputDims.GetDimNum());
    const int32_t probDimNum = static_cast<int32_t>(probShape.GetDimNum());
    if (outDimNum > MAX_BROADCAST_DIMS) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(RandomBase::context_->GetNodeName(), "y",
                                              std::to_string(outDimNum).c_str(),
                                              "output dim num must not exceed 8 for prob broadcast addressing");
        return ge::GRAPH_FAILED;
    }
    if (probDimNum > outDimNum) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            RandomBase::context_->GetNodeName(), "prob",
            ("prob rank " + std::to_string(probDimNum) + ", output rank " + std::to_string(outDimNum)).c_str(),
            "prob rank must not exceed output rank for broadcast");
        return ge::GRAPH_FAILED;
    }
    int64_t segSizes[MAX_BROADCAST_DIMS] = {0};
    int64_t segStrides[MAX_BROADCAST_DIMS] = {0};
    int32_t segCnt = 0;
    hasBroadcastDim = (probDimNum != outDimNum); // 前导广播或 rank 不一致即非 dense
    if (ScanAndCoalesce(outputDims, probShape, segSizes, segStrides, segCnt, hasBroadcastDim) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    RandomBase::tilingData_.probDims = segCnt;
    for (int32_t i = 0; i < segCnt; ++i) { // 反转为外→内序，左对齐紧凑写入
        RandomBase::tilingData_.probSizes[i] = segSizes[segCnt - 1 - i];
        RandomBase::tilingData_.probStrides[i] = segStrides[segCnt - 1 - i];
    }
    return ge::GRAPH_SUCCESS;
}

/*
 * 构造期 outputSize 解析失败的延迟首报（BuildOpConfig 无错误返回通道，仅置 -1 哨兵）：按根因
 * 重取上下文判定并正式上报一次后失败返回。到达此处时 CheckTensorList 已通过（dtype/存在性/
 * 形态首报在 DoTiling 第 1 步完成）；正常路径的值提取/一致性失败已由基类工具（ExtractTensorValue
 * / GetAndCheckOutputSize）在根因层首报，此处静默透传，不构成重复首报。
 */
ge::graphStatus StatelessBernoulliTiling::ReportOutputSizeParseFailure()
{
    const auto* shapeInfo = RandomBase::context_->GetInputShape(INPUT_IDX_SHAPE);
    if (shapeInfo == nullptr) {
        OP_LOGE(RandomBase::context_->GetNodeName(),
                "The input shape of shape is nullptr, which is required by StatelessBernoulli.");
        return ge::GRAPH_FAILED;
    }
    const auto& logicalShape = shapeInfo->GetOriginShape();
    const auto& storageShape = shapeInfo->GetStorageShape();
    if (logicalShape.GetDimNum() == 0 || logicalShape.GetShapeSize() == 0) {
        // 空/秩 0 shape 列表按 rank0 输出语义解析失败，按根因拆分上报：
        bool validRankZero = logicalShape.GetShapeSize() == storageShape.GetShapeSize() ||
                             (logicalShape.GetShapeSize() == 0 && storageShape.GetShapeSize() == 1);
        const auto* outputShape = RandomBase::context_->GetOutputShape(OUTPUT_IDX_Y);
        if (outputShape == nullptr) {
            OP_LOGE(RandomBase::context_->GetNodeName(),
                    "The output shape of y is nullptr, which is required for an empty shape list.");
            return ge::GRAPH_FAILED;
        }
        if (!validRankZero) {
            // 根因在 shape 输入：逻辑/存储元素数不一致，以 shape 为参数名按 shape size 语义上报两侧实际值
            std::string sizeStr = "logical " + std::to_string(logicalShape.GetShapeSize());
            sizeStr += ", storage " + std::to_string(storageShape.GetShapeSize());
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                RandomBase::context_->GetNodeName(), "shape", sizeStr.c_str(),
                "the logical shape size must equal the storage shape size for a rank-zero tensor");
            return ge::GRAPH_FAILED;
        }
        // 根因在输出 y：不满足 rank0/单元素语义
        std::string valueStr = "origin rank " +
                               std::to_string(static_cast<int64_t>(outputShape->GetOriginShape().GetDimNum())) +
                               ", storage element count " +
                               std::to_string(outputShape->GetStorageShape().GetShapeSize());
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            RandomBase::context_->GetNodeName(), "y", valueStr.c_str(),
            "an empty shape list requires a logical rank-zero output with one storage element");
        return ge::GRAPH_FAILED;
    }
    // 正常路径仅剩两类失败：张量语义寻址域超限（重判上报，元素数与构造期解析一致）；值提取/
    // 一致性失败（基类根因层已首报，静默透传）
    const auto* outputShape = RandomBase::context_->GetOutputShape(OUTPUT_IDX_Y);
    if (!isScalarProb_ && outputShape != nullptr &&
        outputShape->GetStorageShape().GetShapeSize() > TENSOR_ADDR_DOMAIN_LIMIT) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            RandomBase::context_->GetNodeName(), "y",
            std::to_string(outputShape->GetStorageShape().GetShapeSize()).c_str(),
            "the output element count exceeds the tensor-mode philox addressing domain 4*(2^32-1)");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_FAILED;
}

ge::graphStatus StatelessBernoulliTiling::FillOpTilingData()
{
    // 构造期 outputSize 解析失败（仅置 -1 哨兵；0 为合法空输出）时短路：延迟按根因首报并失败
    // 返回，避免后续步骤吞掉错误继续执行 tiling
    if (RandomBase::config_.outputSize == -1) {
        return ReportOutputSizeParseFailure();
    }
    // seed/offset 为数据未物化的 unpacked tensor 时 tiling 期读不到（torchair 图模式静态
    // 场景），host 不读取输入值；真实 seed/offset 由 kernel 运行时从 GM 动态读取，
    // offset % 4 == 0 约束由调用方保证
    const auto* probShapeInfo = RandomBase::context_->GetInputShape(INPUT_IDX_PROB);
    OP_CHECK_NULL_WITH_CONTEXT(RandomBase::context_, probShapeInfo);
    const auto* outputShape = RandomBase::context_->GetOutputShape(OUTPUT_IDX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(RandomBase::context_, outputShape);
    const auto& outputDims = outputShape->GetOriginShape();
    const auto& probShape = probShapeInfo->GetOriginShape();

    if (isScalarProb_) {
        // 标量语义：kernel 仅读 prob 首元素，prob 的 rank/shape 与输出无关（含输出 rank 0），
        // 不做广播校验；仅校验 def 层约束：probMode=1 时 prob 必须为单元素张量。
        OP_CHECK_IF(probShape.GetShapeSize() != 1,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(RandomBase::context_->GetNodeName(), "prob",
                                                          std::to_string(probShape.GetShapeSize()).c_str(),
                                                          "prob must be a single-element tensor when probMode is 1"),
                    return ge::GRAPH_FAILED);
    } else {
        bool hasBroadcastDim = false;
        // 失败分支已在 ComputeProbBroadcastTable 内打具体错误日志，此处仅透传结果
        if (ComputeProbBroadcastTable(outputDims, probShape, hasBroadcastDim) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        // 判定结果经类成员中转供 CalcTilingKey 设 tilingKey
        hasBroadcastDim_ = hasBroadcastDim;
    }
    return ge::GRAPH_SUCCESS;
}

uint64_t StatelessBernoulliTiling::CalcTilingKey() const
{
    if (isScalarProb_) {
        return TILING_KEY_SCALAR;
    }
    if (!hasBroadcastDim_) {
        return TILING_KEY_TENSOR_DENSE;
    }
    return TILING_KEY_TENSOR_BCAST;
}

static ge::graphStatus Tiling4StatelessBernoulli(gert::TilingContext* context)
{
    StatelessBernoulliTiling tiling(context);
    return tiling.DoTiling();
}

static ge::graphStatus TilingPrepare4StatelessBernoulli(gert::TilingParseContext* context)
{
    return RandomTilingParseArch35(context, "StatelessBernoulli");
}

IMPL_OP_OPTILING(StatelessBernoulli)
    .Tiling(Tiling4StatelessBernoulli)
    .TilingParse<RandomOperatorCompileInfo>(TilingPrepare4StatelessBernoulli)
    // seed/offset 由 kernel 从 GM 动态读取，tiling 期不再消费其数据，移出数据依赖；
    // shape 输入的 host 值（GetAndCheckOutputSize 经 ExtractTensorValue 读值）仍需保留
    .TilingInputsDataDependency({INPUT_IDX_SHAPE});
} // namespace optiling
