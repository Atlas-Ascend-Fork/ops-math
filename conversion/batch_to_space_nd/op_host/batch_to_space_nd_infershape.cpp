/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "op_api/op_util.h"
#include "op_host/util/shape_util.h"
#include "common/inc/op_host/infershape_const_util.h"

using namespace ge;
namespace ops {
namespace {
inline bool SafeAddI64(int64_t a, int64_t b, int64_t& r) { return !__builtin_add_overflow(a, b, &r); }
inline bool SafeSubI64(int64_t a, int64_t b, int64_t& r) { return !__builtin_sub_overflow(a, b, &r); }
inline bool SafeMulI64(int64_t a, int64_t b, int64_t& r) { return !__builtin_mul_overflow(a, b, &r); }
} // namespace
// 输入索引
static constexpr size_t INPUT_IDX_X = 0;
static constexpr size_t INPUT_IDX_BLOCK_SHAPE = 1;
static constexpr size_t INPUT_IDX_CROPS = 2;
// 输出索引
static constexpr size_t OUTPUT_IDX_Y = 0;
// 未知维度值
static constexpr int64_t UNKNOWN_DIM = -1;
// crops 第二维的长度
static constexpr size_t CROPS_LENGTH = 2;
// x 最小/最大秩
static constexpr size_t MIN_X_RANK = 2;
static constexpr size_t MAX_X_RANK = 8;
// block_shape 秩
static constexpr size_t BLOCK_SHAPE_RANK = 1;

class BatchToSpaceNDInferShapeHelper {
public:
    explicit BatchToSpaceNDInferShapeHelper(gert::InferShapeContext* context) : context_(context) {}

    ge::graphStatus Inference();

private:
    ge::graphStatus Init();
    void AppendBatchDim();
    ge::graphStatus AppendSpatialDims();
    void AppendRemainDims();

private:
    gert::InferShapeContext* context_;
    const gert::Shape* xShape_{nullptr};
    gert::Shape* yShape_{nullptr};
    size_t blockNum_{0};
    gert::Shape blockVec_;
    gert::Shape cropsVec_;
    bool isConstBlock_{false};
    bool isConstCrops_{false};
};

ge::graphStatus BatchToSpaceNDInferShapeHelper::Init()
{
    xShape_ = context_->GetInputShape(INPUT_IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShape_);

    const gert::Tensor* blockTensor = context_->GetInputTensor(INPUT_IDX_BLOCK_SHAPE);
    OP_CHECK_NULL_WITH_CONTEXT(context_, blockTensor);
    blockNum_ = static_cast<size_t>(blockTensor->GetShapeSize());

    const gert::Tensor* cropsTensor = context_->GetInputTensor(INPUT_IDX_CROPS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, cropsTensor);

    yShape_ = context_->GetOutputShape(OUTPUT_IDX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yShape_);

    if (IsConstTensor(blockTensor)) {
        isConstBlock_ = true;
        OP_CHECK_IF(!Ops::Math::TryGetConstIntToShape(context_, INPUT_IDX_BLOCK_SHAPE, blockVec_),
                    OP_LOGE(context_, "Get block_shape tensor data failed!"), return ge::GRAPH_FAILED);
    }

    if (IsConstTensor(cropsTensor)) {
        isConstCrops_ = true;
        OP_CHECK_IF(!Ops::Math::TryGetConstIntToShape(context_, INPUT_IDX_CROPS, cropsVec_),
                    OP_LOGE(context_, "Get crops tensor data failed!"), return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

void BatchToSpaceNDInferShapeHelper::AppendBatchDim()
{
    // batch
    int64_t batch = xShape_->GetDim(0);
    if (batch != UNKNOWN_DIM) {
        for (size_t i = 0; i < blockNum_; ++i) {
            batch = batch / blockVec_.GetDim(i);
        }
    }
    yShape_->AppendDim(batch);
}

ge::graphStatus BatchToSpaceNDInferShapeHelper::AppendSpatialDims()
{
    // spatial shape
    for (size_t i = 1; i <= blockNum_; ++i) {
        size_t j = i - 1;
        if (xShape_->GetDim(i) != UNKNOWN_DIM && isConstCrops_) {
            int64_t totalCrop = 0;
            OP_CHECK_IF(
                !SafeAddI64(cropsVec_.GetDim(CROPS_LENGTH * j), cropsVec_.GetDim(CROPS_LENGTH * j + 1), totalCrop),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "crops", "overflow",
                                                      "The sum of crops overflows int64"),
                return ge::GRAPH_FAILED);
            int64_t expanded = 0;
            OP_CHECK_IF(!SafeMulI64(xShape_->GetDim(i), blockVec_.GetDim(j), expanded),
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "x", "overflow",
                                                              "The product of x dim and block_shape overflows int64"),
                        return ge::GRAPH_FAILED);
            int64_t outDim = 0;
            OP_CHECK_IF(!SafeSubI64(expanded, totalCrop, outDim),
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "y", "overflow",
                                                              "The output dimension overflows int64"),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                outDim < 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "y", std::to_string(outDim).c_str(),
                                                      "The output spatial dimension must be non-negative"),
                return ge::GRAPH_FAILED);
            yShape_->AppendDim(outDim);
        } else {
            yShape_->AppendDim(UNKNOWN_DIM);
        }
    }
    return ge::GRAPH_SUCCESS;
}

void BatchToSpaceNDInferShapeHelper::AppendRemainDims()
{
    // remain shape
    for (size_t i = blockNum_ + 1; i < xShape_->GetDimNum(); ++i) {
        yShape_->AppendDim(xShape_->GetDim(i));
    }
}

ge::graphStatus BatchToSpaceNDInferShapeHelper::Inference()
{
    auto ret = Init();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    const gert::Shape* blockShape = context_->GetInputShape(INPUT_IDX_BLOCK_SHAPE);
    OP_CHECK_NULL_WITH_CONTEXT(context_, blockShape);
    OP_CHECK_IF(blockShape->GetDimNum() != BLOCK_SHAPE_RANK,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context_->GetNodeName(), "block_shape", std::to_string(blockShape->GetDimNum()).c_str(),
                    "The shape dim of block_shape must be " + std::to_string(BLOCK_SHAPE_RANK)),
                return ge::GRAPH_FAILED);

    if (!isConstBlock_) {
        Ops::Base::SetUnknownRank(*yShape_);
        return ge::GRAPH_SUCCESS;
    }

    for (size_t i = 0; i < blockNum_; ++i) {
        OP_CHECK_IF(blockVec_.GetDim(i) <= 0,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "block_shape", "non-positive",
                                                          "The value of block_shape must be greater than zero"),
                    return ge::GRAPH_FAILED);
    }

    if (Ops::Base::IsUnknownRank(*xShape_)) {
        Ops::Base::SetUnknownRank(*yShape_);
        return ge::GRAPH_SUCCESS;
    }

    const size_t xRank = xShape_->GetDimNum();
    OP_CHECK_IF(xRank < MIN_X_RANK || xRank > MAX_X_RANK || blockNum_ == 0 || blockNum_ >= xRank,
                OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                    context_->GetNodeName(), "x and block_shape",
                    (std::to_string(xRank) + "," + std::to_string(blockNum_)).c_str(),
                    "The rank of x must be in [" + std::to_string(MIN_X_RANK) + ", " + std::to_string(MAX_X_RANK) +
                        "] and greater than the length of block_shape"),
                return ge::GRAPH_FAILED);

    const gert::Shape* cropsShape = context_->GetInputShape(INPUT_IDX_CROPS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, cropsShape);
    OP_CHECK_IF(
        cropsShape->GetDimNum() != CROPS_LENGTH || cropsShape->GetDim(0) != static_cast<int64_t>(blockNum_) ||
            cropsShape->GetDim(1) != static_cast<int64_t>(CROPS_LENGTH),
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            context_->GetNodeName(), "crops", Ops::Base::ToString(*cropsShape).c_str(),
            "The shape of crops must be [" + std::to_string(blockNum_) + ", " + std::to_string(CROPS_LENGTH) + "]"),
        return ge::GRAPH_FAILED);
    if (isConstCrops_) {
        OP_CHECK_IF(cropsVec_.GetDimNum() < blockNum_ * CROPS_LENGTH,
                    OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                        context_->GetNodeName(), "crops", std::to_string(cropsVec_.GetDimNum()).c_str(),
                        "The element count of crops must be at least " + std::to_string(blockNum_ * CROPS_LENGTH)),
                    return ge::GRAPH_FAILED);
        for (size_t i = 0; i < blockNum_ * CROPS_LENGTH; ++i) {
            OP_CHECK_IF(cropsVec_.GetDim(i) < 0,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "crops",
                                                              std::to_string(cropsVec_.GetDim(i)).c_str(),
                                                              "Each value of crops must be non-negative"),
                        return ge::GRAPH_FAILED);
        }
    }

    yShape_->SetDimNum(0);
    AppendBatchDim();
    if (AppendSpatialDims() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    AppendRemainDims();

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Infershape4BatchToSpaceND(gert::InferShapeContext* context)
{
    BatchToSpaceNDInferShapeHelper helper(context);
    return helper.Inference();
}

IMPL_OP_INFERSHAPE(BatchToSpaceND)
    .InferShape(Infershape4BatchToSpaceND)
    .InputsDataDependency({INPUT_IDX_BLOCK_SHAPE, INPUT_IDX_CROPS});
} // namespace ops
