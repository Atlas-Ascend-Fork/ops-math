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
 * \file drop_out_v3_tiling_arch35.cpp
 * \brief DropOutV3 SIMD tiling：CRTP 基类公共流程 + 本文件仅含配置构建（outputSize/vec/buffer 表）/
 *        prob 语义参数 / 注册。
 */

#include "drop_out_v3_tiling_arch35.h"
#include <cmath>
#include <string>
#include "util/fp16.h"
#include "util/bfloat16.h"

namespace optiling {

namespace {
constexpr uint16_t INPUT_IDX_X = 0;
constexpr uint16_t INPUT_IDX_P = 2;
constexpr uint16_t INPUT_IDX_SEED = 3;
constexpr uint16_t INPUT_IDX_OFFSET = 4;
constexpr uint16_t OUTPUT_IDX_Y = 0;
constexpr uint16_t OUTPUT_IDX_MASK = 1;
constexpr int64_t MASK_ALIGN_SIZE = 128;
constexpr int64_t UINT8_BIT_SIZE = 8;
constexpr int64_t NUM_2 = 2;
constexpr int64_t NUM_16 = 16;
} // namespace

RandomSimdTilingConfig DropOutV3Tiling::BuildOpConfig(gert::TilingContext* context)
{
    RandomSimdTilingConfig config;

    int64_t xSize = -1;
    int64_t maskSize = -1;
    if (context != nullptr) {
        auto inputShape = context->GetRequiredInputShape(INPUT_IDX_X);
        if (inputShape != nullptr) {
            auto storageShape = inputShape->GetStorageShape();
            xSize = storageShape.IsScalar() ? 1 : storageShape.GetShapeSize();
            maskSize = Ops::Base::CeilAlign(xSize, MASK_ALIGN_SIZE) / UINT8_BIT_SIZE;
        }
    }

    config.inputCheckRules = {
        {INPUT_IDX_X, {{ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}, -1, {}, nullptr}},
        {INPUT_IDX_P, {{ge::DT_DOUBLE, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}, -1, {}, nullptr}},
        {INPUT_IDX_SEED, {{ge::DT_INT32, ge::DT_INT64}, 1, {}, nullptr}},
        {INPUT_IDX_OFFSET, {{ge::DT_INT64}, 2, {}, nullptr}}};
    config.outputCheckRules = {{OUTPUT_IDX_Y, {{ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}, xSize, {}, nullptr}},
                               {OUTPUT_IDX_MASK, {{ge::DT_UINT8}, maskSize, {}, nullptr}}};

    int64_t ySizeofT = 4; // desc 获取失败时按 fp32 宽度兜底
    auto yDescPtr = context->GetOutputDesc(OUTPUT_IDX_Y);
    if (yDescPtr != nullptr) {
        ySizeofT = static_cast<int64_t>(ge::GetSizeByDataType(yDescPtr->GetDataType()));
    }
    config.outSizeofT = ySizeofT;
    config.outputSize = xSize;

    int64_t xSizeofT = 4; // desc 获取失败时按 fp32 宽度兜底
    auto xDescPtr = context->GetRequiredInputDesc(INPUT_IDX_X);
    if (xDescPtr != nullptr) {
        xSizeofT = static_cast<int64_t>(ge::GetSizeByDataType(xDescPtr->GetDataType()));
    }

    // vec 计算（xSizeofT 非正视作非法 dtype：vec 取 1，由 CheckTensorList 的 dtype 校验正式拒绝）
    config.vec = 1;
    if (xSizeofT > 0 && xSize % NUM_2 == 0) {
        uint32_t vec = static_cast<uint32_t>(NUM_16 / xSizeofT);
        while (static_cast<uint64_t>(xSize) % vec != 0) {
            vec /= NUM_2;
        }
        config.vec = vec;
    }

    // UB buffer 描述表（3 字段：元素字节乘数 / 元素字节除数 / buffer 个数 1单 2双）：
    config.ubBuffers = {
        {xSizeofT, 1, NUM_2},       // input 双 buffer
        {1, UINT8_BIT_SIZE, NUM_2}, // mask 位图（每 8 个输出元素占 1 字节），双 buffer
    };

    return config;
}

ge::graphStatus DropOutV3Tiling::FillOpTilingData()
{
    auto pTensor = RandomBase::context_->GetRequiredInputTensor(INPUT_IDX_P);
    OP_CHECK_NULL_WITH_CONTEXT(context_, pTensor);
    if (pTensor->GetShapeSize() <= 0) {
        std::string valueStr = std::to_string(pTensor->GetShapeSize());
        std::string reasonMsg = "shape size of prob tensor must be greater than 0";
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(RandomBase::opName_, "shape size of prob tensor", valueStr.c_str(),
                                                  reasonMsg.c_str());
        return ge::GRAPH_FAILED;
    }
    auto pDescPtr = RandomBase::context_->GetRequiredInputDesc(INPUT_IDX_P);
    OP_CHECK_NULL_WITH_CONTEXT(context_, pDescPtr);
    float prob = 0.0f;
    switch (pDescPtr->GetDataType()) {
        case ge::DT_DOUBLE: {
            prob = static_cast<float>(double(1) - pTensor->GetData<double>()[0]);
            break;
        }
        case ge::DT_FLOAT16: {
            auto srcP = pTensor->GetData<Ops::Base::fp16_t>()[0];
            prob = 1.0f - srcP.toFloat();
            break;
        }
        case ge::DT_BF16: {
            float srcP = pTensor->GetData<Ops::Base::bfloat16>()[0];
            prob = 1.0f - srcP;
            break;
        }
        case ge::DT_FLOAT: {
            prob = 1.0f - pTensor->GetData<float>()[0];
            break;
        }
        default: {
            std::string valueStr = Ops::Base::ToString(pDescPtr->GetDataType());
            std::string reasonMsg = "Unsupported p dtype, must be in [DT_FLOAT, DT_FLOAT16, DT_BF16, DT_DOUBLE]";
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(RandomBase::opName_, "input p", valueStr.c_str(), reasonMsg.c_str());
            return ge::GRAPH_FAILED;
        }
    }
    if (!std::isfinite(prob) || prob < 0.0f || prob > 1.0f) {
        std::string valueStr = std::to_string(1.0f - prob);
        std::string reasonMsg = "The value of p has to be between 0 and 1";
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(RandomBase::opName_, "input p", valueStr.c_str(), reasonMsg.c_str());
        return ge::GRAPH_FAILED;
    }
    RandomBase::tilingData_.prob = prob;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4DropOutV3(gert::TilingContext* context)
{
    OP_LOGD(context, "Tiling running.");
    DropOutV3Tiling tiling(context);
    return tiling.DoTiling();
}

static ge::graphStatus TilingPrepare4DropOutV3(gert::TilingParseContext* context)
{
    return RandomTilingParseArch35(context, "DropOutV3");
}

IMPL_OP_OPTILING(DropOutV3)
    .Tiling(Tiling4DropOutV3)
    .TilingParse<RandomOperatorCompileInfo>(TilingPrepare4DropOutV3)
    .TilingInputsDataDependency({INPUT_IDX_P});
} // namespace optiling
