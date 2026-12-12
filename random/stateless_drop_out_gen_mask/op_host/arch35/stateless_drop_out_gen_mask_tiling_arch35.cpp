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
 * \file stateless_drop_out_gen_mask_tiling_arch35.cpp
 * \brief A5 (DAV_3510)/A6 (DAV_9201/DAV_9202) 通用 tiling 实现：
 *        1. key/counter 元数据经 tilingData 下发，seed/offset 由 kernel 从 GM 直接读取；
 *        2. A6 (DAV_9201/DAV_9202) 核间对齐粒度为 32（DV121），其余平台沿用 256，
 *           通过运行时 NpuArch 精确匹配隔离，A5/A6 共用本文件。
 */
#include "platform/platform_infos_def.h"
#include "platform/platform_ascendc.h"
#include "op_common/op_host/util/platform_util.h"
#include "../../../random_common/op_host/arch35/random_tiling_base.h"
#include "exe_graph/runtime/shape.h"
#include "op_host/tiling_base_class.h"
#include "stateless_drop_out_gen_mask_tiling_arch35.h"
#include "log/log.h"
#include <string>
#include "register/op_impl_registry.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace ge;

namespace optiling {

static constexpr int64_t IN_SHAPE_IDX = 0;
static constexpr int64_t IN_PROB_IDX = 1;
static constexpr int64_t IN_SEED_IDX = 2;
static constexpr int64_t IN_SEED1_IDX = 3;
static constexpr int64_t IN_OFFSET_IDX = 4;
static constexpr int64_t OUT_Y_IDX = 0;
static constexpr uint64_t BUFFER_NUM = 2;
static constexpr uint64_t EXIST_NODE_NUM = 3;
static constexpr uint64_t CORE_ALIGN_SIZE = 256;
static constexpr uint64_t CORE_ALIGN_SIZE_DV121 = 32; // A6 (DAV_9201/DAV_9202) 核间对齐粒度
static constexpr uint64_t UB_ALIGN_SIZE = 256;
static constexpr uint64_t REGBASE_CCEC_CACHE_SIZE = 8 * 1024;
static constexpr uint32_t RIGHT_SHIFT_NUM = 32;
static constexpr uint32_t INT32_SIZE = 4;
static constexpr uint32_t INT64_SIZE = 8;
static constexpr int64_t MAX_OFFSET_ELEM_COUNT = 2;

// ========== 仅需配置校验规则+特定字段回调函数 ==========
OpTilingConfig StatelessDropOutGenMaskTiling::BuildOpConfig()
{
    OpTilingConfig config;
    config.inputCheckRules = {
        // 输入索引:  dtype列表，shapeSize，dim_num
        {0, {{ge::DT_INT32, ge::DT_INT64}, -1, {1}, nullptr}},              // shape
        {1, {{ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16}, 1, {}, nullptr}}, // prob
        {2, {{ge::DT_INT32, ge::DT_INT64}, 1, {}, nullptr}},                // seed
        {3, {{ge::DT_INT32, ge::DT_INT64}, 1, {}, nullptr}},                // seed1
    };

    config.optionalInputCheckRules = {
        {4, {{ge::DT_INT64}, -1, {}, nullptr}}, // offset (可选输入)
    };

    config.outputCheckRules = {// 输出索引:  dtype列表，shapeSize，dim_num
                               {0, {{ge::DT_UINT8}, -1, {1, 2, 3, 4, 5, 6, 7, 8}, nullptr}}}; // y

    // 获取output_size：输入0(shape)的shapeSize
    config.getOutputSize = [](gert::TilingContext* ctx, int64_t& shapeSize) -> ge::graphStatus {
        // 获取Input ShapeSize
        gert::Shape constShape;
        auto ret = ExtractTensorValue(ctx, 0, constShape);
        if (ret != ge::GRAPH_SUCCESS) {
            // ExtractTensorValue has already reported the first error on every reachable
            // failure path (null tensor/desc/data via OP_CHECK_NULL_WITH_CONTEXT); the bad
            // dtype path is unreachable here because CheckInputsOutputsAndAttrs formally
            // reports EZ0020 first. Keep the PLOG context only, avoid duplicate EZ9999.
            OP_LOGE_WITHOUT_REPORT(ctx->GetNodeName(), "GetOutputSize failed");
            return ret;
        }
        shapeSize = 1;
        uint32_t shapeRank = constShape.GetDimNum();
        for (uint32_t idx = 0; idx < shapeRank; idx++) {
            int64_t dim = static_cast<int64_t>(constShape.GetDim(idx));
            if (dim < 0) {
                std::string valueStr = std::to_string(dim);
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(ctx->GetNodeName(), "input shape", valueStr.c_str(),
                                                         "each dim of input shape must be nonnegative");
                return ge::GRAPH_FAILED;
            }
            shapeSize *= dim;
        }
        if (shapeSize == 0) {
            std::string valueStr = std::to_string(shapeSize);
            std::string reasonMsg = "input shape should not be empty tensor";
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(ctx->GetNodeName(), "input shape", valueStr.c_str(),
                                                      reasonMsg.c_str());
            return ge::GRAPH_FAILED;
        }

        return ge::GRAPH_SUCCESS;
    };

    // key/counter 由 kernel 从 GM 直接读取，tiling 侧不再做 D2H memcpy
    // 通过 key[] 传递元数据给 kernel：key[0]=offsetElemCount, key[1]=seedByteSize
    config.getKeyAndCounter = []([[maybe_unused]] gert::TilingContext* ctx, uint32_t key[2],
                                 uint32_t counter[4]) -> ge::graphStatus {
        counter[0] = 0;
        counter[1] = 0;
        counter[2] = 0;
        counter[3] = 0;

        // offset element count (shape info, no D2H needed)
        auto offsetTensor = ctx->GetOptionalInputTensor(IN_OFFSET_IDX);
        uint32_t offsetElemCount = 0;
        if (offsetTensor != nullptr) {
            int64_t offsetShapeSize = offsetTensor->GetShapeSize();
            if (offsetShapeSize < 0 || offsetShapeSize > MAX_OFFSET_ELEM_COUNT) {
                std::string valueStr = std::to_string(offsetShapeSize);
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(ctx->GetNodeName(), "offset", valueStr.c_str(),
                                                          "offset element count must be in [0, 2]");
                return ge::GRAPH_FAILED;
            }
            offsetElemCount = static_cast<uint32_t>(offsetShapeSize);
        }
        key[0] = offsetElemCount;

        // seed byte size: 4 for INT32, 8 for INT64 (dtype info, no D2H needed)
        auto seedDesc = ctx->GetRequiredInputDesc(IN_SEED_IDX);
        uint32_t seedByteSize = 8;
        if (seedDesc != nullptr) {
            auto seedDtype = seedDesc->GetDataType();
            seedByteSize = (seedDtype == ge::DT_INT32) ? INT32_SIZE : INT64_SIZE;
        }
        key[1] = seedByteSize;

        return ge::GRAPH_SUCCESS;
    };

    config.ubAlignSize = UB_ALIGN_SIZE;

    config.getBufferNum = [](gert::TilingContext* ctx, int64_t& bufNum) -> ge::graphStatus {
        auto outDesc = ctx->GetOutputDesc(0);
        OP_CHECK_NULL_WITH_CONTEXT(ctx, outDesc);
        bufNum = sizeof(uint32_t) + sizeof(float) * BUFFER_NUM + sizeof(float) * BUFFER_NUM;
        return ge::GRAPH_SUCCESS;
    };

    config.coreAlignSize = CORE_ALIGN_SIZE;
    config.isNeedSyncAll = true;
    return config;
}

StatelessDropOutGenMaskTiling::StatelessDropOutGenMaskTiling(gert::TilingContext* context)
    : RandomTilingArch35(context, BuildOpConfig())
{
    // A6 (DAV_9201/DAV_9202) 使用 32 核间对齐，其余平台沿用公共配置的 256 对齐
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE(context->GetNodeName(), "platformInfo is nullptr!");
        return;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    config_.coreAlignSize = (ascendcPlatform.GetCurNpuArch() == Ops::Base::DAV_9201 ||
                             ascendcPlatform.GetCurNpuArch() == Ops::Base::DAV_9202) ?
                                CORE_ALIGN_SIZE_DV121 :
                                CORE_ALIGN_SIZE;
}

static ge::graphStatus TilingPrepare4StatelessDropOutGenMaskTiling(gert::TilingParseContext* context)
{
    return RandomTilingParseArch35(context, "StatelessDropOutGenMask");
}

static ge::graphStatus TilingStatelessDropOutGenMask(gert::TilingContext* tilingContext)
{
    OP_LOGD(tilingContext, "Entering TilingStatelessDropOutGenMask");
    StatelessDropOutGenMaskTiling tilingObj(tilingContext);
    return tilingObj.DoTiling();
}

IMPL_OP_OPTILING(StatelessDropOutGenMask)
    .Tiling(TilingStatelessDropOutGenMask)
    .TilingParse<RandomOperatorCompileInfo>(TilingPrepare4StatelessDropOutGenMaskTiling)
    .TilingInputsDataDependency({IN_SHAPE_IDX, IN_PROB_IDX});
} // namespace optiling
