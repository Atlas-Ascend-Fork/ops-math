/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <string>
#include <vector>
#include "graph/utils/type_utils.h"
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "atvoss/elewise/elewise_tiling.h"
#include "atvoss/elewise/elewise_base_struct.h"
#include "../../op_kernel/arch35/neg_dag.h"
#include "../../op_kernel/arch35/neg_struct.h"

using namespace NsNeg;
using namespace AscendC;
using namespace Ops::Base;

namespace optiling {

namespace {
constexpr uint32_t STRIDE_TWO_TARGET_BYTES = 4096;
constexpr uint32_t SMALL_TARGET_BYTES = 8192;
constexpr uint32_t MEDIUM_TARGET_BYTES = 16384;
constexpr uint32_t LARGE_TRANSFER_BYTES = 262144;

void ReportNegTilingError(const gert::TilingContext* context, const std::string& reason)
{
    const char* nodeName = context->GetNodeName();
    const char* opName = nodeName != nullptr ? nodeName : "nil";
    OP_LOGE_WITHOUT_REPORT(context, "%s", reason.c_str());
    const std::vector<const char*> keys = {"opName", "reason"};
    const std::vector<const char*> values = {opName, reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", keys, values);
}

ge::graphStatus SetLaunchParams(gert::TilingContext* context, uint64_t tilingKey, uint32_t blocks, size_t workspaceSize)
{
    auto* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = workspaceSize;
    const auto keyStatus = context->SetTilingKey(tilingKey);
    if (keyStatus != ge::GRAPH_SUCCESS) {
        ReportNegTilingError(context, "SetTilingKey(" + std::to_string(tilingKey) +
                                          ") failed, rc=" + std::to_string(static_cast<uint32_t>(keyStatus)));
        return ge::GRAPH_FAILED;
    }
    const auto blockStatus = context->SetBlockDim(blocks);
    if (blockStatus != ge::GRAPH_SUCCESS) {
        ReportNegTilingError(context, "SetBlockDim(" + std::to_string(blocks) +
                                          ") failed, rc=" + std::to_string(static_cast<uint32_t>(blockStatus)));
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

class NegTiling {
public:
    explicit NegTiling(gert::TilingContext* context) : tilingContext_(context) {}
    ge::graphStatus RunTiling();

private:
    ge::graphStatus CalcOutputDtype();
    ge::graphStatus CheckOutputDtype() const;
    ge::graphStatus CheckOutputShape() const;
    ge::graphStatus RunBaseTiling(uint32_t coreNum, uint64_t ubSize, size_t workspaceSize) const;

    ge::DataType outputDtype_ = ge::DT_UNDEFINED;
    gert::TilingContext* tilingContext_;
};

ge::graphStatus NegTiling::CalcOutputDtype()
{
    auto outputDesc = tilingContext_->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, outputDesc);
    outputDtype_ = outputDesc->GetDataType();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NegTiling::CheckOutputDtype() const
{
    auto inputDesc = tilingContext_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDesc);
    OP_CHECK_IF(outputDtype_ != inputDesc->GetDataType(),
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    tilingContext_->GetNodeName(), "x, y",
                    std::string(ge::TypeUtils::DataTypeToSerialString(inputDesc->GetDataType())) + ", " +
                        std::string(ge::TypeUtils::DataTypeToSerialString(outputDtype_)),
                    "The dtypes of x and y must be the same"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NegTiling::CheckOutputShape() const
{
    const auto inputDsc = tilingContext_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDsc);
    const auto outputDsc = tilingContext_->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, outputDsc);
    const auto& inputShape = inputDsc->GetStorageShape();
    const auto& outputShape = outputDsc->GetStorageShape();
    OP_CHECK_IF((inputShape != outputShape),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    tilingContext_->GetNodeName(), "x, y",
                    (Ops::Base::ToString(inputShape) + ", " + Ops::Base::ToString(outputShape)).c_str(),
                    "The shapes of x and y must be the same"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static uint32_t TargetBytes(uint32_t layout, uint64_t total, uint32_t maxCores)
{
    if (layout == NEG_STRIDE_TWO) {
        return STRIDE_TWO_TARGET_BYTES;
    }
    if (layout == NEG_ROWS) {
        return MEDIUM_TARGET_BYTES;
    }
    // Small transfers are latency-bound. Use two pipelined tiles per core
    // when a single wave of full tiles would exceed the AIV count.
    if (total <= MEDIUM_TARGET_BYTES) {
        return SMALL_TARGET_BYTES;
    }
    if (total <= LARGE_TRANSFER_BYTES) {
        return MEDIUM_TARGET_BYTES;
    }
    if (total > static_cast<uint64_t>(maxCores) * NEG_TILE_BYTES && total % (NEG_BUFFER_COUNT * NEG_TILE_BYTES) == 0) {
        return NEG_BUFFER_COUNT * NEG_TILE_BYTES;
    }
    return NEG_TILE_BYTES;
}

static uint32_t SelectLayout(NegFastTilingData& data, uint32_t layout, uint32_t bytes, uint32_t blocks)
{
    // Only equal-sized blocks may omit the tiling read. A single core uses
    // the exact transfer length even if perCore was rounded up for alignment.
    const bool full = blocks == 1 || data.count == blocks * data.perCore;
    if (full && data.pitch == NEG_PAIR_STRIDE * data.width) {
        const uint64_t length = static_cast<uint64_t>(blocks == 1 ? data.count : data.perCore) * bytes;
        const uint32_t rowBytes = layout == NEG_STRIDE_TWO ? 1 : data.width * bytes;
        for (uint32_t key = NEG_FIXED; key <= NEG_FIXED_LAST; ++key) {
            const auto& block = NEG_BLOCKS[key - NEG_FIXED];
            if (length == block.bytes && rowBytes == block.rowBytes) {
                return key;
            }
        }
    }
    if (data.perCore > NEG_TILE_BYTES / bytes) {
        return layout;
    }
    if (layout == NEG_DENSE_TILES) {
        if (data.count <= NEG_VECTOR_BYTES / bytes) {
            return NEG_VECTOR;
        }
        return blocks == 1 ? NEG_SINGLE : NEG_SPLIT;
    }
    if (layout == NEG_ROWS) {
        // Express the work in whole rows to remove device-side divisions.
        data.count /= data.width;
        data.perCore /= data.width;
        return NEG_ROW_BLOCK;
    }
    return layout;
}

static bool BuildFastTiling(gert::TilingContext* context, uint32_t bytes, uint32_t maxCores, NegFastTilingData& data,
                            uint32_t& blocks, uint32_t& layout)
{
    const auto* input = context->GetInputShape(0);
    const auto* output = context->GetOutputShape(0);
    if (input == nullptr || output == nullptr || bytes == 0) {
        return false;
    }
    const auto& x = input->GetStorageShape();
    const auto& y = output->GetStorageShape();
    const int64_t size = y.GetShapeSize();
    if (size <= 0 || size > INT32_MAX || y.GetDimNum() == 0 || y.GetDimNum() > NEG_MAX_DIM) {
        return false;
    }
    data.count = static_cast<uint32_t>(size);
    uint32_t align = NEG_VECTOR_BYTES / bytes;
    layout = NEG_DENSE_TILES;
    const bool transposed = x.GetDimNum() == 1 && y.GetDimNum() == NEG_TRANSPOSE_RANK;
    if (transposed) {
        if (y[0] <= 1 || y[1] <= 1 || !IsValidRowWidth(y[2], bytes) || x[0] != NEG_PAIR_STRIDE * size - y[2] ||
            x[0] > INT32_MAX || y[0] > INT32_MAX / (NEG_PAIR_STRIDE * y[2] * bytes)) {
            return false;
        }
        layout = NEG_TRANSPOSE;
        data.count = y[1];
        data.perCore = y[0];
        data.width = y[2];
    } else if (x != y) {
        // L2 packs strided views as [span] to [rows, width].
        if (x.GetDimNum() != 1 || y.GetDimNum() != NEG_ROW_RANK || x[0] <= size || x[0] > INT32_MAX || y[0] <= 1 ||
            y[1] <= 0 || y[1] > NEG_TILE_BYTES / bytes || (x[0] - y[1]) % (y[0] - 1) != 0) {
            return false;
        }
        data.width = y[1];
        data.pitch = (x[0] - y[1]) / (y[0] - 1);
        if (data.pitch > INT32_MAX / bytes) {
            return false;
        }
        if (data.width == 1 && data.pitch == NEG_PAIR_STRIDE) {
            layout = NEG_STRIDE_TWO;
        } else {
            if (!IsValidRowWidth(data.width, bytes)) {
                return false;
            }
            layout = NEG_ROWS;
            align = data.width;
        }
    }
    blocks = std::min(maxCores, data.count);
    if (!transposed) {
        const uint32_t target = TargetBytes(layout, size * bytes, maxCores) / bytes;
        const uint32_t cores = std::min(maxCores, (data.count + target - 1) / target);
        const uint64_t group = static_cast<uint64_t>(cores) * align;
        data.perCore = (data.count + group - 1) / group * align;
        blocks = (data.count + data.perCore - 1) / data.perCore;
        layout = SelectLayout(data, layout, bytes, blocks);
    }
    return true;
}

ge::graphStatus NegTiling::RunTiling()
{
    auto status = CalcOutputDtype();
    OP_CHECK_IF(status != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(tilingContext_, "CalcOutputDtype failed, rc=%u.", status),
                return ge::GRAPH_FAILED);
    status = CheckOutputDtype();
    OP_CHECK_IF(status != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(tilingContext_, "CheckOutputDtype failed, rc=%u.", status),
                return ge::GRAPH_FAILED);

    auto* platformInfo = tilingContext_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, platformInfo);
    platform_ascendc::PlatformAscendC platform(platformInfo);
    const uint32_t coreNum = platform.GetCoreNumAiv();
    if (coreNum == 0) {
        ReportNegTilingError(tilingContext_, "RunTiling failed, rc=" + std::to_string(ge::GRAPH_FAILED) +
                                                 ", platform GetCoreNumAiv returned 0, expected >= 1");
        return ge::GRAPH_FAILED;
    }
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (ubSize == 0) {
        ReportNegTilingError(tilingContext_, "RunTiling failed, rc=" + std::to_string(ge::GRAPH_FAILED) +
                                                 ", platform UB size is 0, expected > 0");
        return ge::GRAPH_FAILED;
    }

    if ((outputDtype_ == ge::DT_FLOAT || outputDtype_ == ge::DT_BF16) &&
        platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950) {
        NegFastTilingData data{};
        uint32_t blocks = 0;
        uint32_t layout = NEG_TILED;
        if (BuildFastTiling(tilingContext_, ge::GetSizeByDataType(outputDtype_), coreNum, data, blocks, layout)) {
            // Stride-two loads also fetch the skipped elements into each input buffer.
            const uint32_t inputTiles = data.width == 1 ? NEG_PAIR_STRIDE : 1;
            const uint32_t requiredBytes = NEG_BUFFER_COUNT * (inputTiles + 1) * NEG_TILE_BYTES;
            if (ubSize < requiredBytes) {
                ReportNegTilingError(tilingContext_, "RunTiling fast layout " + std::to_string(layout) +
                                                         " precheck failed, rc=" + std::to_string(ge::GRAPH_FAILED) +
                                                         ", UB bytes=" + std::to_string(ubSize) +
                                                         ", required=" + std::to_string(requiredBytes));
                return ge::GRAPH_FAILED;
            }
            auto* tiling = tilingContext_->GetTilingData<NegFastTilingData>();
            OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, tiling);
            *tiling = data;
            const uint32_t dtypeMode = outputDtype_ == ge::DT_FLOAT ? NEG_MODE_FP32 : NEG_MODE_BF16;
            const uint64_t key = GET_TPL_TILING_KEY(NEG_FAST_SCHEDULE, dtypeMode, layout);
            return SetLaunchParams(tilingContext_, key, blocks, 0);
        }
    }

    status = CheckOutputShape();
    OP_CHECK_IF(status != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(tilingContext_, "CheckOutputShape failed, rc=%u.", status),
                return ge::GRAPH_FAILED);
    return RunBaseTiling(coreNum, ubSize, platform.GetLibApiWorkSpaceSize());
}

template <typename OpDag>
ComputeParams GetComputeParams()
{
    ComputeParams params;
    params.maxDtypeBits = OpDag::MaxDtypeBytes * BITS_NUM;
    params.minDtypeBits = OpDag::MinDtypeBytes * BITS_NUM;
    params.extraSize = {0};
    params.bufferDivisor = {OpDag::BufferNum * params.maxDtypeBits};
    return params;
}

ge::graphStatus NegTiling::RunBaseTiling(uint32_t coreNum, uint64_t ubSize, size_t workspaceSize) const
{
    auto* tiling = tilingContext_->GetTilingData<EleBaseTilingData16B>();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, tiling);
    uint32_t dtypeMode = 0;
    ComputeParams compute;
    if (outputDtype_ == ge::DT_FLOAT16) {
        compute = GetComputeParams<NegNoCast<half>::OpDag>();
        dtypeMode = NEG_MODE_FP16;
    } else if (outputDtype_ == ge::DT_BF16) {
        compute = GetComputeParams<NegNeedCast<bfloat16_t>::OpDag>();
        dtypeMode = NEG_MODE_BF16;
    } else if (outputDtype_ == ge::DT_FLOAT) {
        compute = GetComputeParams<NegNoCast<float>::OpDag>();
        dtypeMode = NEG_MODE_FP32;
    } else if (outputDtype_ == ge::DT_INT32) {
        compute = GetComputeParams<NegNoCast<int32_t>::OpDag>();
        dtypeMode = NEG_MODE_INT32;
    } else if (outputDtype_ == ge::DT_INT8) {
        compute = GetComputeParams<NegNoCast<int8_t>::OpDag>();
        dtypeMode = NEG_MODE_INT8;
    } else if (outputDtype_ == ge::DT_INT64) {
        compute = GetComputeParams<NegNoCast<int64_t>::OpDag>();
        dtypeMode = NEG_MODE_INT64;
    } else {
        OP_LOGE_FOR_INVALID_DTYPE(tilingContext_->GetNodeName(), "y",
                                  ge::TypeUtils::DataTypeToSerialString(outputDtype_),
                                  "FLOAT16, BF16, FLOAT, INT32, INT8, INT64");
        return ge::GRAPH_FAILED;
    }

    // ElewiseTiling rounds down to a whole vector of the narrowest DAG type.
    const uint64_t requiredBytes = NEG_VECTOR_BYTES * compute.bufferDivisor[0] / compute.minDtypeBits;
    if (ubSize < requiredBytes) {
        const std::string reason = "RunBaseTiling DoTiling precheck failed, rc=" + std::to_string(ge::GRAPH_FAILED) +
                                   ", outputDtype=" + ge::TypeUtils::DataTypeToSerialString(outputDtype_) +
                                   ", UB bytes=" + std::to_string(ubSize) +
                                   ", required=" + std::to_string(requiredBytes);
        ReportNegTilingError(tilingContext_, reason);
        return ge::GRAPH_FAILED;
    }

    // Call the reporting layer directly. Both DoTiling wrappers would report the same failure again.
    ElewiseTilingParams params;
    params.shape = tilingContext_->GetOutputShape(0)->GetStorageShape();
    params.coreNum = coreNum;
    params.ubSize = ubSize;
    params.computeMap = {{0, compute}};
    ElewiseTilingData data{};
    const auto status = ElewiseTiling(params, data);
    OP_CHECK_IF(status != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(tilingContext_, "ElewiseTiling failed, rc=%u, outputDtype=%s.", status,
                                       ge::TypeUtils::DataTypeToSerialString(outputDtype_).c_str()),
                return ge::GRAPH_FAILED);
    tiling->dim0 = data.dim0;
    tiling->coreNum = data.coreNum;
    tiling->ubFormer = data.ubFormer;
    const uint64_t key = GET_TPL_TILING_KEY(NEG_BASE_SCHEDULE, dtypeMode, NEG_TILED);
    return SetLaunchParams(tilingContext_, key, data.blockNum, workspaceSize);
}

static ge::graphStatus TilingFuncNeg(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    NegTiling negTiling(context);
    return negTiling.RunTiling();
}

static ge::graphStatus TilingPrepareForNeg([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_OPTILING(Neg).Tiling(TilingFuncNeg).TilingParse<ElewiseCompileInfo>(TilingPrepareForNeg);
} // namespace optiling
