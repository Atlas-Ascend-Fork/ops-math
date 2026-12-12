/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SPACE_TO_BATCH_ND_COLLAPSED_SIMT_H
#define SPACE_TO_BATCH_ND_COLLAPSED_SIMT_H

#include "space_to_batch_nd_simt.h"

namespace SpaceToBatchNDCollapsedSimt {

using SpaceToBatchNDSimt::ExtractRemainder;
using SpaceToBatchNDSimt::FastDivisor;
using SpaceToBatchNDSimt::InitDivisor;
using SpaceToBatchNDSimt::MAX_AXES;
using SpaceToBatchNDSimt::THREADS;

struct AxisParams {
    FastDivisor blockExtent;
    uint32_t padBefore;
    uint32_t inputExtent;
    uint32_t inputStride;
};

struct GatherParams {
    FastDivisor inner;
    FastDivisor inputBatch;
    uint32_t batchStride;
    AxisParams axes[MAX_AXES];
};

template <typename Word, uint32_t AxisCount>
__simt_vf__ __aicore__ __launch_bounds__(THREADS) inline void Gather(__gm__ const Word* input, __gm__ Word* output,
                                                                     uint32_t start, uint32_t count,
                                                                     __ubuf__ const GatherParams* params)
{
    for (uint32_t local = threadIdx.x; local < count; local += blockDim.x) {
        const uint32_t outputIndex = start + local;
        uint32_t blockIndex = outputIndex;
        uint32_t inputIndex = ExtractRemainder(blockIndex, params->inner);
        inputIndex += ExtractRemainder(blockIndex, params->inputBatch) * params->batchStride;
        bool inBounds = true;
        for (uint32_t axis = AxisCount; axis > 0; --axis) {
            const auto& mapping = params->axes[axis - 1];
            const uint32_t blockDigit = ExtractRemainder(blockIndex, mapping.blockExtent);
            // Each output spatial extent is one, so only the block digit affects this coordinate.
            const uint32_t coordinate = blockDigit - mapping.padBefore;
            if (coordinate >= mapping.inputExtent) {
                inBounds = false;
                break;
            }
            inputIndex += coordinate * mapping.inputStride;
        }
        output[outputIndex] = inBounds ? input[inputIndex] : static_cast<Word>(0);
    }
}

template <typename Word, uint32_t AxisCount>
__aicore__ inline void GatherOnCore(GM_ADDR input, GM_ADDR output, uint32_t start, uint32_t count,
                                    const SpaceToBatchNDTilingData& tiling)
{
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> allocator;
    auto local = allocator.Alloc<uint32_t>(sizeof(GatherParams) / sizeof(uint32_t));
    auto* params = reinterpret_cast<__ubuf__ GatherParams*>(local.GetPhyAddr());

    uint32_t stride = static_cast<uint32_t>(tiling.inShape[AxisCount + 1]);
    InitDivisor(params->inner, stride);
    InitDivisor(params->inputBatch, static_cast<uint32_t>(tiling.inShape[0]));
    for (uint32_t axis = AxisCount; axis > 0; --axis) {
        auto& mapping = params->axes[axis - 1];
        InitDivisor(mapping.blockExtent, static_cast<uint32_t>(tiling.blockShape[axis - 1]));
        mapping.padBefore = static_cast<uint32_t>(tiling.padTop[axis - 1]);
        mapping.inputExtent = static_cast<uint32_t>(tiling.inShape[axis]);
        mapping.inputStride = stride;
        stride *= mapping.inputExtent;
    }
    params->batchStride = stride;

    AscendC::DataSyncBarrier<AscendC::MemDsbT::UB>();
    asc_vf_call<Gather<Word, AxisCount>>(dim3(THREADS), reinterpret_cast<__gm__ const Word*>(input),
                                         reinterpret_cast<__gm__ Word*>(output), start, count, params);
}

template <uint32_t ElementBytes>
__aicore__ inline void Process(GM_ADDR input, GM_ADDR output, const SpaceToBatchNDTilingData& tiling)
{
    using Word = std::conditional_t<ElementBytes == 1, uint8_t,
                                    std::conditional_t<ElementBytes == 2, uint16_t, uint32_t>>;
    const auto perCore = static_cast<uint32_t>(tiling.perCoreCount);
    const auto start = static_cast<uint32_t>(AscendC::GetBlockIdx()) * perCore;
    const auto remaining = static_cast<uint32_t>(tiling.totalCount) - start;
    const auto count = remaining < perCore ? remaining : perCore;
    switch (tiling.numSpatialDims) {
        case 1:
            GatherOnCore<Word, 1>(input, output, start, count, tiling);
            break;
        case 2:
            GatherOnCore<Word, 2>(input, output, start, count, tiling);
            break;
        case 3:
            GatherOnCore<Word, 3>(input, output, start, count, tiling);
            break;
        case 4:
            GatherOnCore<Word, 4>(input, output, start, count, tiling);
            break;
    }
}

} // namespace SpaceToBatchNDCollapsedSimt
#endif // SPACE_TO_BATCH_ND_COLLAPSED_SIMT_H
