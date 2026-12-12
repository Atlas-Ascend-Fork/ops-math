/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SPACE_TO_BATCH_ND_SIMT_512_H
#define SPACE_TO_BATCH_ND_SIMT_512_H

#include <type_traits>

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "simt_api/common_functions.h"
#include "space_to_batch_nd_tiling_data.h"

namespace SpaceToBatchNDSimt512 {

constexpr uint32_t THREADS = 512;
constexpr uint32_t MAX_AXES = 4;

struct FastDivisor {
    uint32_t value;
    uint32_t magic;
    uint32_t shift;
};

struct AxisParams {
    FastDivisor outputExtent;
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

__aicore__ inline void InitDivisor(__ubuf__ FastDivisor& divisor, uint32_t value)
{
    uint32_t magic = 0;
    uint32_t shift = 0;
    AscendC::GetUintDivMagicAndShift<uint32_t>(magic, shift, value);
    divisor.value = value;
    divisor.magic = magic;
    divisor.shift = shift;
}

__simt_callee__ inline uint32_t ExtractRemainder(uint32_t& index, __ubuf__ const FastDivisor& divisor)
{
    const uint32_t quotient = AscendC::Simt::UintDiv<uint32_t>(index, divisor.magic, divisor.shift);
    const uint32_t remainder = index - quotient * divisor.value;
    index = quotient;
    return remainder;
}

template <typename Word, uint32_t AxisCount>
__simt_vf__ __aicore__ __launch_bounds__(THREADS) inline void Gather(__gm__ const Word* input, __gm__ Word* output,
                                                                     uint32_t start, uint32_t count,
                                                                     __ubuf__ const GatherParams* params)
{
    for (uint32_t local = threadIdx.x; local < count; local += blockDim.x) {
        const uint32_t outputIndex = start + local;
        uint32_t outputBatch = outputIndex;
        uint32_t inputIndex = ExtractRemainder(outputBatch, params->inner);
        uint32_t outputCoordinates[AxisCount];
        for (uint32_t axis = AxisCount; axis > 0; --axis) {
            outputCoordinates[axis - 1] = ExtractRemainder(outputBatch, params->axes[axis - 1].outputExtent);
        }

        uint32_t blockIndex = outputBatch;
        inputIndex += ExtractRemainder(blockIndex, params->inputBatch) * params->batchStride;
        bool inBounds = true;
        for (uint32_t axis = AxisCount; axis > 0; --axis) {
            const auto& mapping = params->axes[axis - 1];
            const uint32_t blockDigit = ExtractRemainder(blockIndex, mapping.blockExtent);
            // An unsigned underflow from left padding also fails the upper-bound check.
            const uint32_t coordinate = outputCoordinates[axis - 1] * mapping.blockExtent.value + blockDigit -
                                        mapping.padBefore;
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
        InitDivisor(mapping.outputExtent, static_cast<uint32_t>(tiling.outShape[axis]));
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

} // namespace SpaceToBatchNDSimt512
#endif // SPACE_TO_BATCH_ND_SIMT_512_H
