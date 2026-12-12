/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SPACE_TO_BATCH_ND_PACKED_SIMT_512_H
#define SPACE_TO_BATCH_ND_PACKED_SIMT_512_H

#include "space_to_batch_nd_collapsed_simt.h"
#include "space_to_batch_nd_simt_512.h"
#include "space_to_batch_nd_tiling_key.h"

namespace SpaceToBatchNDPackedSimt512 {

using SpaceToBatchNDSimt::ExtractRemainder;
using SpaceToBatchNDSimt::FastDivisor;
using SpaceToBatchNDSimt::GatherParams;
using SpaceToBatchNDSimt::InitDivisor;
using SpaceToBatchNDSimt512::THREADS;

__simt_callee__ inline uint32_t ExtractNonUnitRemainder(uint32_t& index, __ubuf__ const FastDivisor& divisor)
{
    if (divisor.value == 1) {
        return 0;
    }
    return ExtractRemainder(index, divisor);
}

template <uint32_t PacketBytes>
using PacketWord = std::conditional_t<PacketBytes == 2, uint16_t,
                                      std::conditional_t<PacketBytes == 4, uint32_t, uint64_t>>;

template <uint32_t PacketBytes, uint32_t AxisCount>
__simt_vf__ __aicore__ __launch_bounds__(THREADS) inline void Gather(__gm__ const PacketWord<PacketBytes>* input,
                                                                     __gm__ PacketWord<PacketBytes>* output,
                                                                     uint32_t start, uint32_t count,
                                                                     __ubuf__ const GatherParams* params)
{
    using Word = PacketWord<PacketBytes>;
    constexpr uint32_t wordsPerPacket = PacketBytes / sizeof(Word);
    for (uint32_t local = threadIdx.x; local < count; local += blockDim.x) {
        const uint32_t outputIndex = start + local;
        uint32_t outputBatch = outputIndex;
        uint32_t inputIndex = ExtractNonUnitRemainder(outputBatch, params->inner);
        uint32_t outputCoordinates[AxisCount];
        for (uint32_t axis = AxisCount; axis > 0; --axis) {
            outputCoordinates[axis - 1] = ExtractNonUnitRemainder(outputBatch, params->axes[axis - 1].outputExtent);
        }

        uint32_t blockIndex = outputBatch;
        inputIndex += ExtractNonUnitRemainder(blockIndex, params->inputBatch) * params->batchStride;
        bool inBounds = true;
        for (uint32_t axis = AxisCount; axis > 0; --axis) {
            const auto& mapping = params->axes[axis - 1];
            const uint32_t blockDigit = ExtractNonUnitRemainder(blockIndex, mapping.blockExtent);
            const uint32_t coordinate = outputCoordinates[axis - 1] * mapping.blockExtent.value + blockDigit -
                                        mapping.padBefore;
            if (coordinate >= mapping.inputExtent) {
                inBounds = false;
                break;
            }
            inputIndex += coordinate * mapping.inputStride;
        }

        const uint32_t outputWord = outputIndex * wordsPerPacket;
        const uint32_t inputWord = inputIndex * wordsPerPacket;
        output[outputWord] = inBounds ? input[inputWord] : static_cast<Word>(0);
        if constexpr (wordsPerPacket == 2) {
            // A 16-byte packet consists of two naturally aligned 64-bit transfers.
            output[outputWord + 1] = inBounds ? input[inputWord + 1] : static_cast<Word>(0);
        }
    }
}

template <uint32_t PacketBytes, uint32_t AxisCount>
__aicore__ inline void GatherOnCore(GM_ADDR input, GM_ADDR output, uint32_t inner, uint32_t start, uint32_t count,
                                    const SpaceToBatchNDTilingData& tiling)
{
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> allocator;
    auto local = allocator.Alloc<uint32_t>(sizeof(GatherParams) / sizeof(uint32_t));
    auto* params = reinterpret_cast<__ubuf__ GatherParams*>(local.GetPhyAddr());

    uint32_t stride = inner;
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

    using Word = PacketWord<PacketBytes>;
    AscendC::DataSyncBarrier<AscendC::MemDsbT::UB>();
    asc_vf_call<Gather<PacketBytes, AxisCount>>(dim3(THREADS), reinterpret_cast<__gm__ const Word*>(input),
                                                reinterpret_cast<__gm__ Word*>(output), start, count, params);
}

template <uint32_t ElementBytes, uint32_t PacketBytes>
__aicore__ inline bool TryProcess(GM_ADDR input, GM_ADDR output, uint32_t inner, const SpaceToBatchNDTilingData& tiling)
{
    if constexpr (PacketBytes <= ElementBytes) {
        return false;
    } else {
        constexpr uint32_t packetElems = PacketBytes / ElementBytes;
        const uint64_t addresses = reinterpret_cast<uint64_t>(input) | reinterpret_cast<uint64_t>(output);
        if (addresses % PacketBytes != 0 || inner % packetElems != 0 || tiling.totalCount % packetElems != 0 ||
            tiling.perCoreCount % packetElems != 0) {
            return false;
        }

        const auto perCore = static_cast<uint32_t>(tiling.perCoreCount) / packetElems;
        const auto start = static_cast<uint32_t>(AscendC::GetBlockIdx()) * perCore;
        const auto remaining = static_cast<uint32_t>(tiling.totalCount) / packetElems - start;
        const auto count = remaining < perCore ? remaining : perCore;
        inner /= packetElems;
        switch (tiling.numSpatialDims) {
            case 1:
                GatherOnCore<PacketBytes, 1>(input, output, inner, start, count, tiling);
                break;
            case 2:
                GatherOnCore<PacketBytes, 2>(input, output, inner, start, count, tiling);
                break;
            case 3:
                GatherOnCore<PacketBytes, 3>(input, output, inner, start, count, tiling);
                break;
            case 4:
                GatherOnCore<PacketBytes, 4>(input, output, inner, start, count, tiling);
                break;
        }
        return true;
    }
}

template <uint32_t ElementBytes>
__aicore__ inline void Process(GM_ADDR input, GM_ADDR output, const SpaceToBatchNDTilingData& tiling)
{
    const auto inner = static_cast<uint32_t>(tiling.inShape[tiling.numSpatialDims + 1]);
    const uint32_t rowBytes = inner * ElementBytes;
    // On DAV_3510 the 256-byte cache line is divisible by every supported packet width.
    const uint32_t rowAlignment = rowBytes & (0U - rowBytes);
    const uint32_t packetBytes = rowAlignment < SPACE_TO_BATCH_ND_MAX_PACKET_BYTES ? rowAlignment :
                                                                                     SPACE_TO_BATCH_ND_MAX_PACKET_BYTES;
    bool processed = false;
    switch (packetBytes) {
        case 2:
            processed = TryProcess<ElementBytes, 2>(input, output, inner, tiling);
            break;
        case 4:
            processed = TryProcess<ElementBytes, 4>(input, output, inner, tiling);
            break;
        case 8:
            processed = TryProcess<ElementBytes, 8>(input, output, inner, tiling);
            break;
        case 16:
            processed = TryProcess<ElementBytes, 16>(input, output, inner, tiling);
            break;
    }
    if (processed) {
        return;
    }

    // Reconstruct the parent key from the original tiling fields.
    bool allOutputAxesUnit = true;
    bool hasPadding = false;
    for (int64_t axis = 0; axis < tiling.numSpatialDims; ++axis) {
        allOutputAxesUnit &= tiling.outShape[axis + 1] == 1;
        hasPadding |= tiling.padTop[axis] != 0 || tiling.padBottom[axis] != 0;
    }
    if (allOutputAxesUnit && hasPadding) {
        SpaceToBatchNDCollapsedSimt::Process<ElementBytes>(input, output, tiling);
    } else {
        SpaceToBatchNDSimt::Process<ElementBytes>(input, output, tiling);
    }
}

} // namespace SpaceToBatchNDPackedSimt512
#endif // SPACE_TO_BATCH_ND_PACKED_SIMT_512_H
