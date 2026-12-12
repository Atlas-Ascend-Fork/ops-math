/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SPACE_TO_BATCH_ND_WIDTH_GATHER_H
#define SPACE_TO_BATCH_ND_WIDTH_GATHER_H

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "space_to_batch_nd_packed_simt.h"

namespace SpaceToBatchNDWidthGather {

constexpr uint32_t TILE_BYTES = Ops::Base::GetVRegSize();
constexpr uint32_t TILE_WORDS = TILE_BYTES / sizeof(uint32_t);
constexpr uint32_t DMA_ALIGNMENT = Ops::Base::GetUbBlockSize();

__aicore__ inline void GatherSegment(__ubuf__ uint32_t* staged, __ubuf__ uint32_t* packed, uint16_t batches,
                                     uint32_t stagedBatchWords, int16_t innerShift, int32_t indexScale,
                                     int32_t digitOffset)
{
    namespace Reg = AscendC::Reg;
    __VEC_SCOPE__
    {
        Reg::RegTensor<int32_t> lanes;
        Reg::RegTensor<int32_t> indices;
        Reg::RegTensor<uint32_t> data;
        Reg::MaskReg all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        Reg::Arange(lanes, static_cast<int32_t>(0));
        Reg::ShiftRights(indices, lanes, innerShift, all);
        Reg::Muls(indices, indices, indexScale, all);
        Reg::Add(indices, indices, lanes, all);
        Reg::Adds(indices, indices, digitOffset, all);
        auto& unsignedIndices = reinterpret_cast<Reg::RegTensor<uint32_t>&>(indices);
        for (uint16_t batch = 0; batch < batches; ++batch) {
            Reg::Gather(data, staged + batch * stagedBatchWords, unsignedIndices, all);
            Reg::StoreAlign(packed + batch * TILE_WORDS, data, all);
        }
    }
}

__aicore__ inline void ProcessAligned(GM_ADDR input, GM_ADDR output, const SpaceToBatchNDTilingData& tiling)
{
    const auto inputBatch = static_cast<uint32_t>(tiling.inShape[0]);
    const auto inputHeight = static_cast<uint32_t>(tiling.inShape[2]);
    const auto inner = static_cast<uint32_t>(tiling.inShape[4]);
    const auto blockHeight = static_cast<uint32_t>(tiling.blockShape[1]);
    const auto blockWidth = static_cast<uint32_t>(tiling.blockShape[2]);
    const auto outputHeight = static_cast<uint16_t>(tiling.outShape[2]);
    const uint32_t inputWidthBytes = static_cast<uint32_t>(tiling.inShape[3]) * inner * sizeof(uint32_t);
    const uint32_t stagedBatchBytes = outputHeight * inputWidthBytes;
    const uint64_t inputBatchBytes = static_cast<uint64_t>(tiling.inShape[1]) * inputHeight * inputWidthBytes;
    const int64_t inputRowGap = static_cast<int64_t>(blockHeight - 1) * inputWidthBytes;

    const auto totalTiles = static_cast<uint32_t>(tiling.totalCount) / TILE_WORDS;
    const auto coreTiles = static_cast<uint32_t>(tiling.perCoreCount) / TILE_WORDS;
    const uint32_t start = static_cast<uint32_t>(AscendC::GetBlockIdx()) * coreTiles;
    const uint32_t end = start + coreTiles < totalTiles ? start + coreTiles : totalTiles;
    int16_t innerShift = 0;
    for (uint32_t size = inner; size > 1; size >>= 1) {
        ++innerShift;
    }
    const auto indexScale = static_cast<int32_t>((blockWidth - 1) * inner);

    AscendC::GlobalTensor<int8_t> inputBytes;
    AscendC::GlobalTensor<int8_t> outputBytes;
    const auto totalBytes = static_cast<uint64_t>(tiling.totalCount) * sizeof(uint32_t);
    inputBytes.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(input), totalBytes);
    outputBytes.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(output), totalBytes);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECIN> stagedBuffer;
    AscendC::TBuf<AscendC::TPosition::VECOUT> packedBuffer;
    pipe.InitBuffer(stagedBuffer, coreTiles * stagedBatchBytes);
    pipe.InitBuffer(packedBuffer, coreTiles * TILE_BYTES);
    const auto staged = stagedBuffer.Get<int8_t>();
    const auto packed = packedBuffer.Get<int8_t>();
    auto* stagedWords = reinterpret_cast<__ubuf__ uint32_t*>(staged.GetPhyAddr());
    auto* packedWords = reinterpret_cast<__ubuf__ uint32_t*>(packed.GetPhyAddr());

    const auto inputReady = static_cast<event_t>(pipe.FetchEventID(AscendC::HardEvent::MTE2_V));
    const auto outputReady = static_cast<event_t>(pipe.FetchEventID(AscendC::HardEvent::V_MTE3));
    const auto scratchReady = static_cast<event_t>(pipe.FetchEventID(AscendC::HardEvent::MTE3_MTE2));
    const AscendC::DataCopyExtParams copyIn{outputHeight, inputWidthBytes, inputRowGap, 0, 0};
    const AscendC::DataCopyPadExtParams<int8_t> noPadding{false, 0, 0, 0};

    for (uint32_t tile = start; tile < end;) {
        uint32_t digit = tile / inputBatch;
        const uint32_t batch = tile % inputBatch;
        const uint32_t batches = end - tile < inputBatch - batch ? end - tile : inputBatch - batch;
        const uint32_t widthDigit = digit % blockWidth;
        digit /= blockWidth;
        const uint32_t heightDigit = digit % blockHeight;
        const uint32_t depthDigit = digit / blockHeight;
        const uint64_t sourceOffset = batch * inputBatchBytes +
                                      (static_cast<uint64_t>(depthDigit) * inputHeight + heightDigit) * inputWidthBytes;

        const AscendC::LoopModeParams loop{1, batches, 0, 0, inputBatchBytes, stagedBatchBytes};
        AscendC::SetLoopModePara(loop, AscendC::DataCopyMVType::OUT_TO_UB);
        AscendC::DataCopyPad(staged, inputBytes[sourceOffset], copyIn, noPadding);
        AscendC::ResetLoopModePara(AscendC::DataCopyMVType::OUT_TO_UB);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReady);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReady);

        GatherSegment(stagedWords, packedWords, static_cast<uint16_t>(batches), stagedBatchBytes / sizeof(uint32_t),
                      innerShift, indexScale, static_cast<int32_t>(widthDigit * inner));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReady);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReady);

        const AscendC::DataCopyExtParams copyOut{1, batches * TILE_BYTES, 0, 0, 0};
        AscendC::DataCopyPad(outputBytes[static_cast<uint64_t>(tile) * TILE_BYTES], packed, copyOut);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(scratchReady);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(scratchReady);
        tile += batches;
    }
}

__aicore__ inline void Process(GM_ADDR input, GM_ADDR output, const SpaceToBatchNDTilingData& tiling)
{
    const uint64_t addresses = reinterpret_cast<uint64_t>(input) | reinterpret_cast<uint64_t>(output);
    if (addresses % DMA_ALIGNMENT != 0) {
        SpaceToBatchNDPackedSimt::Process<sizeof(uint32_t)>(input, output, tiling);
    } else {
        ProcessAligned(input, output, tiling);
    }
}

} // namespace SpaceToBatchNDWidthGather
#endif // SPACE_TO_BATCH_ND_WIDTH_GATHER_H
