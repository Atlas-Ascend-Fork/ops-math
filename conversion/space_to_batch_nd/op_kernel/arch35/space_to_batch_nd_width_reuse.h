/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SPACE_TO_BATCH_ND_WIDTH_REUSE_H
#define SPACE_TO_BATCH_ND_WIDTH_REUSE_H

#include "space_to_batch_nd_width_gather.h"

namespace SpaceToBatchNDWidthReuse {

using SpaceToBatchNDWidthGather::DMA_ALIGNMENT;
using SpaceToBatchNDWidthGather::TILE_BYTES;
using SpaceToBatchNDWidthGather::TILE_WORDS;

__aicore__ inline void GatherWidths(__ubuf__ uint32_t* staged, __ubuf__ uint32_t* packed, uint16_t batches,
                                    uint16_t widthBlock, uint32_t stagedBatchWords, int16_t innerShift, int32_t inner)
{
    namespace Reg = AscendC::Reg;
    const uint32_t planeWords = batches * TILE_WORDS;
    const int32_t indexScale = (static_cast<int32_t>(widthBlock) - 1) * inner;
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
        auto& unsignedIndices = reinterpret_cast<Reg::RegTensor<uint32_t>&>(indices);
        for (uint16_t digit = 0; digit < widthBlock; ++digit) {
            for (uint16_t batch = 0; batch < batches; ++batch) {
                Reg::Gather(data, staged + batch * stagedBatchWords, unsignedIndices, all);
                Reg::StoreAlign(packed + digit * planeWords + batch * TILE_WORDS, data, all);
            }
            Reg::Adds(indices, indices, inner, all);
        }
    }
}

__aicore__ inline void ProcessAligned(GM_ADDR input, GM_ADDR output, const SpaceToBatchNDTilingData& tiling)
{
    const auto inputBatch = static_cast<uint32_t>(tiling.inShape[0]);
    const auto inputHeight = static_cast<uint32_t>(tiling.inShape[2]);
    const auto inner = static_cast<uint32_t>(tiling.inShape[4]);
    const auto blockHeight = static_cast<uint32_t>(tiling.blockShape[1]);
    const auto blockWidth = static_cast<uint16_t>(tiling.blockShape[2]);
    const auto outputHeight = static_cast<uint16_t>(tiling.outShape[2]);
    const auto shards = static_cast<uint32_t>(tiling.ubFactor);
    const auto batches = static_cast<uint16_t>(inputBatch / shards);
    const auto core = static_cast<uint32_t>(AscendC::GetBlockIdx());
    const uint32_t group = core / shards;
    const uint32_t firstBatch = core % shards * batches;
    const uint32_t depthDigit = group / blockHeight;
    const uint32_t heightDigit = group % blockHeight;

    const uint32_t inputWidthBytes = static_cast<uint32_t>(tiling.inShape[3]) * inner * sizeof(uint32_t);
    const uint32_t stagedBatchBytes = outputHeight * inputWidthBytes;
    const uint64_t inputBatchBytes = static_cast<uint64_t>(tiling.inShape[1]) * inputHeight * inputWidthBytes;
    const int64_t inputRowGap = static_cast<int64_t>(blockHeight - 1) * inputWidthBytes;
    const uint32_t planeBytes = batches * TILE_BYTES;
    const int64_t outputGap = static_cast<int64_t>(inputBatch - batches) * TILE_BYTES;
    const uint64_t sourceOffset = firstBatch * inputBatchBytes +
                                  (static_cast<uint64_t>(depthDigit) * inputHeight + heightDigit) * inputWidthBytes;
    const uint64_t destinationOffset = (static_cast<uint64_t>(group) * blockWidth * inputBatch + firstBatch) *
                                       TILE_BYTES;

    int16_t innerShift = 0;
    for (uint32_t size = inner; size > 1; size >>= 1) {
        ++innerShift;
    }

    AscendC::GlobalTensor<int8_t> inputBytes;
    AscendC::GlobalTensor<int8_t> outputBytes;
    const auto totalBytes = static_cast<uint64_t>(tiling.totalCount) * sizeof(uint32_t);
    inputBytes.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(input), totalBytes);
    outputBytes.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(output), totalBytes);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECIN> stagedBuffer;
    AscendC::TBuf<AscendC::TPosition::VECOUT> packedBuffer;
    pipe.InitBuffer(stagedBuffer, batches * stagedBatchBytes);
    pipe.InitBuffer(packedBuffer, blockWidth * planeBytes);
    const auto staged = stagedBuffer.Get<int8_t>();
    const auto packed = packedBuffer.Get<int8_t>();
    auto* stagedWords = reinterpret_cast<__ubuf__ uint32_t*>(staged.GetPhyAddr());
    auto* packedWords = reinterpret_cast<__ubuf__ uint32_t*>(packed.GetPhyAddr());
    const auto inputReady = static_cast<event_t>(pipe.FetchEventID(AscendC::HardEvent::MTE2_V));
    const auto outputReady = static_cast<event_t>(pipe.FetchEventID(AscendC::HardEvent::V_MTE3));
    const AscendC::DataCopyExtParams copyIn{outputHeight, inputWidthBytes, inputRowGap, 0, 0};
    const AscendC::DataCopyPadExtParams<int8_t> noPadding{false, 0, 0, 0};
    const AscendC::LoopModeParams loop{1, batches, 0, 0, inputBatchBytes, stagedBatchBytes};

    AscendC::SetLoopModePara(loop, AscendC::DataCopyMVType::OUT_TO_UB);
    AscendC::DataCopyPad(staged, inputBytes[sourceOffset], copyIn, noPadding);
    AscendC::ResetLoopModePara(AscendC::DataCopyMVType::OUT_TO_UB);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReady);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReady);

    GatherWidths(stagedWords, packedWords, batches, blockWidth, stagedBatchBytes / sizeof(uint32_t), innerShift,
                 static_cast<int32_t>(inner));
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReady);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReady);

    const AscendC::DataCopyExtParams copyOut{blockWidth, planeBytes, 0, outputGap, 0};
    AscendC::DataCopyPad(outputBytes[destinationOffset], packed, copyOut);
    // Normal TPipe destruction drains the final MTE3. Super-kernel destruction
    // omits that barrier, so complete the only remaining DMA explicitly.
#ifdef __ASCENDC_ENABLE_SUPER_KERNEL__
    AscendC::PipeBarrier<PIPE_MTE3>();
#endif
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

} // namespace SpaceToBatchNDWidthReuse
#endif // SPACE_TO_BATCH_ND_WIDTH_REUSE_H
