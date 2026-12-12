/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SPACE_TO_BATCH_ND_STRIDED_DMA_H
#define SPACE_TO_BATCH_ND_STRIDED_DMA_H

#include "kernel_operator.h"
#include "space_to_batch_nd_tiling_data.h"

namespace SpaceToBatchNDStridedDma {

constexpr uint32_t MAX_DMA_BLOCK_COUNT = 4095;

__aicore__ inline uint64_t Min(uint64_t lhs, uint64_t rhs) { return lhs < rhs ? lhs : rhs; }

__aicore__ inline uint32_t CopyRun(const AscendC::LocalTensor<uint8_t>& scratch,
                                   const AscendC::GlobalTensor<uint8_t>& input,
                                   const AscendC::GlobalTensor<uint8_t>& output, uint16_t blocks, uint32_t blockBytes,
                                   int64_t sourceGap, event_t dataReady, event_t scratchReady)
{
    const AscendC::DataCopyExtParams source{blocks, blockBytes, sourceGap, 0, 0};
    const AscendC::DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    AscendC::DataCopyPad<uint8_t, AscendC::PaddingMode::Compact>(scratch, input, source, pad);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(dataReady);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(dataReady);

    // A single exact-byte write excludes any right-tail padding in scratch.
    const uint32_t bytes = static_cast<uint32_t>(blocks) * blockBytes;
    const AscendC::DataCopyExtParams destination{1, bytes, 0, 0, 0};
    AscendC::DataCopyPad(output, scratch, destination);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(scratchReady);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(scratchReady);
    return bytes;
}

__aicore__ inline void Process(GM_ADDR input, GM_ADDR output, const SpaceToBatchNDTilingData& tiling)
{
    const auto totalBytes = static_cast<uint64_t>(tiling.totalCount);
    const auto coreBytes = static_cast<uint64_t>(tiling.perCoreCount);
    const uint64_t start = static_cast<uint64_t>(AscendC::GetBlockIdx()) * coreBytes;
    const uint64_t end = Min(start + coreBytes, totalBytes);
    const auto rowBytes = static_cast<uint32_t>(tiling.inShape[2]);
    const auto block = static_cast<uint32_t>(tiling.blockShape[0]);
    const auto rowsPerDigit = static_cast<uint32_t>(tiling.inShape[0] * tiling.outShape[1]);
    const auto bufferBytes = static_cast<uint32_t>(tiling.bufferSize);
    const uint64_t bufferRows = Min(bufferBytes / rowBytes, MAX_DMA_BLOCK_COUNT);
    const int64_t sourceGap = static_cast<int64_t>(block - 1) * rowBytes;

    AscendC::GlobalTensor<uint8_t> inputBytes;
    AscendC::GlobalTensor<uint8_t> outputBytes;
    inputBytes.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(input), totalBytes);
    outputBytes.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output), totalBytes);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, bufferBytes);
    const auto scratch = buffer.Get<uint8_t>();
    const auto dataReady = static_cast<event_t>(pipe.FetchEventID(AscendC::HardEvent::MTE2_MTE3));
    const auto scratchReady = static_cast<event_t>(pipe.FetchEventID(AscendC::HardEvent::MTE3_MTE2));

    for (uint64_t offset = start; offset < end;) {
        const auto owned = static_cast<uint32_t>(end - offset);
        // Host SIMT geometry bounds all tensor byte counts by INT32_MAX.
        const auto outputByte = static_cast<uint32_t>(offset);
        const uint32_t outputRow = outputByte / rowBytes;
        const uint32_t byteInRow = outputByte % rowBytes;
        const uint32_t digit = outputRow / rowsPerDigit;
        const uint32_t rowInDigit = outputRow % rowsPerDigit;
        const uint64_t inputRow = static_cast<uint64_t>(rowInDigit) * block + digit;
        const uint64_t inputOffset = inputRow * rowBytes + byteInRow;

        if (byteInRow != 0 || owned < rowBytes) {
            const auto bytes = static_cast<uint32_t>(Min(rowBytes - byteInRow, owned));
            offset += CopyRun(scratch, inputBytes[inputOffset], outputBytes[offset], 1, bytes, 0, dataReady,
                              scratchReady);
        } else {
            const uint64_t rows = Min(Min(owned / rowBytes, rowsPerDigit - rowInDigit), bufferRows);
            offset += CopyRun(scratch, inputBytes[inputOffset], outputBytes[offset], static_cast<uint16_t>(rows),
                              rowBytes, sourceGap, dataReady, scratchReady);
        }
    }
}

} // namespace SpaceToBatchNDStridedDma
#endif // SPACE_TO_BATCH_ND_STRIDED_DMA_H
