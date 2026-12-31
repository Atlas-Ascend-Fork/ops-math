/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TRIANGULAR_SOLVE_PANEL_IO_H
#define TRIANGULAR_SOLVE_PANEL_IO_H

template <typename T>
__aicore__ inline DataCopyExtParams LinearTransfer(int32_t elements)
{
    return DataCopyExtParams{1, static_cast<uint32_t>(elements * sizeof(T)), 0, 0, 0};
}

template <typename T>
__aicore__ inline DataCopyPadExtParams<T> BlockPadding(int32_t count)
{
    constexpr int32_t alignment = DATA_BLOCK_BYTES / sizeof(T);
    const int32_t right = (alignment - count % alignment) % alignment;
    return DataCopyPadExtParams<T>{true, 0, static_cast<uint8_t>(right), 0};
}

// DMA pads the final data block, but skips any whole blocks in the UB stride.
// Clear those rows before loading a short panel so BF16 casts also see defined values.
template <typename T>
__aicore__ inline void ClearPanelGaps(LocalTensor<T> buffer, int32_t elements, uint32_t gap, MutexID mutexId)
{
    if (gap != 0) {
        Mutex::Lock<PIPE_V>(mutexId);
        auto words = buffer.template ReinterpretCast<float>();
        Duplicate(words, 0.0f, static_cast<int32_t>(elements * sizeof(T) / sizeof(float)));
        Mutex::Unlock<PIPE_V>(mutexId);
    }
}

// The GM stride counts bytes between rows. In UB the transfer engine
// rounds up the last block and skips whole data blocks after that.
template <typename T, bool Store>
__aicore__ inline DataCopyExtParams PanelTransfer(int64_t width, int64_t col)
{
    const uint32_t count = width - col < PANEL_WIDTH ? width - col : PANEL_WIDTH;
    const uint32_t gmGap = (width - count) * sizeof(T);
    const uint32_t ubGap = (PANEL_WIDTH - count) * sizeof(T) / DATA_BLOCK_BYTES;
    return DataCopyExtParams{FULL_ORDER, static_cast<uint32_t>(count * sizeof(T)), Store ? ubGap : gmGap,
                             Store ? gmGap : ubGap, 0};
}

#endif
