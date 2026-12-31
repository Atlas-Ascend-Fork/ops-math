/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef NEG_FAST_ARCH35_H_
#define NEG_FAST_ARCH35_H_

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
namespace NsNeg {
using namespace AscendC;

// Toggle only the sign, preserving zeros, subnormals and NaN payloads.
template <typename T, bool strideTwo, bool hasTail>
__simd_vf__ inline void FlipSign(__ubuf__ T* xLocal, __ubuf__ T* yLocal, uint32_t count)
{
    constexpr uint32_t lanes = VECTOR_REG_WIDTH / sizeof(T);
    constexpr uint32_t bitsPerByte = 8;
    constexpr T sign = static_cast<T>(1U << (sizeof(T) * bitsPerByte - 1));
    const uint16_t fullLoops = static_cast<uint16_t>(count / lanes);
    Reg::RegTensor<T> bits;
    Reg::RegTensor<T> signBits;
    Reg::RegTensor<T> result;
    Reg::Duplicate(signBits, sign);
    auto fullMask = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
    for (uint16_t i = 0; i < fullLoops; ++i) {
        if constexpr (strideTwo) {
            Reg::RegTensor<T> unused;
            constexpr auto dist = sizeof(T) == sizeof(uint16_t) ? Reg::LoadDist::DIST_DINTLV_B16 :
                                                                  Reg::LoadDist::DIST_DINTLV_B32;
            Reg::LoadAlign<T, dist>(bits, unused, xLocal + i * lanes * NEG_PAIR_STRIDE);
        } else {
            Reg::LoadAlign(bits, xLocal + i * lanes);
        }
        Reg::Xor(result, bits, signBits, fullMask);
        Reg::StoreAlign(yLocal + i * lanes, result, fullMask);
    }
    if constexpr (hasTail) {
        uint32_t remaining = count % lanes;
        auto tailMask = Reg::UpdateMask<T>(remaining);
        if constexpr (strideTwo) {
            Reg::RegTensor<T> unused;
            constexpr auto dist = sizeof(T) == sizeof(uint16_t) ? Reg::LoadDist::DIST_DINTLV_B16 :
                                                                  Reg::LoadDist::DIST_DINTLV_B32;
            Reg::LoadAlign<T, dist>(bits, unused, xLocal + fullLoops * lanes * NEG_PAIR_STRIDE);
        } else {
            Reg::LoadAlign(bits, xLocal + fullLoops * lanes);
        }
        Reg::Xor(result, bits, signBits, tailMask);
        Reg::StoreAlign(yLocal + fullLoops * lanes, result, tailMask);
    }
}

// Each input buffer is reusable once the vector pipe has consumed it. Only
// the corresponding output buffer has to wait for the preceding store.
template <typename T, bool strideTwo = false>
__aicore__ inline void ProcessTile(GlobalTensor<T> xGm, GlobalTensor<T> yGm, DataCopyExtParams load, uint32_t length,
                                   uint32_t step)
{
    constexpr uint32_t bytes = sizeof(T);
    constexpr uint32_t inputBytes = strideTwo ? NEG_PAIR_STRIDE * NEG_TILE_BYTES : NEG_TILE_BYTES;
    const uint32_t slot = step % NEG_BUFFER_COUNT;
    // Static UB allocation owns two input and two output mutexes independently.
    const MutexID inputId = static_cast<MutexID>(slot);
    const MutexID outputId = static_cast<MutexID>(NEG_BUFFER_COUNT + slot);
    LocalTensor<T> xLocal(TPosition::VECIN, slot * inputBytes, inputBytes / bytes);
    LocalTensor<T> yLocal(TPosition::VECOUT, NEG_BUFFER_COUNT * inputBytes + slot * NEG_TILE_BYTES,
                          NEG_TILE_BYTES / bytes);

    DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    Mutex::Lock<PIPE_MTE2>(inputId);
    DataCopyPad(xLocal, xGm, load, pad);
    Mutex::Unlock<PIPE_MTE2>(inputId);

    Mutex::Lock<PIPE_V>(inputId);
    Mutex::Lock<PIPE_V>(outputId);
    constexpr uint32_t lanes = VECTOR_REG_WIDTH / bytes;
    if ((length % lanes) == 0) {
        asc_vf_call<FlipSign<T, strideTwo, false>>(reinterpret_cast<__ubuf__ T*>(xLocal.GetPhyAddr()),
                                                   reinterpret_cast<__ubuf__ T*>(yLocal.GetPhyAddr()), length);
    } else {
        asc_vf_call<FlipSign<T, strideTwo, true>>(reinterpret_cast<__ubuf__ T*>(xLocal.GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ T*>(yLocal.GetPhyAddr()), length);
    }
    Mutex::Unlock<PIPE_V>(inputId);
    Mutex::Unlock<PIPE_V>(outputId);

    DataCopyExtParams store{1, length * bytes, 0, 0, 0};
    Mutex::Lock<PIPE_MTE3>(outputId);
    DataCopyPad(yGm, yLocal, store);
    Mutex::Unlock<PIPE_MTE3>(outputId);
}

template <typename T, uint64_t layout>
__aicore__ inline void RunTiles(GlobalTensor<T> xGm, GlobalTensor<T> yGm, int64_t begin, uint32_t length,
                                uint32_t width, uint32_t pitch)
{
    constexpr uint32_t bytes = sizeof(T);
    constexpr uint32_t capacity = NEG_TILE_BYTES / bytes;
    uint32_t tile = capacity;
    if constexpr (layout == NEG_ROWS) {
        if (width == 0) {
            return;
        }
        tile = capacity / width * width;
        if (tile == 0) {
            return;
        }
    }
    uint32_t step = 0;
    for (uint32_t offset = 0; offset < length; offset += tile, ++step) {
        const int64_t pos = begin + static_cast<int64_t>(offset);
        const uint32_t len = length - offset < tile ? length - offset : tile;
        if constexpr (layout == NEG_ROWS) {
            DataCopyExtParams rows{static_cast<uint16_t>(len / width), width * bytes, (pitch - width) * bytes, 0, 0};
            ProcessTile<T>(xGm[(pos / width) * static_cast<int64_t>(pitch)], yGm[pos], rows, len, step);
        } else if constexpr (layout == NEG_STRIDE_TWO) {
            DataCopyExtParams pairs{1, (NEG_PAIR_STRIDE * len - 1) * bytes, 0, 0, 0};
            ProcessTile<T, true>(xGm[static_cast<int64_t>(NEG_PAIR_STRIDE) * pos], yGm[pos], pairs, len, step);
        } else {
            DataCopyExtParams dense{1, len * bytes, 0, 0, 0};
            ProcessTile<T>(xGm[pos], yGm[pos], dense, len, step);
        }
    }
}

// A core walks a stripe of sequence positions across all heads. Adjacent heads
// reuse cache lines while each output transfer remains contiguous.
template <typename T>
__aicore__ inline void TransposeRows(GlobalTensor<T> xGm, GlobalTensor<T> yGm, uint32_t seq, uint32_t heads,
                                     uint32_t width)
{
    constexpr uint32_t bytes = sizeof(T);
    if (width == 0 || heads == 0) {
        return;
    }
    const uint32_t tileRows = NEG_TILE_BYTES / bytes / width;
    if (tileRows == 0) {
        return;
    }
    const int64_t pitch = static_cast<int64_t>(NEG_PAIR_STRIDE) * width * heads;
    const uint32_t blocks = GetBlockNum();
    const uint32_t block = GetBlockIdx();
    const int64_t first = static_cast<int64_t>(seq) * block / blocks;
    const int64_t end = static_cast<int64_t>(seq) * (block + 1) / blocks;
    uint32_t step = 0;
    // A slot is reused only when step + 2 < totalSteps. Each step closes its
    // own mutex pairs, even for the last two tiles of a single head.
    for (int64_t row = first; row < end; row += tileRows) {
        const uint32_t rowsInTile = end - row < tileRows ? static_cast<uint32_t>(end - row) : tileRows;
        DataCopyExtParams rows{static_cast<uint16_t>(rowsInTile), width * bytes,
                               static_cast<uint32_t>((pitch - width) * bytes), 0, 0};
        for (uint32_t h = 0; h < heads; ++h, ++step) {
            const int64_t srcOffset = row * pitch + static_cast<int64_t>(NEG_PAIR_STRIDE) * h * width;
            const int64_t dstOffset = (static_cast<int64_t>(h) * seq + row) * width;
            ProcessTile<T>(xGm[srcOffset], yGm[dstOffset], rows, rowsInTile * width, step);
        }
    }
}

// The fixed block descriptor is resolved at compile time. Only the two GM
// addresses are loaded from the launch parameters before the first DMA.
template <typename T, uint64_t layout>
__aicore__ inline void RunFixedBlock(GlobalTensor<T> xGm, GlobalTensor<T> yGm)
{
    constexpr FixedBlock block = NEG_BLOCKS[layout - NEG_FIXED];
    constexpr uint32_t bytes = sizeof(T);
    constexpr uint32_t length = block.bytes / bytes;
    const int64_t start = block.bytes <= NEG_VECTOR_BYTES ? 0 : static_cast<int64_t>(GetBlockIdx()) * length;
    if constexpr (block.rowBytes == 1) {
        // Exclude the element after the last pair for views ending at the storage boundary.
        DataCopyExtParams pairs{1, NEG_PAIR_STRIDE * block.bytes - bytes, 0, 0, 0};
        ProcessTile<T, true>(xGm[static_cast<int64_t>(NEG_PAIR_STRIDE) * start], yGm[start], pairs, length, 0);
    } else if constexpr (block.rowBytes != 0) {
        constexpr uint32_t width = block.rowBytes;
        DataCopyExtParams rows{block.bytes / width, width, width, 0, 0};
        ProcessTile<T>(xGm[static_cast<int64_t>(NEG_PAIR_STRIDE) * start], yGm[start], rows, length, 0);
    } else {
        static_assert(block.bytes <= NEG_BUFFER_COUNT * NEG_TILE_BYTES);
        constexpr uint32_t tileBytes = block.bytes > NEG_TILE_BYTES ? NEG_TILE_BYTES : block.bytes;
        constexpr uint32_t tile = tileBytes / bytes;
        DataCopyExtParams dense{1, tileBytes, 0, 0, 0};
        ProcessTile<T>(xGm[start], yGm[start], dense, tile, 0);
        if constexpr (block.bytes > NEG_TILE_BYTES) {
            static_assert(block.bytes == NEG_BUFFER_COUNT * NEG_TILE_BYTES);
            ProcessTile<T>(xGm[start + tile], yGm[start + tile], dense, tile, 1);
        }
    }
}

template <typename T, uint64_t layout>
__aicore__ inline void RunFastFixedArch35(GM_ADDR x, GM_ADDR y)
{
    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
    RunFixedBlock<T, layout>(xGm, yGm);
}

template <typename T, uint64_t layout>
__aicore__ inline void RunFastArch35(GM_ADDR x, GM_ADDR y, const NegFastTilingData& data)
{
    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
    if constexpr (layout == NEG_TRANSPOSE) {
        TransposeRows<T>(xGm, yGm, data.count, data.perCore, data.width);
        return;
    }
    constexpr bool single = layout == NEG_SINGLE || layout == NEG_VECTOR;
    const uint32_t perCore = single ? data.count : data.perCore;
    const int64_t begin = single ? 0 : static_cast<int64_t>(GetBlockIdx()) * perCore;
    const int64_t remaining = static_cast<int64_t>(data.count) - begin;
    if (remaining <= 0) {
        return;
    }
    const uint32_t length = remaining < perCore ? static_cast<uint32_t>(remaining) : perCore;
    if constexpr (layout == NEG_ROW_BLOCK) {
        const uint32_t width = data.width;
        const uint32_t pitch = data.pitch;
        constexpr uint32_t bytes = sizeof(T);
        if (width == 0 || static_cast<uint64_t>(length) * width > NEG_TILE_BYTES / bytes) {
            return;
        }
        DataCopyExtParams rows{static_cast<uint16_t>(length), width * bytes, (pitch - width) * bytes, 0, 0};
        ProcessTile<T>(xGm[begin * static_cast<int64_t>(pitch)], yGm[begin * static_cast<int64_t>(width)], rows,
                       length * width, 0);
    } else if constexpr (single || layout == NEG_SPLIT) {
        constexpr uint32_t bytes = sizeof(T);
        DataCopyExtParams dense{1, length * bytes, 0, 0, 0};
        ProcessTile<T, false>(xGm[begin], yGm[begin], dense, length, 0);
    } else {
        RunTiles<T, layout>(xGm, yGm, begin, length, data.width, data.pitch);
    }
}
} // namespace NsNeg
#endif
#endif
