/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file bincount_simt_full_load_small_bins.h
 * \brief Full-load histograms for small bin counts using thread-private columns or UB atomic updates.
 */

#ifndef BINCOUNT_SIMT_FULL_LOAD_SMALL_BINS_H
#define BINCOUNT_SIMT_FULL_LOAD_SMALL_BINS_H

#include "kernel_operator.h"
#include "bincount_simt_base.h"
#include "bincount_tiling_data.h"
#include "bincount_tiling_key.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"

namespace BincountSimt {
using namespace AscendC;

constexpr uint32_t PRIVATE_THREADS = 256;
constexpr uint32_t WARP_SIZE = 32;
constexpr uint32_t WIDE_THREADS = 2 * PRIVATE_THREADS;
constexpr uint32_t PACK_WIDTH = 4;
constexpr uint32_t PACK_ALIGNMENT_MASK = PACK_WIDTH * sizeof(int32_t) - 1;
constexpr uint32_t MEDIUM_THREADS = 512;
constexpr uint32_t COUNTER_BITS = 16;
constexpr uint32_t COUNTER_MASK = (1U << COUNTER_BITS) - 1;
constexpr uint32_t PAIR_THREADS = 256;
constexpr uint32_t PAIR_MIN_LENGTH = 2048;
constexpr uint32_t PAIR_READS = 4;
constexpr uint32_t PRIVATE_MIN_LENGTH = 16384;
constexpr uint32_t MIN_KEYS_PER_BIN = 128;
constexpr uint32_t UB_RESERVED_WORDS = 2048;
constexpr int64_t OUTPUT_ALIGNMENT_WORDS = 8;

// A core's slice can start between int4 boundaries. Leave its prefix for scalar reads.
__simt_callee__ inline uint32_t KeysBeforeAlignment(const __gm__ int32_t* keys)
{
    const uint32_t address = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(keys));
    const uint32_t bytesToSkip = (0U - address) & PACK_ALIGNMENT_MASK;
    return bytesToSkip / sizeof(int32_t);
}

__simt_callee__ inline uint32_t FirstAlignedIndex(const __gm__ int32_t* keys, uint32_t length)
{
    const uint32_t prefix = KeysBeforeAlignment(keys);
    return prefix < length ? prefix : length;
}

__simt_callee__ inline uint32_t FirstAlignedIndex(const __gm__ int32_t* keys, const __gm__ float* weights,
                                                  uint32_t length)
{
    uint32_t prefix = KeysBeforeAlignment(keys);
    // If the two streams cannot be aligned together, handle the entire slice as a scalar prefix.
    const uintptr_t differingBits = reinterpret_cast<uintptr_t>(keys) ^ reinterpret_cast<uintptr_t>(weights);
    if (differingBits & PACK_ALIGNMENT_MASK) {
        prefix = length;
    }
    return prefix < length ? prefix : length;
}

__simt_callee__ inline uint32_t EndOfFullGroups(uint32_t start, uint32_t length, uint32_t groupSize)
{
    return start + (length - start) / groupSize * groupSize;
}

__simt_callee__ inline int4 LoadKeyPack(const __gm__ int32_t* keys)
{
    return *reinterpret_cast<const __gm__ int4*>(keys);
}

__simt_callee__ inline void AccumulateWeightedPack(__ubuf__ float* column, int4 keys, float4 weights)
{
    column[keys.x * PRIVATE_THREADS] += weights.x;
    column[keys.y * PRIVATE_THREADS] += weights.y;
    column[keys.z * PRIVATE_THREADS] += weights.z;
    column[keys.w * PRIVATE_THREADS] += weights.w;
}

__simt_vf__ __aicore__ LAUNCH_BOUND(PRIVATE_THREADS) inline void UbPackedHistogram(const __gm__ int32_t* keys,
                                                                                   const __gm__ float* weights,
                                                                                   __ubuf__ float* output,
                                                                                   uint32_t length, uint32_t bins,
                                                                                   uint32_t alignedBins)
{
    const uint32_t tid = threadIdx.x;
    __ubuf__ float* column = output + alignedBins + tid;
    const uint32_t start = FirstAlignedIndex(keys, weights, length);
    const uint32_t end = EndOfFullGroups(start, length, PACK_WIDTH);
    // Prefetch two packs per thread, preserving the order of updates to its column.
    constexpr uint32_t stride = PACK_WIDTH * PRIVATE_THREADS;
    uint32_t i = start + PACK_WIDTH * tid;
    for (; i + stride < end; i += 2 * stride) {
        const int4 keys0 = LoadKeyPack(keys + i);
        const float4 weights0 = *reinterpret_cast<const __gm__ float4*>(weights + i);
        const int4 keys1 = LoadKeyPack(keys + i + stride);
        const float4 weights1 = *reinterpret_cast<const __gm__ float4*>(weights + i + stride);
        AccumulateWeightedPack(column, keys0, weights0);
        AccumulateWeightedPack(column, keys1, weights1);
    }
    if (i < end) {
        AccumulateWeightedPack(column, LoadKeyPack(keys + i), *reinterpret_cast<const __gm__ float4*>(weights + i));
    }
    // Concatenate the scalar prefix and suffix; this also covers mismatched alignment.
    for (uint32_t j = tid; j < start + (length - end); j += PRIVATE_THREADS) {
        const uint32_t i = j < start ? j : end + (j - start);
        column[keys[i] * PRIVATE_THREADS] += weights[i];
    }

    asc_syncthreads();
    const uint32_t lane = tid % WARP_SIZE;
    for (uint32_t bin = tid / WARP_SIZE; bin < bins; bin += PRIVATE_THREADS / WARP_SIZE) {
        float sum = 0;
        for (uint32_t j = 0; j < PRIVATE_THREADS; j += WARP_SIZE) {
            sum += output[alignedBins + bin * PRIVATE_THREADS + lane + j];
        }
        for (uint32_t delta = WARP_SIZE / 2; delta > 0; delta /= 2) {
            const float other = asc_shfl_down(sum, delta, WARP_SIZE);
            if (lane < delta) {
                sum += other;
            }
        }
        if (lane == 0) {
            output[bin] = sum;
        }
    }
}

// Even bins occupy the low half, odd bins the high half. The whole slice fits in 16 bits,
// so adding counts across threads cannot carry from one bin into the next.
__simt_callee__ inline void IncrementPairedBin(__ubuf__ uint32_t* column, uint32_t key)
{
    const uint32_t pair = key / 2;
    const uint32_t shift = (key % 2) * COUNTER_BITS;
    column[pair * PAIR_THREADS] += 1U << shift;
}

__simt_callee__ inline void CountPack(__ubuf__ uint32_t* column, int4 keys)
{
    const int32_t indices[PACK_WIDTH] = {keys.x, keys.y, keys.z, keys.w};
    for (int32_t key : indices) {
        IncrementPairedBin(column, key);
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(PAIR_THREADS) inline void UbPairHistogram(const __gm__ int32_t* keys,
                                                                              __ubuf__ int32_t* output, uint32_t length,
                                                                              uint32_t bins, uint32_t alignedBins)
{
    const uint32_t tid = threadIdx.x;
    __ubuf__ uint32_t* table = reinterpret_cast<__ubuf__ uint32_t*>(output + alignedBins);
    __ubuf__ uint32_t* column = table + tid;
    const uint32_t start = FirstAlignedIndex(keys, length);
    const uint32_t end = EndOfFullGroups(start, length, PACK_WIDTH);
    constexpr uint32_t stride = PACK_WIDTH * PAIR_THREADS;
    constexpr uint32_t groupSize = stride * PAIR_READS;
    const uint32_t fullEnd = EndOfFullGroups(start, end, groupSize);
    for (uint32_t i = start; i < fullEnd; i += groupSize) {
        // Issue independent GM reads before the dependent UB updates.
        int4 packs[PAIR_READS];
        for (uint32_t j = 0; j < PAIR_READS; ++j) {
            packs[j] = LoadKeyPack(keys + i + PACK_WIDTH * tid + j * stride);
        }
        for (uint32_t j = 0; j < PAIR_READS; ++j) {
            CountPack(column, packs[j]);
        }
    }
    uint32_t next = fullEnd + PACK_WIDTH * tid;
    if (end - fullEnd >= 2 * stride) {
        const int4 first = LoadKeyPack(keys + next);
        const int4 second = LoadKeyPack(keys + next + stride);
        CountPack(column, first);
        CountPack(column, second);
        next += 2 * stride;
    }
    for (uint32_t i = next; i < end; i += stride) {
        CountPack(column, LoadKeyPack(keys + i));
    }
    if (tid < start + (length - end)) {
        const uint32_t i = tid < start ? tid : end + (tid - start);
        IncrementPairedBin(column, keys[i]);
    }
    asc_syncthreads();
    const uint32_t lane = tid % WARP_SIZE;
    for (uint32_t pair = tid / WARP_SIZE; pair * 2 < bins; pair += PAIR_THREADS / WARP_SIZE) {
        uint32_t sum = 0;
        for (uint32_t j = 0; j < PAIR_THREADS; j += WARP_SIZE) {
            sum += table[pair * PAIR_THREADS + lane + j];
        }
        sum = asc_reduce_add(sum);
        if (lane == 0) {
            output[pair * 2] = sum & COUNTER_MASK;
            if (pair * 2 + 1 < bins) {
                output[pair * 2 + 1] = sum >> COUNTER_BITS;
            }
        }
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(MEDIUM_THREADS) inline void UbMediumHistogram(const __gm__ int32_t* keys,
                                                                                  __ubuf__ int32_t* output,
                                                                                  uint32_t length)
{
    for (uint32_t i = threadIdx.x; i < length; i += MEDIUM_THREADS) {
        asc_atomic_add(output + keys[i], WEIGHT_ONE);
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(PRIVATE_THREADS) inline void UbShortWeightedHistogram(const __gm__ int32_t* keys,
                                                                                          const __gm__ float* weights,
                                                                                          __ubuf__ float* output,
                                                                                          uint32_t length)
{
    const uint32_t tid = threadIdx.x;
    if (tid < length) {
        asc_atomic_add(output + keys[tid], weights[tid]);
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(MEDIUM_THREADS) inline void UbMediumWeightedHistogram(const __gm__ int32_t* keys,
                                                                                          const __gm__ float* weights,
                                                                                          __ubuf__ float* output,
                                                                                          uint32_t length)
{
    for (uint32_t i = threadIdx.x; i < length; i += MEDIUM_THREADS) {
        asc_atomic_add(output + keys[i], weights[i]);
    }
}

// At most two stripes fit the slice. Fold equal keys before the UB atomic update.
__simt_vf__ __aicore__ LAUNCH_BOUND(MEDIUM_THREADS) inline void UbFoldWeightedHistogram(const __gm__ int32_t* keys,
                                                                                        const __gm__ float* weights,
                                                                                        __ubuf__ float* output,
                                                                                        uint32_t length)
{
    const uint32_t i = threadIdx.x;
    if (i < length) {
        const int32_t firstBin = keys[i];
        float weight = weights[i];
        const uint32_t j = i + MEDIUM_THREADS;
        if (j < length) {
            const int32_t secondBin = keys[j];
            const float secondWeight = weights[j];
            if (firstBin == secondBin) {
                weight += secondWeight;
            } else {
                asc_atomic_add(output + secondBin, secondWeight);
            }
        }
        asc_atomic_add(output + firstBin, weight);
    }
}

template <uint32_t THREADS>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREADS) inline void UbPrivateHistogram(const __gm__ int32_t* keys,
                                                                            __ubuf__ int32_t* output, uint32_t length,
                                                                            uint32_t bins, uint32_t alignedBins)
{
    constexpr uint32_t stride = THREADS * PACK_WIDTH;
    constexpr uint32_t groupSize = 2 * stride;
    const uint32_t tid = threadIdx.x;
    __ubuf__ int32_t* table = output + alignedBins;
    __ubuf__ int32_t* column = table + tid;
    const uint32_t start = FirstAlignedIndex(keys, length);
    const uint32_t end = EndOfFullGroups(start, length, groupSize);
    for (uint32_t i = start + tid * PACK_WIDTH; i < end; i += groupSize) {
        const int4 first = LoadKeyPack(keys + i);
        const int4 second = LoadKeyPack(keys + i + stride);
        // Only the owning thread updates its column, including repeated keys.
        const int32_t indices[2 * PACK_WIDTH] = {first.x,  first.y,  first.z,  first.w,
                                                 second.x, second.y, second.z, second.w};
        for (int32_t key : indices) {
            column[key * THREADS] += WEIGHT_ONE;
        }
    }
    // Concatenate prefix and remainder, never reading a partial vector.
    for (uint32_t j = tid; j < start + (length - end); j += THREADS) {
        const uint32_t i = j < start ? j : end + j - start;
        column[keys[i] * THREADS] += WEIGHT_ONE;
    }

    asc_syncthreads();
    const uint32_t lane = tid % WARP_SIZE;
    for (uint32_t bin = tid / WARP_SIZE; bin < bins; bin += THREADS / WARP_SIZE) {
        int32_t sum = 0;
        for (uint32_t j = 0; j < THREADS; j += WARP_SIZE) {
            sum += table[bin * THREADS + lane + j];
        }
        sum = asc_reduce_add(sum);
        if (lane == 0) {
            output[bin] = sum;
        }
    }
}

template <typename T, uint64_t isWeight>
class BincountSimtFullLoadSmallBins : public BincountSimtBase<T> {
public:
    __aicore__ inline BincountSimtFullLoadSmallBins() {}
    __aicore__ static inline bool TryRun(GM_ADDR array, GM_ADDR size, GM_ADDR weights, GM_ADDR bins,
                                         const BincountTilingData* tiling, TPipe* pipe)
    {
        const int64_t binCount = tiling->size;
        const int64_t keysPerCore = tiling->formerLength;
        if (tiling->arraySize <= 0 || tiling->arraySize > INT32_MAX || binCount <= 0 || binCount > INT32_MAX ||
            keysPerCore <= 0) {
            return false;
        }

        // UB layout: aligned output bins followed by an optional per-thread table.
        // The 256-column capacity check applies even to the short atomic paths.
        constexpr int64_t alignmentMask = OUTPUT_ALIGNMENT_WORDS - 1;
        const int64_t alignedBins = (binCount + alignmentMask) & ~alignmentMask;
        const int64_t privateWords = binCount * PRIVATE_THREADS + alignedBins;
        const bool usePrivate = keysPerCore >= PRIVATE_MIN_LENGTH && keysPerCore >= MIN_KEYS_PER_BIN * binCount;
        const bool useMedium = isWeight == TPL_EMPTY_WEIGHT && keysPerCore > PRIVATE_THREADS &&
                               keysPerCore < PRIVATE_MIN_LENGTH;
        constexpr uint32_t atomicLimit = isWeight == TPL_HAS_WEIGHT ? 2 * MEDIUM_THREADS : PRIVATE_THREADS;
        if (privateWords + UB_RESERVED_WORDS > tiling->ubNumCanUse ||
            (!usePrivate && !useMedium && keysPerCore > atomicLimit)) {
            return false;
        }

        BincountSimtFullLoadSmallBins op;
        op.BaseInit(array, size, weights, bins, tiling, pipe, isWeight == TPL_EMPTY_WEIGHT);
        if constexpr (isWeight == TPL_HAS_WEIGHT) {
            const int64_t keyCount = tiling->arraySize;
            if (keyCount > MEDIUM_THREADS && keysPerCore <= PRIVATE_THREADS) {
                op.AdjustWeightedSlice(keyCount, keysPerCore, binCount);
            }
        }
        int64_t bufferWords = usePrivate ? privateWords : alignedBins;
        if constexpr (isWeight == TPL_EMPTY_WEIGHT) {
            if (usePrivate && binCount * WIDE_THREADS + alignedBins + UB_RESERVED_WORDS <= tiling->ubNumCanUse) {
                bufferWords = binCount * WIDE_THREADS + alignedBins;
            }
            if (tiling->arraySize <= MEDIUM_THREADS) {
                op.ProcessSingle(pipe, static_cast<uint32_t>(tiling->arraySize), static_cast<uint32_t>(alignedBins));
                return true;
            }
            if (useMedium && keysPerCore >= PAIR_MIN_LENGTH) {
                const int64_t binPairs = (binCount + 1) / 2;
                bufferWords += binPairs * PAIR_THREADS;
            } else if (keysPerCore <= MEDIUM_THREADS) {
                // Give each active core a full block of keys to reduce the number of partial histograms.
                op.formerLength_ = MEDIUM_THREADS;
                op.needCoreNum_ = (tiling->arraySize + MEDIUM_THREADS - 1) / MEDIUM_THREADS;
                op.tailLength_ = tiling->arraySize - (op.needCoreNum_ - 1) * MEDIUM_THREADS;
            }
        }
        op.Process(pipe, static_cast<uint32_t>(alignedBins), static_cast<uint32_t>(bufferWords));
        return true;
    }

private:
    __aicore__ inline void AdjustWeightedSlice(int64_t keyCount, int64_t keysPerCore, int64_t binCount)
    {
        // Require an extra output block if a full slice would quadruple the work per core.
        constexpr int64_t sliceExpansionRatio = 4;
        constexpr int64_t maxKeysPerBin = 4;
        const int64_t margin = keysPerCore <= MEDIUM_THREADS / sliceExpansionRatio ? OUTPUT_ALIGNMENT_WORDS : 0;
        if (binCount >= keysPerCore + margin) {
            this->formerLength_ = MEDIUM_THREADS;
            this->needCoreNum_ = (keyCount + MEDIUM_THREADS - 1) / MEDIUM_THREADS;
        } else if (binCount % WARP_SIZE != 0 && keysPerCore <= maxKeysPerBin * binCount) {
            // Reduce partial-warp writes without leaving the short histogram kernel.
            this->formerLength_ = PRIVATE_THREADS;
            this->needCoreNum_ = (keyCount + PRIVATE_THREADS - 1) / PRIVATE_THREADS;
        }
        this->tailLength_ = keyCount - (this->needCoreNum_ - 1) * this->formerLength_;
    }

    __aicore__ inline void ProcessSingle(TPipe* pipe, uint32_t length, uint32_t alignedBins)
    {
        // The whole grid takes this route. Only block zero owns the complete result.
        if (this->blockIdx_ != 0) {
            return;
        }
        pipe->InitBuffer(binsQue_, NUM_DOUBLE_BUFFER, alignedBins * sizeof(T));
        LocalTensor<T> local = binsQue_.template AllocTensor<T>();
        Duplicate<T>(local, 0, alignedBins);
        asc_vf_call<UbMediumHistogram>(dim3{MEDIUM_THREADS}, (const __gm__ int32_t*)this->arrayGm_.GetPhyAddr(),
                                       (__ubuf__ int32_t*)local.GetPhyAddr(), length);
        binsQue_.EnQue(local);
        local = binsQue_.template DeQue<T>();
        DataCopyExtParams params{DATA_COPY_PAD_BLOCK_COUNT, static_cast<uint32_t>(this->size_ * sizeof(T)), 0, 0, 0};
        DataCopyPad(this->binsGm_[0], local, params);
        binsQue_.template FreeTensor<T>(local);
    }

    __aicore__ inline void Process(TPipe* pipe, uint32_t alignedBins, uint32_t bufferWords);
    TQue<TPosition::VECOUT, OUT_QUE_DEPTH> binsQue_;
};

template <typename T, uint64_t isWeight>
__aicore__ inline void BincountSimtFullLoadSmallBins<T, isWeight>::Process(TPipe* pipe, uint32_t alignedBins,
                                                                           uint32_t bufferWords)
{
    pipe->InitBuffer(binsQue_, NUM_DOUBLE_BUFFER, bufferWords * sizeof(T));
    const uint32_t bins = static_cast<uint32_t>(this->size_);
    DataCopyExtParams params{DATA_COPY_PAD_BLOCK_COUNT, static_cast<uint32_t>(bins * sizeof(T)), 0, 0, 0};
    if (this->blockIdx_ == 0) {
        LocalTensor<T> zero = binsQue_.template AllocTensor<T>();
        Duplicate<T>(zero, 0, isWeight == TPL_HAS_WEIGHT ? alignedBins : bins);
        binsQue_.EnQue(zero);
        zero = binsQue_.template DeQue<T>();
        DataCopyPad(this->binsGm_[0], zero, params);
        binsQue_.template FreeTensor<T>(zero);
    }
    // All cores must see the cleared output before any core adds its partial histogram.
    SyncAll();
    if (this->blockIdx_ >= this->needCoreNum_) {
        return;
    }
    LocalTensor<T> local = binsQue_.template AllocTensor<T>();
    Duplicate<T>(local, 0, bufferWords);
    const int64_t offset = this->blockIdx_ * this->formerLength_;
    const bool isLastCore = this->blockIdx_ == this->needCoreNum_ - 1;
    const uint32_t length = isLastCore ? this->tailLength_ : this->formerLength_;
    const __gm__ int32_t* keys = (const __gm__ int32_t*)this->arrayGm_.GetPhyAddr() + offset;
    __ubuf__ T* output = (__ubuf__ T*)local.GetPhyAddr();
    if constexpr (isWeight == TPL_HAS_WEIGHT) {
        const __gm__ T* weights = (const __gm__ T*)this->weightsGm_.GetPhyAddr() + offset;
        if (bufferWords > alignedBins) {
            asc_vf_call<UbPackedHistogram>(dim3{PRIVATE_THREADS}, keys, weights, output, length, bins, alignedBins);
        } else if (this->formerLength_ <= PRIVATE_THREADS) {
            asc_vf_call<UbShortWeightedHistogram>(dim3{PRIVATE_THREADS}, keys, weights, output, length);
        } else if (alignedBins == OUTPUT_ALIGNMENT_WORDS && this->formerLength_ > MEDIUM_THREADS) {
            asc_vf_call<UbFoldWeightedHistogram>(dim3{MEDIUM_THREADS}, keys, weights, output, length);
        } else {
            asc_vf_call<UbMediumWeightedHistogram>(dim3{MEDIUM_THREADS}, keys, weights, output, length);
        }
    } else if (bufferWords > alignedBins) {
        // All cores use the same table layout, even if the last slice is shorter.
        if (this->formerLength_ < PRIVATE_MIN_LENGTH) {
            asc_vf_call<UbPairHistogram>(dim3{PAIR_THREADS}, keys, output, length, bins, alignedBins);
        } else if (bufferWords == alignedBins + bins * WIDE_THREADS) {
            asc_vf_call<UbPrivateHistogram<WIDE_THREADS>>(dim3{WIDE_THREADS}, keys, output, length, bins, alignedBins);
        } else {
            asc_vf_call<UbPrivateHistogram<PRIVATE_THREADS>>(dim3{PRIVATE_THREADS}, keys, output, length, bins,
                                                             alignedBins);
        }
    } else {
        asc_vf_call<UbMediumHistogram>(dim3{MEDIUM_THREADS}, keys, output, length);
    }

    binsQue_.EnQue(local);
    local = binsQue_.template DeQue<T>();
    SetAtomicAdd<T>();
    DataCopyPad(this->binsGm_[0], local, params);
    SetAtomicNone();
    binsQue_.template FreeTensor<T>(local);
}

} // namespace BincountSimt
#endif // BINCOUNT_SIMT_FULL_LOAD_SMALL_BINS_H
