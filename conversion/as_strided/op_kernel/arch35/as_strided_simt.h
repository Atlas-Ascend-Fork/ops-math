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
 * \file as_strided_simt.h
 * \brief as_strided_simt
 */

#ifndef AS_STRIDED_SIMT_H_
#define AS_STRIDED_SIMT_H_

#include "as_strided.h"
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

namespace AsStrided {
using namespace AscendC;

#if defined(__DAV_920R1__) || defined(__DAV_920R2__)
// 960系列 上 SIMT 启动线程数由 tiling 运行期下发（tilingData->threadNum，随合并因子变化），上限 2048
constexpr int64_t THREAD_NUM = 2048;
#else
// 其余芯片沿用编译期线程常量，行为与历史版本保持一致
constexpr int64_t THREAD_NUM = 512;
#endif

// 960系列 上 SIMT 启动线程数由 tiling 运行期下发；其余芯片沿用编译期线程常量
#if defined(__DAV_920R1__) || defined(__DAV_920R2__)
#define AS_STRIDED_SIMT_LAUNCH_THREADS(tilingData) \
    dim3 { static_cast<uint32_t>((tilingData)->threadNum), 1, 1 }
#else
#define AS_STRIDED_SIMT_LAUNCH_THREADS(tilingData) \
    dim3 { THREAD_NUM, 1, 1 }
#endif
constexpr uint16_t DIMS_1 = 1;
constexpr uint16_t DIMS_2 = 2;
constexpr uint16_t DIMS_3 = 3;
constexpr uint16_t DIMS_4 = 4;
constexpr uint16_t DIMS_5 = 5;
constexpr uint16_t DIMS_6 = 6;
constexpr uint16_t DIMS_7 = 7;
constexpr uint16_t DIMS_8 = 8;

template <typename T>
class AsStridedSimt {
public:
    __aicore__ inline AsStridedSimt(){};
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR output, const AsStridedSimtTilingData* tilingData);
    __aicore__ inline void Process(GM_ADDR tiling);

private:
    template <typename IndexT>
    __aicore__ inline void LaunchVf(GM_ADDR tiling);

    const AsStridedSimtTilingData* tilingData_;
    TPipe pipe_;

    GlobalTensor<T> inputGm_;
    GlobalTensor<T> outputGm_;

    uint32_t dimNum_ = 0;
    uint32_t blockIdx_ = 0;

    int64_t storageOffset_ = 0;
    int64_t curCoreBaseIndex_ = 0;
    int64_t curCoreElements_ = 0;
    int64_t perCoreElements_ = 0;
};

template <typename T>
__aicore__ inline void AsStridedSimt<T>::Init(GM_ADDR input, GM_ADDR output, const AsStridedSimtTilingData* tilingData)
{
    tilingData_ = tilingData;
    storageOffset_ = tilingData->storageOffset;
    dimNum_ = tilingData_->outDimNum;
    inputGm_.SetGlobalBuffer((__gm__ T*)(input) + storageOffset_);
    outputGm_.SetGlobalBuffer((__gm__ T*)output);

    blockIdx_ = GetBlockIdx();
    perCoreElements_ = tilingData_->mainBlockFactor;
    if (blockIdx_ == GetBlockNum() - 1) {
        curCoreElements_ = tilingData_->tailBlockFactor;
    } else {
        curCoreElements_ = perCoreElements_;
    }
    curCoreBaseIndex_ = perCoreElements_ * blockIdx_;
}

// 合并宽类型元素拷贝：tiling侧合并决策只能保证x侧有效读取起点对齐；y侧实际地址（视图偏移折入GM地址、
// 上层ViewCopy零拷贝rebind改绑等）对tiling不可见。kernel侧按sizeof(T)对双侧基址自卫检查，
// 基址对齐则元素地址全部对齐（元素偏移×sizeof(T)必为sizeof(T)的倍数），未对齐时降级逐字节
// 拷贝，避免宽类型GM访存触发err340。baseAligned 由 SimtStridedBaseAligned 在 VF 调用点
// 一次性算好传入（单次 VF 调用内基址不变），避免热内层循环重复计算
template <typename T, typename IndexT>
__simt_callee__ __aicore__ inline void SimtStridedCopyElem(__gm__ T* inputGmAddr, IndexT inputIdx,
                                                           __gm__ T* outputGmAddr, IndexT outputIdx, bool baseAligned)
{
    static_assert((sizeof(T) & (sizeof(T) - 1U)) == 0U,
                  "sizeof(T) must be a power of 2 for the low-bit mask alignment check");
    if (baseAligned) {
        outputGmAddr[outputIdx] = inputGmAddr[inputIdx];
        return;
    }
    __gm__ uint8_t* dst = reinterpret_cast<__gm__ uint8_t*>(outputGmAddr + outputIdx);
    const __gm__ uint8_t* src = reinterpret_cast<const __gm__ uint8_t*>(inputGmAddr + inputIdx);
    for (uint32_t byteIdx = 0; byteIdx < sizeof(T); byteIdx++) {
        dst[byteIdx] = src[byteIdx];
    }
}

// 双侧基址对齐判定（VF 调用点计算一次传入拷贝函数）：基址按位 OR 后做低位掩码，
// 要求 sizeof(T) 为 2 的幂（static_assert 保证）
template <typename T>
__simt_callee__ __aicore__ inline bool SimtStridedBaseAligned(__gm__ T* inputGmAddr, __gm__ T* outputGmAddr)
{
    static_assert((sizeof(T) & (sizeof(T) - 1U)) == 0U,
                  "sizeof(T) must be a power of 2 for the low-bit mask alignment check");
    const uint64_t addrOr = reinterpret_cast<uint64_t>(inputGmAddr) | reinterpret_cast<uint64_t>(outputGmAddr);
    return (addrOr & static_cast<uint64_t>(sizeof(T) - 1U)) == 0U;
}

// IndexT: uint32_t 快路径 / uint64_t 大跨度路径（任一 stride 或输入跨度超过 uint32 上限时切换）
template <typename T, typename IndexT, uint16_t Dim>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SimtStridedDim1(__gm__ T* inputGmAddr,
                                                                            __gm__ T* outputGmAddr,
                                                                            IndexT outputBasicIndex, IndexT count,
                                                                            IndexT strideArr0)
{
    const bool baseAligned = SimtStridedBaseAligned<T>(inputGmAddr, outputGmAddr);
    for (IndexT index = threadIdx.x; index < count; index += blockDim.x) {
        IndexT outputIdx = outputBasicIndex + index;
        IndexT inputDimIdx = outputIdx;
        IndexT inputIdx = strideArr0 * inputDimIdx;

        SimtStridedCopyElem<T, IndexT>(inputGmAddr, inputIdx, outputGmAddr, outputIdx, baseAligned);
    }
}

template <typename T, typename IndexT, uint16_t Dim>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SimtStridedDim2(__gm__ T* inputGmAddr,
                                                                            __gm__ T* outputGmAddr,
                                                                            IndexT outputBasicIndex, IndexT count,
                                                                            IndexT strideArr0, IndexT strideArr1,
                                                                            IndexT sizeStride0, IndexT m0, IndexT s0)
{
    const bool baseAligned = SimtStridedBaseAligned<T>(inputGmAddr, outputGmAddr);
    for (IndexT index = threadIdx.x; index < count; index += blockDim.x) {
        IndexT outputIdx = outputBasicIndex + index;
        IndexT inputCurIdx = outputIdx;
        IndexT inputDimIdx[Dim] = {0};
        inputDimIdx[0] = Simt::UintDiv(inputCurIdx, m0, s0);
        inputCurIdx -= inputDimIdx[0] * sizeStride0;
        inputDimIdx[1] = inputCurIdx;

        IndexT inputIdx = 0;
        inputIdx += strideArr0 * inputDimIdx[0];
        inputIdx += strideArr1 * inputDimIdx[1];

        SimtStridedCopyElem<T, IndexT>(inputGmAddr, inputIdx, outputGmAddr, outputIdx, baseAligned);
    }
}

template <typename T, typename IndexT, uint16_t Dim>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SimtStridedDim3(
    __gm__ T* inputGmAddr, __gm__ T* outputGmAddr, IndexT outputBasicIndex, IndexT count, IndexT strideArr0,
    IndexT strideArr1, IndexT strideArr2, IndexT sizeStride0, IndexT sizeStride1, IndexT m0, IndexT s0, IndexT m1,
    IndexT s1)
{
    const bool baseAligned = SimtStridedBaseAligned<T>(inputGmAddr, outputGmAddr);
    for (IndexT index = threadIdx.x; index < count; index += blockDim.x) {
        IndexT outputIdx = outputBasicIndex + index;
        IndexT inputCurIdx = outputIdx;
        IndexT inputDimIdx[Dim] = {0};
        inputDimIdx[0] = Simt::UintDiv(inputCurIdx, m0, s0);
        inputCurIdx -= inputDimIdx[0] * sizeStride0;
        inputDimIdx[1] = Simt::UintDiv(inputCurIdx, m1, s1);
        inputCurIdx -= inputDimIdx[1] * sizeStride1;
        inputDimIdx[2] = inputCurIdx;

        IndexT inputIdx = 0;
        inputIdx += strideArr0 * inputDimIdx[0];
        inputIdx += strideArr1 * inputDimIdx[1];
        inputIdx += strideArr2 * inputDimIdx[2];

        SimtStridedCopyElem<T, IndexT>(inputGmAddr, inputIdx, outputGmAddr, outputIdx, baseAligned);
    }
}

template <typename T, typename IndexT, uint16_t Dim>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SimtStridedDim4(
    __gm__ T* inputGmAddr, __gm__ T* outputGmAddr, IndexT outputBasicIndex, IndexT count, IndexT strideArr0,
    IndexT strideArr1, IndexT strideArr2, IndexT strideArr3, IndexT sizeStride0, IndexT sizeStride1, IndexT sizeStride2,
    IndexT m0, IndexT s0, IndexT m1, IndexT s1, IndexT m2, IndexT s2)
{
    const bool baseAligned = SimtStridedBaseAligned<T>(inputGmAddr, outputGmAddr);
    for (IndexT index = threadIdx.x; index < count; index += blockDim.x) {
        IndexT outputIdx = outputBasicIndex + index;
        IndexT inputCurIdx = outputIdx;
        IndexT inputDimIdx[Dim] = {0};
        inputDimIdx[0] = Simt::UintDiv(inputCurIdx, m0, s0);
        inputCurIdx -= inputDimIdx[0] * sizeStride0;
        inputDimIdx[1] = Simt::UintDiv(inputCurIdx, m1, s1);
        inputCurIdx -= inputDimIdx[1] * sizeStride1;
        inputDimIdx[2] = Simt::UintDiv(inputCurIdx, m2, s2);
        inputCurIdx -= inputDimIdx[2] * sizeStride2;
        inputDimIdx[3] = inputCurIdx;

        IndexT inputIdx = 0;
        inputIdx += strideArr0 * inputDimIdx[0];
        inputIdx += strideArr1 * inputDimIdx[1];
        inputIdx += strideArr2 * inputDimIdx[2];
        inputIdx += strideArr3 * inputDimIdx[3];

        SimtStridedCopyElem<T, IndexT>(inputGmAddr, inputIdx, outputGmAddr, outputIdx, baseAligned);
    }
}

template <typename T, typename IndexT, uint16_t Dim>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SimtStridedDim5(
    __gm__ T* inputGmAddr, __gm__ T* outputGmAddr, GM_ADDR tiling, IndexT outputBasicIndex, IndexT count,
    IndexT strideArr0, IndexT strideArr1, IndexT strideArr2, IndexT strideArr3, IndexT strideArr4, IndexT m0, IndexT s0,
    IndexT m1, IndexT s1, IndexT m2, IndexT s2, IndexT m3, IndexT s3)
{
    GET_TILING_DATA_PTR_WITH_STRUCT(AsStridedSimtTilingData, tdGmPtr, tiling);
    const bool baseAligned = SimtStridedBaseAligned<T>(inputGmAddr, outputGmAddr);
    for (IndexT index = threadIdx.x; index < count; index += blockDim.x) {
        IndexT outputIdx = outputBasicIndex + index;
        IndexT inputCurIdx = outputIdx;
        IndexT inputDimIdx[Dim] = {0};
        inputDimIdx[0] = Simt::UintDiv(inputCurIdx, m0, s0);
        inputCurIdx -= inputDimIdx[0] * static_cast<IndexT>(tdGmPtr->outSizeStride[0]);
        inputDimIdx[1] = Simt::UintDiv(inputCurIdx, m1, s1);
        inputCurIdx -= inputDimIdx[1] * static_cast<IndexT>(tdGmPtr->outSizeStride[1]);
        inputDimIdx[2] = Simt::UintDiv(inputCurIdx, m2, s2);
        inputCurIdx -= inputDimIdx[2] * static_cast<IndexT>(tdGmPtr->outSizeStride[2]);
        inputDimIdx[3] = Simt::UintDiv(inputCurIdx, m3, s3);
        inputCurIdx -= inputDimIdx[3] * static_cast<IndexT>(tdGmPtr->outSizeStride[3]);
        inputDimIdx[4] = inputCurIdx;

        IndexT inputIdx = 0;
        inputIdx += strideArr0 * inputDimIdx[0];
        inputIdx += strideArr1 * inputDimIdx[1];
        inputIdx += strideArr2 * inputDimIdx[2];
        inputIdx += strideArr3 * inputDimIdx[3];
        inputIdx += strideArr4 * inputDimIdx[4];

        SimtStridedCopyElem<T, IndexT>(inputGmAddr, inputIdx, outputGmAddr, outputIdx, baseAligned);
    }
}

template <typename T, typename IndexT, uint16_t Dim>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SimtStridedDim6(
    __gm__ T* inputGmAddr, __gm__ T* outputGmAddr, GM_ADDR tiling, IndexT outputBasicIndex, IndexT count,
    IndexT strideArr0, IndexT strideArr1, IndexT strideArr2, IndexT strideArr3, IndexT strideArr4, IndexT strideArr5,
    IndexT m0, IndexT s0, IndexT m1, IndexT s1, IndexT m2, IndexT s2, IndexT m3, IndexT s3, IndexT m4, IndexT s4)
{
    GET_TILING_DATA_PTR_WITH_STRUCT(AsStridedSimtTilingData, tdGmPtr, tiling);
    const bool baseAligned = SimtStridedBaseAligned<T>(inputGmAddr, outputGmAddr);
    for (IndexT index = threadIdx.x; index < count; index += blockDim.x) {
        IndexT outputIdx = outputBasicIndex + index;
        IndexT inputCurIdx = outputIdx;
        IndexT inputDimIdx[Dim] = {0};
        inputDimIdx[0] = Simt::UintDiv(inputCurIdx, m0, s0);
        inputCurIdx -= inputDimIdx[0] * static_cast<IndexT>(tdGmPtr->outSizeStride[0]);
        inputDimIdx[1] = Simt::UintDiv(inputCurIdx, m1, s1);
        inputCurIdx -= inputDimIdx[1] * static_cast<IndexT>(tdGmPtr->outSizeStride[1]);
        inputDimIdx[2] = Simt::UintDiv(inputCurIdx, m2, s2);
        inputCurIdx -= inputDimIdx[2] * static_cast<IndexT>(tdGmPtr->outSizeStride[2]);
        inputDimIdx[3] = Simt::UintDiv(inputCurIdx, m3, s3);
        inputCurIdx -= inputDimIdx[3] * static_cast<IndexT>(tdGmPtr->outSizeStride[3]);
        inputDimIdx[4] = Simt::UintDiv(inputCurIdx, m4, s4);
        inputCurIdx -= inputDimIdx[4] * static_cast<IndexT>(tdGmPtr->outSizeStride[4]);
        inputDimIdx[5] = inputCurIdx;

        IndexT inputIdx = 0;
        inputIdx += strideArr0 * inputDimIdx[0];
        inputIdx += strideArr1 * inputDimIdx[1];
        inputIdx += strideArr2 * inputDimIdx[2];
        inputIdx += strideArr3 * inputDimIdx[3];
        inputIdx += strideArr4 * inputDimIdx[4];
        inputIdx += strideArr5 * inputDimIdx[5];

        SimtStridedCopyElem<T, IndexT>(inputGmAddr, inputIdx, outputGmAddr, outputIdx, baseAligned);
    }
}

template <typename T, typename IndexT, uint16_t Dim>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SimtStridedDim7(
    __gm__ T* inputGmAddr, __gm__ T* outputGmAddr, GM_ADDR tiling, IndexT outputBasicIndex, IndexT count,
    IndexT strideArr0, IndexT strideArr1, IndexT strideArr2, IndexT strideArr3, IndexT strideArr4, IndexT strideArr5,
    IndexT strideArr6, IndexT m0, IndexT s0, IndexT m1, IndexT s1, IndexT m2, IndexT s2, IndexT m3, IndexT s3,
    IndexT m4, IndexT s4, IndexT m5, IndexT s5)
{
    GET_TILING_DATA_PTR_WITH_STRUCT(AsStridedSimtTilingData, tdGmPtr, tiling);
    const bool baseAligned = SimtStridedBaseAligned<T>(inputGmAddr, outputGmAddr);
    for (IndexT index = threadIdx.x; index < count; index += blockDim.x) {
        IndexT outputIdx = outputBasicIndex + index;
        IndexT inputCurIdx = outputIdx;
        IndexT inputDimIdx[Dim] = {0};
        inputDimIdx[0] = Simt::UintDiv(inputCurIdx, m0, s0);
        inputCurIdx -= inputDimIdx[0] * static_cast<IndexT>(tdGmPtr->outSizeStride[0]);
        inputDimIdx[1] = Simt::UintDiv(inputCurIdx, m1, s1);
        inputCurIdx -= inputDimIdx[1] * static_cast<IndexT>(tdGmPtr->outSizeStride[1]);
        inputDimIdx[2] = Simt::UintDiv(inputCurIdx, m2, s2);
        inputCurIdx -= inputDimIdx[2] * static_cast<IndexT>(tdGmPtr->outSizeStride[2]);
        inputDimIdx[3] = Simt::UintDiv(inputCurIdx, m3, s3);
        inputCurIdx -= inputDimIdx[3] * static_cast<IndexT>(tdGmPtr->outSizeStride[3]);
        inputDimIdx[4] = Simt::UintDiv(inputCurIdx, m4, s4);
        inputCurIdx -= inputDimIdx[4] * static_cast<IndexT>(tdGmPtr->outSizeStride[4]);
        inputDimIdx[5] = Simt::UintDiv(inputCurIdx, m5, s5);
        inputCurIdx -= inputDimIdx[5] * static_cast<IndexT>(tdGmPtr->outSizeStride[5]);
        inputDimIdx[6] = inputCurIdx;

        IndexT inputIdx = 0;
        inputIdx += strideArr0 * inputDimIdx[0];
        inputIdx += strideArr1 * inputDimIdx[1];
        inputIdx += strideArr2 * inputDimIdx[2];
        inputIdx += strideArr3 * inputDimIdx[3];
        inputIdx += strideArr4 * inputDimIdx[4];
        inputIdx += strideArr5 * inputDimIdx[5];
        inputIdx += strideArr6 * inputDimIdx[6];

        SimtStridedCopyElem<T, IndexT>(inputGmAddr, inputIdx, outputGmAddr, outputIdx, baseAligned);
    }
}

template <typename T, typename IndexT, uint16_t Dim>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SimtStridedDim8(
    __gm__ T* inputGmAddr, __gm__ T* outputGmAddr, GM_ADDR tiling, IndexT outputBasicIndex, IndexT count,
    IndexT strideArr0, IndexT strideArr1, IndexT strideArr2, IndexT strideArr3, IndexT strideArr4, IndexT strideArr5,
    IndexT strideArr6, IndexT strideArr7, IndexT m0, IndexT s0, IndexT m1, IndexT s1, IndexT m2, IndexT s2, IndexT m3,
    IndexT s3, IndexT m4, IndexT s4, IndexT m5, IndexT s5, IndexT m6, IndexT s6)
{
    GET_TILING_DATA_PTR_WITH_STRUCT(AsStridedSimtTilingData, tdGmPtr, tiling);
    const bool baseAligned = SimtStridedBaseAligned<T>(inputGmAddr, outputGmAddr);
    for (IndexT index = threadIdx.x; index < count; index += blockDim.x) {
        IndexT outputIdx = outputBasicIndex + index;
        IndexT inputCurIdx = outputIdx;
        IndexT inputDimIdx[Dim] = {0};
        inputDimIdx[0] = Simt::UintDiv(inputCurIdx, m0, s0);
        inputCurIdx -= inputDimIdx[0] * static_cast<IndexT>(tdGmPtr->outSizeStride[0]);
        inputDimIdx[1] = Simt::UintDiv(inputCurIdx, m1, s1);
        inputCurIdx -= inputDimIdx[1] * static_cast<IndexT>(tdGmPtr->outSizeStride[1]);
        inputDimIdx[2] = Simt::UintDiv(inputCurIdx, m2, s2);
        inputCurIdx -= inputDimIdx[2] * static_cast<IndexT>(tdGmPtr->outSizeStride[2]);
        inputDimIdx[3] = Simt::UintDiv(inputCurIdx, m3, s3);
        inputCurIdx -= inputDimIdx[3] * static_cast<IndexT>(tdGmPtr->outSizeStride[3]);
        inputDimIdx[4] = Simt::UintDiv(inputCurIdx, m4, s4);
        inputCurIdx -= inputDimIdx[4] * static_cast<IndexT>(tdGmPtr->outSizeStride[4]);
        inputDimIdx[5] = Simt::UintDiv(inputCurIdx, m5, s5);
        inputCurIdx -= inputDimIdx[5] * static_cast<IndexT>(tdGmPtr->outSizeStride[5]);
        inputDimIdx[6] = Simt::UintDiv(inputCurIdx, m6, s6);
        inputCurIdx -= inputDimIdx[6] * static_cast<IndexT>(tdGmPtr->outSizeStride[6]);
        inputDimIdx[7] = inputCurIdx;

        IndexT inputIdx = 0;
        inputIdx += strideArr0 * inputDimIdx[0];
        inputIdx += strideArr1 * inputDimIdx[1];
        inputIdx += strideArr2 * inputDimIdx[2];
        inputIdx += strideArr3 * inputDimIdx[3];
        inputIdx += strideArr4 * inputDimIdx[4];
        inputIdx += strideArr5 * inputDimIdx[5];
        inputIdx += strideArr6 * inputDimIdx[6];
        inputIdx += strideArr7 * inputDimIdx[7];

        SimtStridedCopyElem<T, IndexT>(inputGmAddr, inputIdx, outputGmAddr, outputIdx, baseAligned);
    }
}

template <typename T>
template <typename IndexT>
__aicore__ inline void AsStridedSimt<T>::LaunchVf(GM_ADDR tiling)
{
    IndexT magic[DIMS_8] = {0};
    IndexT shift[DIMS_8] = {0};
    for (int32_t dim = 0; dim < dimNum_ - 1; dim++) {
        GetUintDivMagicAndShift(magic[dim], shift[dim], static_cast<IndexT>(tilingData_->outSizeStride[dim]));
    }

    __gm__ T* inputGmAddr = (__gm__ T*)inputGm_.GetPhyAddr();
    __gm__ T* outputGmAddr = (__gm__ T*)outputGm_.GetPhyAddr();

    if (dimNum_ == DIMS_1) {
        asc_vf_call<SimtStridedDim1<T, IndexT, DIMS_1>>(AS_STRIDED_SIMT_LAUNCH_THREADS(tilingData_), inputGmAddr,
                                                        outputGmAddr, static_cast<IndexT>(curCoreBaseIndex_),
                                                        static_cast<IndexT>(curCoreElements_),
                                                        static_cast<IndexT>(tilingData_->strideArr[0]));
    } else if (dimNum_ == DIMS_2) {
        asc_vf_call<SimtStridedDim2<T, IndexT, DIMS_2>>(
            AS_STRIDED_SIMT_LAUNCH_THREADS(tilingData_), inputGmAddr, outputGmAddr,
            static_cast<IndexT>(curCoreBaseIndex_), static_cast<IndexT>(curCoreElements_),
            static_cast<IndexT>(tilingData_->strideArr[0]), static_cast<IndexT>(tilingData_->strideArr[1]),
            static_cast<IndexT>(tilingData_->outSizeStride[0]), magic[0], shift[0]);
    } else if (dimNum_ == DIMS_3) {
        asc_vf_call<SimtStridedDim3<T, IndexT, DIMS_3>>(
            AS_STRIDED_SIMT_LAUNCH_THREADS(tilingData_), inputGmAddr, outputGmAddr,
            static_cast<IndexT>(curCoreBaseIndex_), static_cast<IndexT>(curCoreElements_),
            static_cast<IndexT>(tilingData_->strideArr[0]), static_cast<IndexT>(tilingData_->strideArr[1]),
            static_cast<IndexT>(tilingData_->strideArr[2]), static_cast<IndexT>(tilingData_->outSizeStride[0]),
            static_cast<IndexT>(tilingData_->outSizeStride[1]), magic[0], shift[0], magic[1], shift[1]);
    } else if (dimNum_ == DIMS_4) {
        asc_vf_call<SimtStridedDim4<T, IndexT, DIMS_4>>(
            AS_STRIDED_SIMT_LAUNCH_THREADS(tilingData_), inputGmAddr, outputGmAddr,
            static_cast<IndexT>(curCoreBaseIndex_), static_cast<IndexT>(curCoreElements_),
            static_cast<IndexT>(tilingData_->strideArr[0]), static_cast<IndexT>(tilingData_->strideArr[1]),
            static_cast<IndexT>(tilingData_->strideArr[2]), static_cast<IndexT>(tilingData_->strideArr[3]),
            static_cast<IndexT>(tilingData_->outSizeStride[0]), static_cast<IndexT>(tilingData_->outSizeStride[1]),
            static_cast<IndexT>(tilingData_->outSizeStride[2]), magic[0], shift[0], magic[1], shift[1], magic[2],
            shift[2]);
    } else if (dimNum_ == DIMS_5) {
        asc_vf_call<SimtStridedDim5<T, IndexT, DIMS_5>>(
            AS_STRIDED_SIMT_LAUNCH_THREADS(tilingData_), inputGmAddr, outputGmAddr, tiling,
            static_cast<IndexT>(curCoreBaseIndex_), static_cast<IndexT>(curCoreElements_),
            static_cast<IndexT>(tilingData_->strideArr[0]), static_cast<IndexT>(tilingData_->strideArr[1]),
            static_cast<IndexT>(tilingData_->strideArr[2]), static_cast<IndexT>(tilingData_->strideArr[3]),
            static_cast<IndexT>(tilingData_->strideArr[4]), magic[0], shift[0], magic[1], shift[1], magic[2], shift[2],
            magic[3], shift[3]);
    } else if (dimNum_ == DIMS_6) {
        asc_vf_call<SimtStridedDim6<T, IndexT, DIMS_6>>(
            AS_STRIDED_SIMT_LAUNCH_THREADS(tilingData_), inputGmAddr, outputGmAddr, tiling,
            static_cast<IndexT>(curCoreBaseIndex_), static_cast<IndexT>(curCoreElements_),
            static_cast<IndexT>(tilingData_->strideArr[0]), static_cast<IndexT>(tilingData_->strideArr[1]),
            static_cast<IndexT>(tilingData_->strideArr[2]), static_cast<IndexT>(tilingData_->strideArr[3]),
            static_cast<IndexT>(tilingData_->strideArr[4]), static_cast<IndexT>(tilingData_->strideArr[5]), magic[0],
            shift[0], magic[1], shift[1], magic[2], shift[2], magic[3], shift[3], magic[4], shift[4]);
    } else if (dimNum_ == DIMS_7) {
        asc_vf_call<SimtStridedDim7<T, IndexT, DIMS_7>>(
            AS_STRIDED_SIMT_LAUNCH_THREADS(tilingData_), inputGmAddr, outputGmAddr, tiling,
            static_cast<IndexT>(curCoreBaseIndex_), static_cast<IndexT>(curCoreElements_),
            static_cast<IndexT>(tilingData_->strideArr[0]), static_cast<IndexT>(tilingData_->strideArr[1]),
            static_cast<IndexT>(tilingData_->strideArr[2]), static_cast<IndexT>(tilingData_->strideArr[3]),
            static_cast<IndexT>(tilingData_->strideArr[4]), static_cast<IndexT>(tilingData_->strideArr[5]),
            static_cast<IndexT>(tilingData_->strideArr[6]), magic[0], shift[0], magic[1], shift[1], magic[2], shift[2],
            magic[3], shift[3], magic[4], shift[4], magic[5], shift[5]);
    } else if (dimNum_ == DIMS_8) {
        asc_vf_call<SimtStridedDim8<T, IndexT, DIMS_8>>(
            AS_STRIDED_SIMT_LAUNCH_THREADS(tilingData_), inputGmAddr, outputGmAddr, tiling,
            static_cast<IndexT>(curCoreBaseIndex_), static_cast<IndexT>(curCoreElements_),
            static_cast<IndexT>(tilingData_->strideArr[0]), static_cast<IndexT>(tilingData_->strideArr[1]),
            static_cast<IndexT>(tilingData_->strideArr[2]), static_cast<IndexT>(tilingData_->strideArr[3]),
            static_cast<IndexT>(tilingData_->strideArr[4]), static_cast<IndexT>(tilingData_->strideArr[5]),
            static_cast<IndexT>(tilingData_->strideArr[6]), static_cast<IndexT>(tilingData_->strideArr[7]), magic[0],
            shift[0], magic[1], shift[1], magic[2], shift[2], magic[3], shift[3], magic[4], shift[4], magic[5],
            shift[5], magic[6], shift[6]);
    }
}

template <typename T>
__aicore__ inline void AsStridedSimt<T>::Process(GM_ADDR tiling)
{
    // 输入跨度（相对 storageOffset 的最大偏移）或任一 stride 超过 uint32 上限时，切换 uint64 索引模板
    bool needInt64Idx = false;
    uint64_t maxSpan = 0;
    for (uint32_t dim = 0; dim < dimNum_; dim++) {
        maxSpan += (tilingData_->sizeArr[dim] - 1) * tilingData_->strideArr[dim];
        if (tilingData_->strideArr[dim] > UINT32_MAX) {
            needInt64Idx = true;
        }
    }
    if (maxSpan > UINT32_MAX) {
        needInt64Idx = true;
    }

    if (needInt64Idx) {
        LaunchVf<uint64_t>(tiling);
    } else {
        LaunchVf<uint32_t>(tiling);
    }
}

} // namespace AsStrided

#endif
