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
 * \file dynamic_stitch_scatter_simt.h
 * \brief
 */
#ifndef DYNAMIC_STITCH_SIMT_H
#define DYNAMIC_STITCH_SIMT_H

#include "op_kernel/platform_util.h"
#include "simt_api/asc_simt.h"

namespace DynamicStitch {

constexpr uint32_t FIRST_DIM_THREAD_NUM = 2;
constexpr uint32_t SIMT_B128_BYTES = 16;
constexpr uint64_t SIMT_B128_ALIGN_MASK = SIMT_B128_BYTES - 1;
constexpr uint64_t SIMT_B64_ALIGN_MASK = sizeof(uint64_t) - 1;
constexpr uint64_t SIMT_B32_ALIGN_MASK = sizeof(uint32_t) - 1;
constexpr uint64_t SIMT_B16_ALIGN_MASK = sizeof(uint16_t) - 1;
constexpr int64_t SIMT_B128_TO_B64_FACTOR = SIMT_B128_BYTES / sizeof(uint64_t);
constexpr int64_t SIMT_B128_TO_B32_FACTOR = SIMT_B128_BYTES / sizeof(uint32_t);
constexpr int64_t SIMT_B128_TO_B16_FACTOR = SIMT_B128_BYTES / sizeof(uint16_t);
constexpr int64_t SIMT_B128_TO_B8_FACTOR = SIMT_B128_BYTES / sizeof(uint8_t);

template <typename T>
class DynamicStitchScatterSimt {
public:
    __aicore__ inline DynamicStitchScatterSimt(TPipe* pipe, const DynamicStitchTilingData* tiling)
        : pipe_(pipe), tilingData_(tiling){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ParseTilingData();

    TPipe* pipe_;
    const DynamicStitchTilingData* tilingData_;
    TBuf<TPosition::VECCALC> assistBuffer_;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<int32_t> workspaceGm_;

    GM_ADDR xGmAddr_ = nullptr;

    int32_t blockIdx_ = 0;
    int64_t sliceSize_ = 0;
    uint16_t startTensorIndex_ = 0;
    uint16_t endTensorIndex_ = 0;
    int64_t startOffset_ = 0;
    int64_t endOffset_ = 0;
    int64_t curTensorNum_ = 0;
};

template <typename CopyT>
__simt_callee__ __aicore__ inline void SimtCopyTensorSlices(__gm__ CopyT* yGmAddr, __gm__ CopyT* inputTensor,
                                                            __gm__ int32_t* workspaceGmAddr, int64_t tensorCumsumBase,
                                                            int64_t curStartIndex, int64_t curEndIndex,
                                                            int64_t sliceSize)
{
    for (int32_t index = curStartIndex + static_cast<int32_t>(threadIdx.y); index <= curEndIndex;
         index += static_cast<int32_t>(blockDim.y)) {
        int64_t workspaceIndex = tensorCumsumBase + index;
        int32_t dstIndex = workspaceGmAddr[workspaceIndex];
        if (dstIndex < 0) {
            continue;
        }

        for (int32_t sliceIndex = static_cast<int32_t>(threadIdx.z); sliceIndex < sliceSize;
             sliceIndex += static_cast<int32_t>(blockDim.z)) {
            int64_t yGmBaseIndex = dstIndex * sliceSize;
            int64_t xGmBaseIndex = index * sliceSize;
            yGmAddr[yGmBaseIndex + sliceIndex] = inputTensor[xGmBaseIndex + sliceIndex];
        }
    }
}

template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SimtDataCopy(
    GM_ADDR inTensorsPtr, int64_t startTensorIndex, int64_t endTensorIndex, int64_t startOffset, int64_t endOffset,
    __ubuf__ int64_t* tensorCumsum, __gm__ int32_t* workspaceGmAddr, __gm__ T* yGmAddr, const int64_t sliceSize)
{
    for (int32_t tensorIndex = startTensorIndex + static_cast<int32_t>(threadIdx.x); tensorIndex <= endTensorIndex;
         tensorIndex += static_cast<int32_t>(blockDim.x)) {
        __gm__ T* inputTensor = GetTensorSimtAddr<T>(tensorIndex, inTensorsPtr);
        int64_t tensorCumsumBase = tensorCumsum[tensorIndex];
        int64_t curElemCount = tensorCumsum[tensorIndex + 1] - tensorCumsumBase; // 获取当前tensor的个数
        int64_t curStartIndex = 0;
        int64_t curEndIndex = curElemCount - 1;
        if (tensorIndex == startTensorIndex) {
            curStartIndex = startOffset;
        }

        if (tensorIndex == endTensorIndex) {
            curEndIndex = endOffset;
        }

#if defined(__DAV_920R1__) || defined(__DAV_920R2__)
        if constexpr (sizeof(T) == SIMT_B128_BYTES) {
            // 切片步长是 16B 的倍数，按双侧基址对齐度在循环外分流，避免内层 if-conversion。
            const uint64_t addrOr = reinterpret_cast<uint64_t>(yGmAddr) | reinterpret_cast<uint64_t>(inputTensor);
            if ((addrOr & SIMT_B128_ALIGN_MASK) == 0U) {
                SimtCopyTensorSlices<T>(yGmAddr, inputTensor, workspaceGmAddr, tensorCumsumBase, curStartIndex,
                                        curEndIndex, sliceSize);
            } else if ((addrOr & SIMT_B64_ALIGN_MASK) == 0U) {
                SimtCopyTensorSlices<uint64_t>(
                    reinterpret_cast<__gm__ uint64_t*>(yGmAddr), reinterpret_cast<__gm__ uint64_t*>(inputTensor),
                    workspaceGmAddr, tensorCumsumBase, curStartIndex, curEndIndex, sliceSize * SIMT_B128_TO_B64_FACTOR);
            } else if ((addrOr & SIMT_B32_ALIGN_MASK) == 0U) {
                SimtCopyTensorSlices<uint32_t>(
                    reinterpret_cast<__gm__ uint32_t*>(yGmAddr), reinterpret_cast<__gm__ uint32_t*>(inputTensor),
                    workspaceGmAddr, tensorCumsumBase, curStartIndex, curEndIndex, sliceSize * SIMT_B128_TO_B32_FACTOR);
            } else if ((addrOr & SIMT_B16_ALIGN_MASK) == 0U) {
                SimtCopyTensorSlices<uint16_t>(
                    reinterpret_cast<__gm__ uint16_t*>(yGmAddr), reinterpret_cast<__gm__ uint16_t*>(inputTensor),
                    workspaceGmAddr, tensorCumsumBase, curStartIndex, curEndIndex, sliceSize * SIMT_B128_TO_B16_FACTOR);
            } else {
                SimtCopyTensorSlices<uint8_t>(
                    reinterpret_cast<__gm__ uint8_t*>(yGmAddr), reinterpret_cast<__gm__ uint8_t*>(inputTensor),
                    workspaceGmAddr, tensorCumsumBase, curStartIndex, curEndIndex, sliceSize * SIMT_B128_TO_B8_FACTOR);
            }
            continue;
        }
#endif
        SimtCopyTensorSlices<T>(yGmAddr, inputTensor, workspaceGmAddr, tensorCumsumBase, curStartIndex, curEndIndex,
                                sliceSize);
    }
}

template <typename T>
__aicore__ inline void DynamicStitchScatterSimt<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace)
{
    blockIdx_ = GetBlockIdx();
    ParseTilingData();
    curTensorNum_ = endTensorIndex_ - startTensorIndex_ + 1;
    xGmAddr_ = x;
    yGm_.SetGlobalBuffer((__gm__ T*)y);
    workspaceGm_.SetGlobalBuffer((__gm__ int32_t*)workspace);
    pipe_->InitBuffer(assistBuffer_, AlignUp((MAX_LIST_TENSOR_CNT + 1) * sizeof(int64_t), Ops::Base::GetUbBlockSize()));
}

template <typename T>
__aicore__ inline void DynamicStitchScatterSimt<T>::ParseTilingData()
{
    sliceSize_ = tilingData_->sliceSize;
    startTensorIndex_ = tilingData_->tensorStartList[blockIdx_];
    endTensorIndex_ = tilingData_->tensorEndList[blockIdx_];
    startOffset_ = tilingData_->tensorStartOffsetList[blockIdx_];
    endOffset_ = tilingData_->tensorEndOffsetList[blockIdx_];
}

template <typename T>
__aicore__ inline void DynamicStitchScatterSimt<T>::Process()
{
    if (blockIdx_ < tilingData_->usedCoreNum) {
        LocalTensor<int64_t> tensorCumsumListLocalTensor = assistBuffer_.Get<int64_t>();
        for (int i = startTensorIndex_; i <= endTensorIndex_ + 1; i++) {
            tensorCumsumListLocalTensor.SetValue(i, tilingData_->tensorCumsumList[i]);
        }
        event_t eventIdSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventIdSToV);
        WaitFlag<HardEvent::S_V>(eventIdSToV);
        __gm__ T* yGmAddr = (__gm__ T*)yGm_.GetPhyAddr();
        __gm__ int32_t* workspaceGmAddr = (__gm__ int32_t*)workspaceGm_.GetPhyAddr();
        __ubuf__ int64_t* tensorCumsumAddr = (__ubuf__ int64_t*)tensorCumsumListLocalTensor.GetPhyAddr();

        if (THREAD_NUM / (curTensorNum_ * sliceSize_) > 0) {
            asc_vf_call<SimtDataCopy<T>>(dim3{curTensorNum_, THREAD_NUM / (curTensorNum_ * sliceSize_), sliceSize_},
                                         xGmAddr_, startTensorIndex_, endTensorIndex_, startOffset_, endOffset_,
                                         tensorCumsumAddr, workspaceGmAddr, yGmAddr, sliceSize_);
        } else {
            asc_vf_call<SimtDataCopy<T>>(
                dim3{FIRST_DIM_THREAD_NUM, THREAD_NUM / (FIRST_DIM_THREAD_NUM * sliceSize_), sliceSize_}, xGmAddr_,
                startTensorIndex_, endTensorIndex_, startOffset_, endOffset_, tensorCumsumAddr, workspaceGmAddr,
                yGmAddr, sliceSize_);
        }
    }
}
} // namespace DynamicStitch

#endif // DYNAMIC_STITCH_SIMT_H
