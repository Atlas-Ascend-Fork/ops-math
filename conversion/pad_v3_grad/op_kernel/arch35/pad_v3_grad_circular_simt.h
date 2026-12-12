/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file pad_v3_grad_circular_simt.h
 * \brief pad_v3_grad__circular_simt
 */

#ifndef PAD_V3_GRAD_CIRCULAR_SIMT_H
#define PAD_V3_GRAD_CIRCULAR_SIMT_H

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "simt_api/asc_simt.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_bf16.h"
#include "pad_v3_grad_common.h"
#include "pad_v3_grad_struct.h"

constexpr int32_t CIRCULAR_THREAD_DIM = 2048;
constexpr int32_t CIRCULAR_HALF_THREAD_DIM = 1024;
constexpr int32_t CIRCULAR_QUARTER_THREAD_DIM = 512;
constexpr int32_t CIRCULAR_EIGHTH_THREAD_DIM = 256;
constexpr int32_t CIRCULAR_SIXTEENTH_THREAD_DIM = 128;
constexpr int8_t CONST3 = 3;

namespace PadV3Grad {
using namespace AscendC;

// WRAP_IN_WINDOW 为 false：正 padding 相对完整输入回绕（PadV3Grad 使用）；
// 为 true：先按负 padding 裁剪，正 padding 只在裁剪后的窗口内回绕（CircularPadGrad 使用，与 CircularPad 正向一致）
template <typename T, bool WRAP_IN_WINDOW = false>
class PadV3GradCircularSimt {
public:
    __aicore__ inline PadV3GradCircularSimt(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const PadV3GradACTilingData* tilingData);
    template <typename U>
    __aicore__ inline void Process();

private:
    GlobalTensor<T> mInputGM_;
    GlobalTensor<T> mOutputGM_;
    uint32_t mBlockIdx_;                       // 核号
    const PadV3GradACTilingData* mCircularTD_; // tilingData
};
template <typename U>
struct IdxAndTimes {
    U inGmIdx[CONST3]{0};
    uint8_t cnt = 1;
};

template <typename T, bool WRAP_IN_WINDOW>
__aicore__ inline void PadV3GradCircularSimt<T, WRAP_IN_WINDOW>::Init(GM_ADDR x, GM_ADDR y,
                                                                      const PadV3GradACTilingData* tilingData)
{
    mBlockIdx_ = GetBlockIdx();
    mCircularTD_ = tilingData;

    mInputGM_.SetGlobalBuffer((__gm__ T*)x);
    mOutputGM_.SetGlobalBuffer((__gm__ T*)y);
}

template <uint8_t DIM_NUM, typename U, typename GmOffsetType>
__simt_callee__ __aicore__ void CalPos(GmOffsetType yIdx, U* inIndex, U* outIndex, __ubuf__ U* outStrides,
                                       __ubuf__ U* leftPads, __ubuf__ GmOffsetType* magics,
                                       __ubuf__ GmOffsetType* shifts)
{
    for (uint8_t i = 0; i < DIM_NUM - 1; i++) {
        outIndex[i] = static_cast<U>(Simt::UintDiv(yIdx, magics[i], shifts[i])); // outIndex[i] = yIdx / outStrides[i];
        yIdx -= outIndex[i] * outStrides[i];                                     // yIdx = yIdx % outStrides[i];
    }
    outIndex[DIM_NUM - 1] = yIdx;

    // 当前输出位置再输入的索引
    for (uint8_t i = 0; i < DIM_NUM; i++) {
        inIndex[i] = outIndex[i] + leftPads[i];
    }
}

template <bool WRAP_IN_WINDOW, uint8_t DIM_NUM, typename U>
__simt_callee__ __aicore__ void CalCandidate(IdxAndTimes<U>* circularCandidateIdxCnt, U* inIndex, U* outIndex,
                                             __ubuf__ U* inStrides, __ubuf__ U* outShapes, __ubuf__ U* leftPads,
                                             __ubuf__ U* rightPads)
{
    for (uint8_t i = 0; i < DIM_NUM; i++) {
        if constexpr (WRAP_IN_WINDOW) {
            // 负 padding 先裁剪：窗口为 [nLeft, nLeft + winLen)，正 padding 在窗口内回绕
            U leftPad = leftPads[i];
            U rightPad = rightPads[i];
            U nLeft = leftPad < 0 ? -leftPad : 0;
            U nRight = rightPad < 0 ? -rightPad : 0;
            U pLeft = leftPad > 0 ? leftPad : 0;
            U pRight = rightPad > 0 ? rightPad : 0;
            U winLen = outShapes[i] - nLeft - nRight;
            U winIdx = outIndex[i] - nLeft;
            // 被负 padding 裁掉的位置没有梯度来源
            if (winIdx < 0 || winIdx >= winLen) {
                circularCandidateIdxCnt[i].cnt = 0;
                continue;
            }
            circularCandidateIdxCnt[i].inGmIdx[0] = inIndex[i] * inStrides[i];
            // 窗口末尾 pLeft 个元素同时接收左侧 padding 的梯度
            if (pLeft > 0 && winIdx >= winLen - pLeft) {
                circularCandidateIdxCnt[i].inGmIdx[circularCandidateIdxCnt[i].cnt] = (winIdx - winLen + pLeft) *
                                                                                     inStrides[i];
                circularCandidateIdxCnt[i].cnt++;
            }
            // 窗口开头 pRight 个元素同时接收右侧 padding 的梯度
            if (pRight > 0 && winIdx < pRight) {
                circularCandidateIdxCnt[i].inGmIdx[circularCandidateIdxCnt[i].cnt] = (winIdx + winLen + pLeft) *
                                                                                     inStrides[i];
                circularCandidateIdxCnt[i].cnt++;
            }
        } else {
            circularCandidateIdxCnt[i].inGmIdx[0] = inIndex[i] * inStrides[i];
            // 判断是否填充到左边
            if (outIndex[i] >= outShapes[i] - leftPads[i]) {
                circularCandidateIdxCnt[i].inGmIdx[circularCandidateIdxCnt[i].cnt] = (inIndex[i] - outShapes[i]) *
                                                                                     inStrides[i];
                circularCandidateIdxCnt[i].cnt++;
            }
            // 判断是否填充到右边
            if (outIndex[i] < rightPads[i]) {
                circularCandidateIdxCnt[i].inGmIdx[circularCandidateIdxCnt[i].cnt] = (inIndex[i] + outShapes[i]) *
                                                                                     inStrides[i];
                circularCandidateIdxCnt[i].cnt++;
            }
        }
    }
}

template <typename T, typename CastType, typename GmOffsetType>
__simt_callee__ __aicore__ void CopyOut(GmOffsetType idx, __gm__ volatile T* outputGM, CastType total)
{
    if constexpr (std::is_same_v<T, bfloat16_t>) {
        outputGM[idx] = __float2bfloat16_rn_sat(total);
    } else if constexpr (std::is_same_v<T, float16_t>) {
        outputGM[idx] = __float2half_rn_sat(total);
    } else {
        outputGM[idx] = total;
    }
}

template <typename T, uint8_t DIM_NUM, typename U, typename GmOffsetType, typename CastType, bool WRAP_IN_WINDOW>
__simt_vf__ LAUNCH_BOUND(CIRCULAR_EIGHTH_THREAD_DIM) __aicore__
    void SimtComputeCircularOne(__gm__ T* inputGM, __gm__ volatile T* outputGM, GmOffsetType outputSize,
                                uint32_t blockIdx, uint32_t blockNum, __ubuf__ U* inShapes, __ubuf__ U* outShapes,
                                __ubuf__ U* inStrides, __ubuf__ U* outStrides, __ubuf__ U* leftPads,
                                __ubuf__ U* rightPads, __ubuf__ GmOffsetType* magics, __ubuf__ GmOffsetType* shifts,
                                __ubuf__ U* cutBounds)
{
    for (GmOffsetType idx = blockIdx * blockDim.x + threadIdx.x; idx < outputSize; idx += blockNum * blockDim.x) {
        U outIndex[DIM_NUM]{0};
        U inIndex[DIM_NUM]{0};
        GmOffsetType yIdx = idx;

        // 计算输出索引
        CalPos<DIM_NUM, U, GmOffsetType>(yIdx, inIndex, outIndex, outStrides, leftPads, magics, shifts);

        // 在每一维上填充的个数（包括自身）及其偏移
        IdxAndTimes<U> circularInIdxCnt1[DIM_NUM];

        CalCandidate<WRAP_IN_WINDOW, DIM_NUM, U>(circularInIdxCnt1, inIndex, outIndex, inStrides, outShapes, leftPads,
                                                 rightPads);

        CastType total = 0;
        for (uint8_t a0 = 0; a0 < circularInIdxCnt1[0].cnt; a0++) {
            if (circularInIdxCnt1[0].inGmIdx[a0] < 0 || circularInIdxCnt1[0].inGmIdx[a0] >= cutBounds[0]) {
                continue;
            }
            GmOffsetType a0Offset = static_cast<GmOffsetType>(circularInIdxCnt1[0].inGmIdx[a0]);
            CastType tmpVal;
            if constexpr (std::is_same_v<T, bfloat16_t>) {
                tmpVal = __bfloat162float(inputGM[a0Offset]);
            } else if constexpr (std::is_same_v<T, float16_t>) {
                tmpVal = __half2float(inputGM[a0Offset]);
            } else {
                tmpVal = inputGM[a0Offset];
            }
            total += tmpVal;
        }
        CopyOut<T, CastType, GmOffsetType>(idx, outputGM, total);
    }
}

template <typename T, uint8_t DIM_NUM, typename U, typename GmOffsetType, typename CastType, bool WRAP_IN_WINDOW>
__simt_vf__ LAUNCH_BOUND(CIRCULAR_EIGHTH_THREAD_DIM) __aicore__
    void SimtComputeCircularTwo(__gm__ T* inputGM, __gm__ volatile T* outputGM, GmOffsetType outputSize,
                                uint32_t blockIdx, uint32_t blockNum, __ubuf__ U* inShapes, __ubuf__ U* outShapes,
                                __ubuf__ U* inStrides, __ubuf__ U* outStrides, __ubuf__ U* leftPads,
                                __ubuf__ U* rightPads, __ubuf__ GmOffsetType* magics, __ubuf__ GmOffsetType* shifts,
                                __ubuf__ U* cutBounds)
{
    for (GmOffsetType idx = blockIdx * blockDim.x + threadIdx.x; idx < outputSize; idx += blockNum * blockDim.x) {
        U outIndex[DIM_NUM]{0};
        U inIndex[DIM_NUM]{0};
        uint64_t yIdx = idx;

        // 计算输出索引
        CalPos<DIM_NUM, U, GmOffsetType>(yIdx, inIndex, outIndex, outStrides, leftPads, magics, shifts);

        // 在每一维上填充的个数（包括自身）及其偏移
        IdxAndTimes<U> circularInIdxCnt2[DIM_NUM];

        CalCandidate<WRAP_IN_WINDOW, DIM_NUM, U>(circularInIdxCnt2, inIndex, outIndex, inStrides, outShapes, leftPads,
                                                 rightPads);

        CastType total = 0;
        for (uint8_t a0 = 0; a0 < circularInIdxCnt2[0].cnt; a0++) {
            if (circularInIdxCnt2[0].inGmIdx[a0] < 0 || circularInIdxCnt2[0].inGmIdx[a0] >= cutBounds[0]) {
                continue;
            }
            GmOffsetType a0Offset = static_cast<GmOffsetType>(circularInIdxCnt2[0].inGmIdx[a0]);
            for (uint8_t a1 = 0; a1 < circularInIdxCnt2[1].cnt; a1++) {
                if (circularInIdxCnt2[1].inGmIdx[a1] < 0 || circularInIdxCnt2[1].inGmIdx[a1] >= cutBounds[1]) {
                    continue;
                }
                GmOffsetType a1Offset = a0Offset + static_cast<GmOffsetType>(circularInIdxCnt2[1].inGmIdx[a1]);
                CastType tmpVal;
                if constexpr (std::is_same_v<T, bfloat16_t>) {
                    tmpVal = __bfloat162float(inputGM[a1Offset]);
                } else if constexpr (std::is_same_v<T, float16_t>) {
                    tmpVal = __half2float(inputGM[a1Offset]);
                } else {
                    tmpVal = inputGM[a1Offset];
                }
                total += tmpVal;
            }
        }
        CopyOut<T, CastType, GmOffsetType>(idx, outputGM, total);
    }
}

template <typename T, uint8_t DIM_NUM, typename U, typename GmOffsetType, typename CastType, bool WRAP_IN_WINDOW>
__simt_vf__ LAUNCH_BOUND(CIRCULAR_EIGHTH_THREAD_DIM) __aicore__
    void SimtComputeCircularThree(__gm__ T* inputGM, __gm__ volatile T* outputGM, GmOffsetType outputSize,
                                  uint32_t blockIdx, uint32_t blockNum, __ubuf__ U* inShapes, __ubuf__ U* outShapes,
                                  __ubuf__ U* inStrides, __ubuf__ U* outStrides, __ubuf__ U* leftPads,
                                  __ubuf__ U* rightPads, __ubuf__ GmOffsetType* magics, __ubuf__ GmOffsetType* shifts,
                                  __ubuf__ U* cutBounds)
{
    for (GmOffsetType idx = blockIdx * blockDim.x + threadIdx.x; idx < outputSize; idx += blockNum * blockDim.x) {
        U outIndex[DIM_NUM]{0};
        U inIndex[DIM_NUM]{0};
        GmOffsetType yIdx = idx;

        // 计算输出索引
        CalPos<DIM_NUM, U, GmOffsetType>(yIdx, inIndex, outIndex, outStrides, leftPads, magics, shifts);

        // 在每一维上填充的个数（包括自身）及其偏移
        IdxAndTimes<U> circularInIdxCnt3[DIM_NUM];

        CalCandidate<WRAP_IN_WINDOW, DIM_NUM, U>(circularInIdxCnt3, inIndex, outIndex, inStrides, outShapes, leftPads,
                                                 rightPads);

        CastType total = 0;

        for (uint8_t a0 = 0; a0 < circularInIdxCnt3[0].cnt; a0++) {
            if (circularInIdxCnt3[0].inGmIdx[a0] < 0 || circularInIdxCnt3[0].inGmIdx[a0] >= cutBounds[0]) {
                continue;
            }
            GmOffsetType a0Offset = static_cast<GmOffsetType>(circularInIdxCnt3[0].inGmIdx[a0]);
            for (uint8_t a1 = 0; a1 < circularInIdxCnt3[1].cnt; a1++) {
                if (circularInIdxCnt3[1].inGmIdx[a1] < 0 || circularInIdxCnt3[1].inGmIdx[a1] >= cutBounds[1]) {
                    continue;
                }
                GmOffsetType a1Offset = a0Offset + static_cast<GmOffsetType>(circularInIdxCnt3[1].inGmIdx[a1]);
                for (uint8_t a2 = 0; a2 < circularInIdxCnt3[2].cnt; a2++) {
                    if (circularInIdxCnt3[2].inGmIdx[a2] < 0 || circularInIdxCnt3[2].inGmIdx[a2] >= cutBounds[2]) {
                        continue;
                    }
                    GmOffsetType a2Offset = a1Offset + static_cast<GmOffsetType>(circularInIdxCnt3[2].inGmIdx[a2]);
                    CastType tmpVal;
                    if constexpr (std::is_same_v<T, bfloat16_t>) {
                        tmpVal = __bfloat162float(inputGM[a2Offset]);
                    } else if constexpr (std::is_same_v<T, float16_t>) {
                        tmpVal = __half2float(inputGM[a2Offset]);
                    } else {
                        tmpVal = inputGM[a2Offset];
                    }
                    total += tmpVal;
                }
            }
        }
        CopyOut<T, CastType, GmOffsetType>(idx, outputGM, total);
    }
}

template <typename T, uint8_t DIM_NUM, typename U, typename GmOffsetType, typename CastType, bool WRAP_IN_WINDOW>
__simt_vf__ LAUNCH_BOUND(CIRCULAR_EIGHTH_THREAD_DIM) __aicore__
    void SimtComputeCircularFour(__gm__ T* inputGM, __gm__ volatile T* outputGM, GmOffsetType outputSize,
                                 uint32_t blockIdx, uint32_t blockNum, __ubuf__ U* inShapes, __ubuf__ U* outShapes,
                                 __ubuf__ U* inStrides, __ubuf__ U* outStrides, __ubuf__ U* leftPads,
                                 __ubuf__ U* rightPads, __ubuf__ GmOffsetType* magics, __ubuf__ GmOffsetType* shifts,
                                 __ubuf__ U* cutBounds)
{
    for (GmOffsetType idx = blockIdx * blockDim.x + threadIdx.x; idx < outputSize; idx += blockNum * blockDim.x) {
        U outIndex[DIM_NUM]{0};
        U inIndex[DIM_NUM]{0};
        GmOffsetType yIdx = idx;

        // 计算输出索引
        CalPos<DIM_NUM, U, GmOffsetType>(yIdx, inIndex, outIndex, outStrides, leftPads, magics, shifts);

        // 在每一维上填充的个数（包括自身）及其偏移
        IdxAndTimes<U> circularInIdxCnt4[DIM_NUM];

        CalCandidate<WRAP_IN_WINDOW, DIM_NUM, U>(circularInIdxCnt4, inIndex, outIndex, inStrides, outShapes, leftPads,
                                                 rightPads);

        CastType total = 0;
        for (uint8_t a0 = 0; a0 < circularInIdxCnt4[0].cnt; a0++) {
            if (circularInIdxCnt4[0].inGmIdx[a0] < 0 || circularInIdxCnt4[0].inGmIdx[a0] >= cutBounds[0]) {
                continue;
            }
            GmOffsetType a0Offset = static_cast<GmOffsetType>(circularInIdxCnt4[0].inGmIdx[a0]);
            for (uint8_t a1 = 0; a1 < circularInIdxCnt4[1].cnt; a1++) {
                if (circularInIdxCnt4[1].inGmIdx[a1] < 0 || circularInIdxCnt4[1].inGmIdx[a1] >= cutBounds[1]) {
                    continue;
                }
                GmOffsetType a1Offset = a0Offset + static_cast<GmOffsetType>(circularInIdxCnt4[1].inGmIdx[a1]);
                for (uint8_t a2 = 0; a2 < circularInIdxCnt4[2].cnt; a2++) {
                    if (circularInIdxCnt4[2].inGmIdx[a2] < 0 || circularInIdxCnt4[2].inGmIdx[a2] >= cutBounds[2]) {
                        continue;
                    }
                    GmOffsetType a2Offset = a1Offset + static_cast<GmOffsetType>(circularInIdxCnt4[2].inGmIdx[a2]);
                    for (uint8_t a3 = 0; a3 < circularInIdxCnt4[3].cnt; a3++) {
                        if (circularInIdxCnt4[3].inGmIdx[a3] < 0 || circularInIdxCnt4[3].inGmIdx[a3] >= cutBounds[3]) {
                            continue;
                        }
                        GmOffsetType a3Offset = a2Offset + static_cast<GmOffsetType>(circularInIdxCnt4[3].inGmIdx[a3]);
                        CastType tmpVal;
                        if constexpr (std::is_same_v<T, bfloat16_t>) {
                            tmpVal = __bfloat162float(inputGM[a3Offset]);
                        } else if constexpr (std::is_same_v<T, float16_t>) {
                            tmpVal = __half2float(inputGM[a3Offset]);
                        } else {
                            tmpVal = inputGM[a3Offset];
                        }
                        total += tmpVal;
                    }
                }
            }
        }
        CopyOut<T, CastType, GmOffsetType>(idx, outputGM, total);
    }
}

template <typename T, uint8_t DIM_NUM, typename U, typename GmOffsetType, typename CastType, bool WRAP_IN_WINDOW>
__simt_vf__ LAUNCH_BOUND(CIRCULAR_EIGHTH_THREAD_DIM) __aicore__
    void SimtComputeCircularFive(__gm__ T* inputGM, __gm__ volatile T* outputGM, GmOffsetType outputSize,
                                 uint32_t blockIdx, uint32_t blockNum, __ubuf__ U* inShapes, __ubuf__ U* outShapes,
                                 __ubuf__ U* inStrides, __ubuf__ U* outStrides, __ubuf__ U* leftPads,
                                 __ubuf__ U* rightPads, __ubuf__ GmOffsetType* magics, __ubuf__ GmOffsetType* shifts,
                                 __ubuf__ U* cutBounds)
{
    for (GmOffsetType idx = blockIdx * blockDim.x + threadIdx.x; idx < outputSize; idx += blockNum * blockDim.x) {
        U outIndex[DIM_NUM]{0};
        U inIndex[DIM_NUM]{0};
        GmOffsetType yIdx = idx;

        // 计算输出索引
        CalPos<DIM_NUM, U, GmOffsetType>(yIdx, inIndex, outIndex, outStrides, leftPads, magics, shifts);

        // 在每一维上填充的个数（包括自身）及其偏移
        IdxAndTimes<U> circularInIdxCnt5[DIM_NUM];

        CalCandidate<WRAP_IN_WINDOW, DIM_NUM, U>(circularInIdxCnt5, inIndex, outIndex, inStrides, outShapes, leftPads,
                                                 rightPads);

        CastType total = 0;
        for (uint8_t a0 = 0; a0 < circularInIdxCnt5[0].cnt; a0++) {
            if (circularInIdxCnt5[0].inGmIdx[a0] < 0 || circularInIdxCnt5[0].inGmIdx[a0] >= cutBounds[0]) {
                continue;
            }
            GmOffsetType a0Offset = static_cast<GmOffsetType>(circularInIdxCnt5[0].inGmIdx[a0]);
            for (uint8_t a1 = 0; a1 < circularInIdxCnt5[1].cnt; a1++) {
                if (circularInIdxCnt5[1].inGmIdx[a1] < 0 || circularInIdxCnt5[1].inGmIdx[a1] >= cutBounds[1]) {
                    continue;
                }
                GmOffsetType a1Offset = a0Offset + static_cast<GmOffsetType>(circularInIdxCnt5[1].inGmIdx[a1]);
                for (uint8_t a2 = 0; a2 < circularInIdxCnt5[2].cnt; a2++) {
                    if (circularInIdxCnt5[2].inGmIdx[a2] < 0 || circularInIdxCnt5[2].inGmIdx[a2] >= cutBounds[2]) {
                        continue;
                    }
                    GmOffsetType a2Offset = a1Offset + static_cast<GmOffsetType>(circularInIdxCnt5[2].inGmIdx[a2]);
                    for (uint8_t a3 = 0; a3 < circularInIdxCnt5[3].cnt; a3++) {
                        if (circularInIdxCnt5[3].inGmIdx[a3] < 0 || circularInIdxCnt5[3].inGmIdx[a3] >= cutBounds[3]) {
                            continue;
                        }
                        GmOffsetType a3Offset = a2Offset + static_cast<GmOffsetType>(circularInIdxCnt5[3].inGmIdx[a3]);
                        for (uint8_t a4 = 0; a4 < circularInIdxCnt5[4].cnt; a4++) {
                            if (circularInIdxCnt5[4].inGmIdx[a4] < 0 ||
                                circularInIdxCnt5[4].inGmIdx[a4] >= cutBounds[4]) {
                                continue;
                            }
                            GmOffsetType a4Offset = a3Offset +
                                                    static_cast<GmOffsetType>(circularInIdxCnt5[4].inGmIdx[a4]);
                            CastType tmpVal;
                            if constexpr (std::is_same_v<T, bfloat16_t>) {
                                tmpVal = __bfloat162float(inputGM[a4Offset]);
                            } else if constexpr (std::is_same_v<T, float16_t>) {
                                tmpVal = __half2float(inputGM[a4Offset]);
                            } else {
                                tmpVal = inputGM[a4Offset];
                            }
                            total += tmpVal;
                        }
                    }
                }
            }
        }
        CopyOut<T, CastType, GmOffsetType>(idx, outputGM, total);
    }
}

template <typename T, bool WRAP_IN_WINDOW>
template <typename U>
__aicore__ inline void PadV3GradCircularSimt<T, WRAP_IN_WINDOW>::Process()
{
    using CastType = PadV3GradCastType<T>;
    using GmOffsetType = PadV3GradGmOffsetType<U>;

    // 快速除参数
    __ubuf__ GmOffsetType magics[PAD_GRAD_MAX_DIMS_NUM];
    __ubuf__ GmOffsetType shifts[PAD_GRAD_MAX_DIMS_NUM];
    // tiling data
    __ubuf__ U inShapes[PAD_GRAD_MAX_DIMS_NUM];
    __ubuf__ U outShapes[PAD_GRAD_MAX_DIMS_NUM];
    __ubuf__ U inStrides[PAD_GRAD_MAX_DIMS_NUM];
    __ubuf__ U outStrides[PAD_GRAD_MAX_DIMS_NUM];
    __ubuf__ U leftPads[PAD_GRAD_MAX_DIMS_NUM];
    __ubuf__ U rightPads[PAD_GRAD_MAX_DIMS_NUM];
    // 裁剪边界
    __ubuf__ U cutBounds[PAD_GRAD_MAX_DIMS_NUM];

    uint32_t blockNum = AscendC::GetBlockNum(); // 获取到核数
    GmOffsetType outputSize = 0;
    if (!PrepareSimtGradArrays<U, GmOffsetType>(mCircularTD_, blockNum, magics, shifts, inShapes, outShapes, inStrides,
                                                outStrides, leftPads, rightPads, cutBounds, outputSize)) {
        return;
    }

    if (mCircularTD_->dimNum == 1) {
        asc_vf_call<SimtComputeCircularOne<T, 1, U, GmOffsetType, CastType, WRAP_IN_WINDOW>>(
            dim3(CIRCULAR_EIGHTH_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, inShapes, outShapes,
            inStrides, outStrides, leftPads, rightPads, magics, shifts, cutBounds);
    } else if (mCircularTD_->dimNum == 2) {
        asc_vf_call<SimtComputeCircularTwo<T, 2, U, GmOffsetType, CastType, WRAP_IN_WINDOW>>(
            dim3(CIRCULAR_EIGHTH_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, inShapes, outShapes,
            inStrides, outStrides, leftPads, rightPads, magics, shifts, cutBounds);
    } else if (mCircularTD_->dimNum == 3) {
        asc_vf_call<SimtComputeCircularThree<T, 3, U, GmOffsetType, CastType, WRAP_IN_WINDOW>>(
            dim3(CIRCULAR_EIGHTH_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, inShapes, outShapes,
            inStrides, outStrides, leftPads, rightPads, magics, shifts, cutBounds);
    } else if (mCircularTD_->dimNum == 4) {
        asc_vf_call<SimtComputeCircularFour<T, 4, U, GmOffsetType, CastType, WRAP_IN_WINDOW>>(
            dim3(CIRCULAR_EIGHTH_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, inShapes, outShapes,
            inStrides, outStrides, leftPads, rightPads, magics, shifts, cutBounds);
    } else if (mCircularTD_->dimNum == 5) {
        asc_vf_call<SimtComputeCircularFive<T, 5, U, GmOffsetType, CastType, WRAP_IN_WINDOW>>(
            dim3(CIRCULAR_EIGHTH_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, inShapes, outShapes,
            inStrides, outStrides, leftPads, rightPads, magics, shifts, cutBounds);
    }
}

} // namespace PadV3Grad
#endif
