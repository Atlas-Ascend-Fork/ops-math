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
 * \file pad_circular_huge_width.h
 * \brief pad circular mode implement for w axis situation
 */

#ifndef PAD_CIRCULAR_HUGE_WIDTH_H_
#define PAD_CIRCULAR_HUGE_WIDTH_H_

#include "kernel_operator.h"
#include "pad_common.h"
#include "pad_v3_struct.h"

namespace PadV3 {
using namespace AscendC;

template <typename T>
class KernelPadCircularWithHugeWidth {
private:
    uint32_t inStart;

    static constexpr uint32_t CONST3 = 3;
    // 前置轴候选输出位置槽位数: 尾轴候选存放在独立成员中，故前置轴最多 PAD_MAX_DIMS_NUM - 1 根
    static constexpr uint32_t AXIS_SLOT_NUM = PAD_MAX_DIMS_NUM - 1;

    struct outIdxAndTimes {
        uint64_t outGmIdx[CONST3]{0};
        uint8_t cnt = 1;
    };

    GlobalTensor<T> input_;
    GlobalTensor<T> output_;

    TBuf<TPosition::VECCALC> inQueue_;
    TPipe* pipe_ = nullptr;

    uint32_t blockIdx_;

    const PadACTilingData* mTD = nullptr;

    uint64_t inIndex_[PAD_MAX_DIMS_NUM] = {0, 0, 0, 0, 0, 0, 0, 0};

    uint32_t leftUbStartIdx_{0};
    uint32_t leftUbCopyLen_{0};
    uint64_t leftOutGmIdx{0};

    uint32_t rightUbCopyLen_{0};
    uint64_t rightOutGmIdx{0};

    uint32_t leftUnalignUbStartIdx_{0};
    uint32_t leftUnalignLen{0};
    uint64_t leftUnalignOutGmIdx{0};

    // 尾轴 tile 内"恒等拷出"的可见区间(负 pad 裁剪后仍落在输出内的部分):
    // 输出起始坐标 ubVisOutIdx_，UB 内元素偏移 ubVisOff_，长度 ubVisLen_，
    // 其中 ubHeadLen_ 为起点非 32B 对齐、需先经向量搬到辅助区的头部长度
    uint64_t ubVisOutIdx_{0};
    uint32_t ubVisOff_{0};
    uint32_t ubVisLen_{0};
    uint32_t ubHeadLen_{0};

    uint8_t mUbAxis{0};
    uint64_t mUbFactor{0};

    uint64_t factorOfmUbAxis{0};
    uint64_t mDataLen{0};
    uint8_t mDim{0};

    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyExtParams copyInParams;

    DataCopyExtParams copyOutParams;

    // 尾轴右 pad，可为负(右裁剪)
    int64_t originRightPad{0};

    static constexpr uint32_t BLK_ELEMS = UB_BLOCK / sizeof(T);

public:
    __aicore__ inline KernelPadCircularWithHugeWidth(TPipe* pipe, const PadACTilingData* tilingData)
    {
        pipe_ = pipe;
        mTD = tilingData;

        copyInParams.blockCount = 1;
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;

        copyOutParams.blockCount = 1;
        copyOutParams.srcStride = 0;
        copyOutParams.dstStride = 0;
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR paddings, GM_ADDR y)
    {
        blockIdx_ = GetBlockIdx();

        input_.SetGlobalBuffer((__gm__ T*)x);
        output_.SetGlobalBuffer((__gm__ T*)y);

        pipe_->InitBuffer(inQueue_, BUFFER_NUM * (mTD->additionTileSize + mTD->outTileSize));

        mUbFactor = mTD->ubFactor;
        mDim = mTD->dimNum;
        mUbAxis = mTD->ubAxis;

        inStart = mTD->additionTileSize / sizeof(T);
    }

    __aicore__ inline void Process()
    {
        uint32_t startIdx = blockIdx_ * mTD->ubPerCount;
        if (startIdx >= mTD->ubTotalCount) {
            return;
        }

        uint32_t endIdx = (blockIdx_ + 1L) * mTD->ubPerCount;
        endIdx = (endIdx < mTD->ubTotalCount ? endIdx : mTD->ubTotalCount);

        factorOfmUbAxis = CeilDiv(mTD->inShape[mUbAxis], mUbFactor);

        // rightPad 不在 tilingData 中，由 outShape - leftPad - inShape 反推；
        // 按有符号运算，负 pad(裁剪)时不会被无符号回绕当成巨值
        const int64_t inShapeUb = static_cast<int64_t>(mTD->inShape[mUbAxis]);
        const int64_t leftPadUb = mTD->leftPad[mUbAxis];
        originRightPad = static_cast<int64_t>(mTD->outShape[mUbAxis]) - leftPadUb - inShapeUb;
        // 尾轴"恒等拷出"的可见输入区间 [visBegin, visEnd): 左裁剪抬高下界，右裁剪降低上界
        const int64_t visBegin = (leftPadUb < 0) ? -leftPadUb : 0;
        const int64_t visEnd = (originRightPad < 0) ? (inShapeUb + originRightPad) : inShapeUb;

        for (uint32_t idx = startIdx; idx < endIdx; idx++) {
            uint32_t curIdx = idx;
            uint64_t inAddr = 0;

            for (int32_t i = mUbAxis; i >= 0; i--) {
                uint64_t factor = mTD->inShape[i];
                if (i == mUbAxis)
                    factor = factorOfmUbAxis;

                inIndex_[i] = (i == mUbAxis ? curIdx % factor * mUbFactor : curIdx % factor);

                curIdx = curIdx / factor;

                inAddr += inIndex_[i] * mTD->inStride[i];
            }

            mDataLen = (inIndex_[mUbAxis] + mUbFactor <= mTD->inShape[mUbAxis] ?
                            mUbFactor :
                            mTD->inShape[mUbAxis] - inIndex_[mUbAxis]);

            CalcUbAxisVisRange(visBegin, visEnd, leftPadUb);

            ProcessOneStep(idx - startIdx, inAddr, idx + BUFFER_NUM < endIdx);
        }
    }

    // 计算尾轴当前 tile 内"恒等拷出"的可见区间: UB 内起始偏移/长度、对应输出起始坐标，
    // 以及起点未 32B 对齐时需先经向量搬到辅助区的头部长度(MTE3 要求 UB 源地址 32B 对齐)
    __aicore__ inline void CalcUbAxisVisRange(int64_t visBegin, int64_t visEnd, int64_t leftPadUb)
    {
        const int64_t tileBegin = static_cast<int64_t>(inIndex_[mUbAxis]);
        const int64_t tileEnd = tileBegin + static_cast<int64_t>(mDataLen);
        const int64_t lo = (tileBegin > visBegin) ? tileBegin : visBegin;
        const int64_t hi = (tileEnd < visEnd) ? tileEnd : visEnd;
        if (hi <= lo) {
            ubVisOff_ = 0;
            ubVisLen_ = 0;
            ubHeadLen_ = 0;
            ubVisOutIdx_ = 0;
            return;
        }
        ubVisOff_ = static_cast<uint32_t>(lo - tileBegin);
        ubVisLen_ = static_cast<uint32_t>(hi - lo);
        ubVisOutIdx_ = static_cast<uint64_t>(lo + leftPadUb);
        const uint32_t alignedOff = CeilAlign(ubVisOff_, BLK_ELEMS);
        ubHeadLen_ = (alignedOff > ubVisOff_) ? min(alignedOff - ubVisOff_, ubVisLen_) : 0;
    }

private:
    __aicore__ inline void ProcessOneStep(uint32_t idx, uint64_t inAddr, bool slotReuse)
    {
        LocalTensor<T> srcLocal = inQueue_.Get<T>();
        LocalTensor<T> src = srcLocal[(idx & 1) * (mTD->additionTileSize + mTD->outTileSize) / sizeof(T)];

        copyInParams.blockLen = mDataLen * sizeof(T);

        if (idx > 1) {
            if (idx & 1)
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            else
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        DataCopyPad(src[inStart], input_[inAddr], copyInParams, padParams);

        // 前置轴按轴号占 0..mDim-2 槽(共 AXIS_SLOT_NUM 槽)，故支持到 PAD_MAX_DIMS_NUM 维
        outIdxAndTimes outIdxCnt[AXIS_SLOT_NUM];

        const int64_t leftPadUb = mTD->leftPad[mUbAxis];
        const int64_t inIdxUb = static_cast<int64_t>(inIndex_[mUbAxis]);
        const int64_t inShapeUb = static_cast<int64_t>(mTD->inShape[mUbAxis]);
        const int64_t dataLen = static_cast<int64_t>(mDataLen);
        // 左回绕源区间起点: 输入下标 >= inShape - leftPad 的元素会被复制到输出左侧回绕区
        const int64_t needLeftStart = inShapeUb - leftPadUb;

        // 左回绕区: 仅 leftPad > 0 时存在(leftPad <= 0 为左裁剪，输出侧没有左回绕区)
        if (leftPadUb <= 0 || inIdxUb + dataLen <= needLeftStart) {
            leftUbCopyLen_ = 0;
            leftUbStartIdx_ = 0;
        } else {
            leftUbStartIdx_ = static_cast<uint32_t>((inIdxUb < needLeftStart) ? (needLeftStart - inIdxUb) : 0);
            leftUbCopyLen_ = static_cast<uint32_t>(dataLen - static_cast<int64_t>(leftUbStartIdx_));
            leftOutGmIdx = static_cast<uint64_t>(inIdxUb + static_cast<int64_t>(leftUbStartIdx_) - needLeftStart);
        }

        // 右回绕区: 仅 rightPad > 0 时存在(rightPad <= 0 为右裁剪，输出侧没有右回绕区；
        // 原实现按无符号比较，右裁剪时该分支会对每个 tile 误触发并写出非法地址)
        if (originRightPad <= 0 || inIdxUb >= originRightPad) {
            rightUbCopyLen_ = 0;
        } else {
            rightUbCopyLen_ = static_cast<uint32_t>((inIdxUb + dataLen <= originRightPad) ? dataLen :
                                                                                            (originRightPad - inIdxUb));
            rightOutGmIdx = static_cast<uint64_t>(inShapeUb + leftPadUb + inIdxUb);
        }

        for (uint8_t i = 0; i < mDim - 1; ++i) {
            CalcAxisOutIdx(i, outIdxCnt[i]);
        }

        leftUnalignLen = 0;

        if (leftUbCopyLen_ != 0 && (leftUbStartIdx_ % BLK_ELEMS) != 0) {
            leftUnalignUbStartIdx_ = leftUbStartIdx_;
            leftUnalignLen = CeilAlign(leftUbStartIdx_, BLK_ELEMS) - leftUbStartIdx_;
            leftUnalignOutGmIdx = static_cast<uint64_t>(inIdxUb + static_cast<int64_t>(leftUnalignUbStartIdx_) -
                                                        needLeftStart);

            leftUbStartIdx_ = leftUbStartIdx_ + leftUnalignLen;

            if (leftUnalignLen >= leftUbCopyLen_) {
                leftUnalignLen = leftUbCopyLen_;
                leftUbCopyLen_ = 0;
            } else {
                leftUbCopyLen_ -= leftUnalignLen;
                leftOutGmIdx = static_cast<uint64_t>(inIdxUb + static_cast<int64_t>(leftUbStartIdx_) - needLeftStart);
            }
        }

        PadOneLine(src, idx);

        CopyOut(src, idx, outIdxCnt, slotReuse);
    }

    // 计算单根前置轴的候选输出偏移(已乘 outStride)，最多 3 个: 恒等位置、左回绕位置、右回绕位置。
    // 负 pad(裁剪)时恒等位置可能落到输出之外，必须按可见性过滤，否则会写出非法 GM 地址；
    // 回绕位置只在对应侧 pad > 0 时存在，此时恒落在 [0, outShape) 内(host 已保证 inShape + pad >= 0)
    __aicore__ inline void CalcAxisOutIdx(uint8_t axis, outIdxAndTimes& slot)
    {
        const int64_t inIdx = static_cast<int64_t>(inIndex_[axis]);
        const int64_t lp = mTD->leftPad[axis];
        const int64_t inShapeI = static_cast<int64_t>(mTD->inShape[axis]);
        const int64_t outShapeI = static_cast<int64_t>(mTD->outShape[axis]);
        const int64_t rp = outShapeI - lp - inShapeI;
        const uint64_t stride = mTD->outStride[axis];
        slot.cnt = 0;

        const int64_t idOut = inIdx + lp;
        if (idOut >= 0 && idOut < outShapeI) {
            slot.outGmIdx[slot.cnt++] = static_cast<uint64_t>(idOut) * stride;
        }
        if (lp > 0 && inIdx >= inShapeI - lp) {
            slot.outGmIdx[slot.cnt++] = static_cast<uint64_t>(inIdx - (inShapeI - lp)) * stride;
        }
        if (rp > 0 && inIdx <= rp - 1) {
            slot.outGmIdx[slot.cnt++] = static_cast<uint64_t>(inShapeI + lp + inIdx) * stride;
        }
    }

    __aicore__ inline void PadOneLine(LocalTensor<T> src, uint32_t idx)
    {
        if (leftUnalignLen == 0 && ubHeadLen_ == 0) {
            if (idx & 1)
                SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
            else
                SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);

            if (idx & 1)
                WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
            else
                WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        } else {
            if (idx & 1)
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            else
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            if (idx & 1)
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            else
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            if (leftUnalignLen != 0) {
                PadBothSide(src);
            }

            StageVisHead(src);

            if (idx & 1)
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            else
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);

            if (idx & 1)
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            else
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        }
    }

    // 裁剪(负 pad)场景下，恒等拷出的可见区间起点在 UB 内可能不是 32B 对齐，而 MTE3 要求 UB 源地址对齐，
    // 故把非对齐头部(< BLK_ELEMS 个元素)用向量非对齐读写搬到 slot 起始的辅助区暂存，再由 MTE3 搬出。
    // 头部仅在 leftPad < 0 时出现，此时左回绕区必然空闲(leftUnalignLen == 0)，两者不会争用辅助区
    __aicore__ inline void StageVisHead(LocalTensor<T> src)
    {
        if (ubHeadLen_ == 0) {
            return;
        }
        __ubuf__ T* slotAddr = (__ubuf__ T*)src.GetPhyAddr();
        __ubuf__ T* headSrcAddr = slotAddr + inStart + ubVisOff_;
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<T> vReg;
            AscendC::Reg::UnalignRegForLoad uReg;
            AscendC::Reg::UnalignRegForStore uReg1;

            AscendC::Reg::LoadUnAlignPre(uReg, headSrcAddr);
            AscendC::Reg::LoadUnAlign(vReg, uReg, headSrcAddr);
            AscendC::Reg::StoreUnAlign(slotAddr, vReg, uReg1, ubHeadLen_);
            AscendC::Reg::StoreUnAlignPost(slotAddr, uReg1, 0);
        }
    }

    __aicore__ inline void PadBothSide(LocalTensor<T> src)
    {
        __ubuf__ T* srcAddr = (__ubuf__ T*)src.GetPhyAddr();
        __ubuf__ T* srcLeftDataAddr = srcAddr + inStart + leftUnalignUbStartIdx_;
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<T> vReg;
            AscendC::Reg::UnalignRegForLoad uReg;
            AscendC::Reg::UnalignRegForStore uReg1;

            AscendC::Reg::LoadUnAlignPre(uReg, srcLeftDataAddr);
            AscendC::Reg::LoadUnAlign(vReg, uReg, srcLeftDataAddr);
            AscendC::Reg::StoreUnAlign(srcAddr, vReg, uReg1, leftUnalignLen);
            AscendC::Reg::StoreUnAlignPost(srcAddr, uReg1, 0);
        }
    }

    __aicore__ inline void CopyOutOneLine(const LocalTensor<T>& src, uint64_t outAddr)
    {
        // 恒等拷出: 负 pad(裁剪)时只拷可见区间 [ubVisOff_, ubVisOff_ + ubVisLen_)，
        // 其中非对齐头部已预先搬到辅助区暂存，对齐主体直接从主区搬出
        if (ubVisLen_ != 0) {
            if (ubHeadLen_ != 0) {
                copyOutParams.blockLen = ubHeadLen_ * sizeof(T);
                DataCopyPad(output_[outAddr + ubVisOutIdx_], src, copyOutParams);
            }
            const uint32_t bodyLen = ubVisLen_ - ubHeadLen_;
            if (bodyLen != 0) {
                copyOutParams.blockLen = bodyLen * sizeof(T);
                DataCopyPad(output_[outAddr + ubVisOutIdx_ + ubHeadLen_], src[inStart + ubVisOff_ + ubHeadLen_],
                            copyOutParams);
            }
        }

        if (leftUbCopyLen_ != 0) {
            copyOutParams.blockLen = leftUbCopyLen_ * sizeof(T);
            DataCopyPad(output_[outAddr + leftOutGmIdx], src[inStart + leftUbStartIdx_], copyOutParams);
        }

        if (rightUbCopyLen_ != 0) {
            copyOutParams.blockLen = rightUbCopyLen_ * sizeof(T);
            DataCopyPad(output_[outAddr + rightOutGmIdx], src[inStart], copyOutParams);
        }

        if (leftUnalignLen != 0) {
            copyOutParams.blockLen = leftUnalignLen * sizeof(T);
            DataCopyPad(output_[outAddr + leftUnalignOutGmIdx], src, copyOutParams);
        }
    }

    __aicore__ inline void CopyOut(const LocalTensor<T>& src, uint32_t idx, const outIdxAndTimes* outIdxCnt,
                                   bool slotReuse)
    {
        // 遍历各前置轴候选输出位置的笛卡尔积(每轴 0~3 个候选)，偏移为各轴选中候选之和。
        // 轴数随 dimNum 变化，用进位法替代固定层数嵌套，使 dimNum 最大支持到 PAD_MAX_DIMS_NUM；
        // 某轴候选数为 0(该轴坐标被裁剪且无回绕副本)时整个 tile 无输出
        const uint8_t axisCnt = mDim - 1;
        bool hasEmptyAxis = false;
        for (uint8_t a = 0; a < axisCnt; ++a) {
            if (outIdxCnt[a].cnt == 0) {
                hasEmptyAxis = true;
                break;
            }
        }
        if (!hasEmptyAxis) {
            uint8_t sel[PAD_MAX_DIMS_NUM] = {0, 0, 0, 0, 0, 0, 0, 0};
            bool finished = false;
            while (!finished) {
                uint64_t offset = 0;
                for (uint8_t a = 0; a < axisCnt; ++a) {
                    offset += outIdxCnt[a].outGmIdx[sel[a]];
                }
                CopyOutOneLine(src, offset);

                int8_t carry = static_cast<int8_t>(axisCnt) - 1;
                while (carry >= 0) {
                    if (sel[carry] + 1 < outIdxCnt[carry].cnt) {
                        sel[carry]++;
                        break;
                    }
                    sel[carry] = 0;
                    carry--;
                }
                finished = (carry < 0);
            }
        }

        // 仅当当前buffer会在BUFFER_NUM次迭代后被MTE2复用时才置标志位，保证SetFlag/WaitFlag配对
        if (slotReuse) {
            if (idx & 1) {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            } else {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }
};
} // namespace PadV3
#endif
