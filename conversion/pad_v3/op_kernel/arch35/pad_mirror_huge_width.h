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
 * \file pad_cut_last.h
 * \brief pad cut last dim kernel
 */

#ifndef PAD_MIRROR_HUGE_WIDTH_H_
#define PAD_MIRROR_HUGE_WIDTH_H_

#include "kernel_operator.h"
#include "pad_common.h"
#include "pad_v3_struct.h"

namespace PadV3 {
using namespace AscendC;

template <typename T, int32_t KEY>
class KernelPadMirrorWithHugeWidth {
private:
    uint32_t inStart;
    uint32_t outLeftStart;
    uint32_t outRightStart;

    static constexpr uint32_t CONST2 = 2;
    static constexpr uint32_t CONST3 = 3;
    static constexpr int32_t SYMMETRIC_CUT_LAST_DIM_BRANCH = 32010;
    static constexpr uint32_t BLK_ELEMS = UB_BLOCK / sizeof(T);
    // 尾轴(切分轴)候选输出位置的专用槽位: 前置轴按轴号占用 0..mDim-2 槽，尾轴固定占末槽，
    // 二者不重叠，因此 dimNum 最大可支持到 PAD_MAX_DIMS_NUM(8)
    static constexpr uint32_t UB_IDX_SLOT = PAD_MAX_DIMS_NUM - 1;

    struct outIdxAndTimes {
        uint64_t outIdx[CONST3]{0};
        uint8_t cnt = 1;
    };

    GlobalTensor<T> input_;
    GlobalTensor<T> output_;

    TBuf<TPosition::VECCALC> inQueue_;
    TPipe* pipe_ = nullptr;

    uint32_t blockIdx_;

    const PadACTilingData* tilingData_ = nullptr;

    uint64_t inIndex_[PAD_MAX_DIMS_NUM] = {0, 0, 0, 0, 0, 0, 0, 0};

    uint32_t leftUbCopyLen_{0};
    uint32_t rightUbCopyLen_{0};

    uint32_t leftUbStartIdx_{0};
    uint32_t rightUbStartIdx_{0};

    uint64_t outGmLeftIndex_{0};
    uint64_t outGmRightIndex_{0};

    uint8_t mUbAxis{0};
    uint64_t mUbFactor{0};

    uint64_t factorOfmUbAxis{0};
    uint64_t mDataLen{0};

    uint64_t mOutAddr{0};
    uint8_t mDim{0};

    DataCopyExtParams copyOutParams;

    using RangeType = std::conditional_t<sizeof(T) <= sizeof(int16_t), int16_t, int32_t>;
    using IdxType = std::conditional_t<sizeof(T) <= sizeof(int16_t), uint16_t, uint32_t>;
    using CastType = std::conditional_t<sizeof(T) == 1,
                                        std::conditional_t<std::is_same_v<T, uint8_t>, uint16_t, int16_t>, T>;

    uint8_t mode{0};

    // 尾轴右 pad，可为负(右裁剪)；originRightStartIndex 为第一个产生右镜像输出的输入下标
    int64_t originRightPad{0};
    int64_t originRightStartIndex{0};
    // 尾轴 tile 内"恒等拷出"的可见区间(负 pad 裁剪后仍在输出内的部分):
    // 输出坐标起点 ubVisOutIdx_，UB 内元素偏移 ubVisOff_，长度 ubVisLen_，
    // 其中 ubHeadLen_ 为起点非 32B 对齐、需先经向量搬到暂存区的头部长度
    uint64_t ubVisOutIdx_{0};
    uint32_t ubVisOff_{0};
    uint32_t ubVisLen_{0};
    uint32_t ubHeadLen_{0};

public:
    __aicore__ inline KernelPadMirrorWithHugeWidth(TPipe* pipe, const PadACTilingData* tilingData)
    {
        pipe_ = pipe;
        tilingData_ = tilingData;

        copyOutParams.blockCount = 1;
        copyOutParams.srcStride = 0;
        copyOutParams.dstStride = 0;

        mode = (KEY == SYMMETRIC_CUT_LAST_DIM_BRANCH);

        inStart = 0;
        outLeftStart = tilingData_->outTileSize / sizeof(T);
        outRightStart = CONST2 * tilingData_->outTileSize / sizeof(T);
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR paddings, GM_ADDR y)
    {
        blockIdx_ = GetBlockIdx();

        input_.SetGlobalBuffer((__gm__ T*)x);
        output_.SetGlobalBuffer((__gm__ T*)y);

        pipe_->InitBuffer(inQueue_, BUFFER_NUM * CONST3 * tilingData_->outTileSize);

        mUbFactor = tilingData_->ubFactor;
        mDim = tilingData_->dimNum;
        mUbAxis = tilingData_->ubAxis;
    }

    __aicore__ inline void Process()
    {
        uint32_t startIdx = blockIdx_ * tilingData_->ubPerCount;
        if (startIdx >= tilingData_->ubTotalCount) {
            return;
        }

        uint32_t endIdx = (blockIdx_ + 1L) * tilingData_->ubPerCount;
        endIdx = (endIdx < tilingData_->ubTotalCount ? endIdx : tilingData_->ubTotalCount);

        factorOfmUbAxis = CeilDiv(tilingData_->inShape[mUbAxis], mUbFactor);

        // rightPad 不在 tilingData 中，由 outShape - leftPad - inShape 反推；
        // 全程按有符号运算，负 pad(裁剪)时不会被无符号回绕当成巨值
        const int64_t inShapeUb = static_cast<int64_t>(tilingData_->inShape[mUbAxis]);
        const int64_t leftPadUb = tilingData_->leftPad[mUbAxis];
        originRightPad = static_cast<int64_t>(tilingData_->outShape[mUbAxis]) - leftPadUb - inShapeUb;
        originRightStartIndex = inShapeUb - originRightPad - static_cast<int64_t>(!mode);
        // 尾轴"恒等拷出"的可见输入区间 [visBegin, visEnd): 左裁剪抬高下界，右裁剪降低上界
        const int64_t visBegin = (leftPadUb < 0) ? -leftPadUb : 0;
        const int64_t visEnd = (originRightPad < 0) ? (inShapeUb + originRightPad) : inShapeUb;

        for (uint32_t idx = startIdx; idx < endIdx; idx++) {
            uint32_t curIdx = idx;
            uint64_t inAddr = 0;

            for (int32_t i = mUbAxis; i >= 0; i--) {
                uint64_t factor = tilingData_->inShape[i];
                if (i == mUbAxis)
                    factor = factorOfmUbAxis;

                inIndex_[i] = (i == mUbAxis ? curIdx % factor * mUbFactor : curIdx % factor);

                curIdx = curIdx / factor;

                inAddr += inIndex_[i] * tilingData_->inStride[i];
            }

            mDataLen = (inIndex_[mUbAxis] + mUbFactor <= tilingData_->inShape[mUbAxis] ?
                            mUbFactor :
                            tilingData_->inShape[mUbAxis] - inIndex_[mUbAxis]);

            CalcUbAxisVisRange(visBegin, visEnd, leftPadUb);

            ProcessOneStep(idx - startIdx, inAddr, idx + BUFFER_NUM < endIdx);
        }
    }

    // 计算尾轴当前 tile 内"恒等拷出"的可见区间: UB 内起始偏移/长度、对应输出起始坐标，
    // 以及起点未 32B 对齐时需先经向量搬到暂存区的头部长度(MTE3 要求 UB 源地址 32B 对齐)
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
        LocalTensor<T> src = srcLocal[(idx & 1) * 3 * tilingData_->outTileSize / sizeof(T)];

        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        copyInParams.blockLen = mDataLen * sizeof(T);

        if (idx > 1) {
            if (idx & 1)
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            else
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
#if defined(__DAV_920R1__)
        DataCopyPad(src[inStart], input_[inAddr], copyInParams, padParams, true);
#else
        DataCopyPad(src[inStart], input_[inAddr], copyInParams, padParams);
#endif

        // 前置轴按轴号占 0..mDim-2 槽、尾轴占 UB_IDX_SLOT 槽，槽位互不重叠，故支持到 PAD_MAX_DIMS_NUM 维
        outIdxAndTimes outIdxCnt[PAD_MAX_DIMS_NUM];

        const int64_t leftPadUb = tilingData_->leftPad[mUbAxis];
        const int64_t inIdxUb = static_cast<int64_t>(inIndex_[mUbAxis]);
        const int64_t inShapeUb = static_cast<int64_t>(tilingData_->inShape[mUbAxis]);
        const int64_t dataLen = static_cast<int64_t>(mDataLen);
        const int64_t modeI = static_cast<int64_t>(mode);
        const int64_t notModeI = static_cast<int64_t>(!mode);

        // 尾轴左镜像区: 仅 leftPad > 0 时存在(leftPad <= 0 为左裁剪，输出侧没有左镜像区)
        if (leftPadUb <= 0 || inIdxUb > leftPadUb - modeI) {
            leftUbCopyLen_ = 0;
            leftUbStartIdx_ = 0;
        } else {
            leftUbStartIdx_ = static_cast<uint32_t>(!mode && inIdxUb == 0);
            const int64_t leftSegLen = leftPadUb - modeI - inIdxUb + 1;
            leftUbCopyLen_ = static_cast<uint32_t>(((dataLen < leftSegLen) ? dataLen : leftSegLen) -
                                                   static_cast<int64_t>(leftUbStartIdx_));
            outIdxCnt[UB_IDX_SLOT].outIdx[1] = static_cast<uint64_t>(
                leftPadUb - modeI -
                (inIdxUb + static_cast<int64_t>(leftUbStartIdx_) + static_cast<int64_t>(leftUbCopyLen_) - 1));
        }

        // 尾轴右镜像区: 仅 rightPad > 0 时存在(rightPad <= 0 为右裁剪，输出侧没有右镜像区)
        if (originRightPad <= 0 || inIdxUb + dataLen <= originRightStartIndex) {
            rightUbCopyLen_ = 0;
            rightUbStartIdx_ = 0;
        } else {
            rightUbStartIdx_ = (originRightStartIndex <= inIdxUb) ?
                                   0 :
                                   static_cast<uint32_t>(originRightStartIndex - inIdxUb);
            const int64_t skipLastElem = (!mode && inIdxUb + dataLen == inShapeUb) ? 1 : 0;
            rightUbCopyLen_ = static_cast<uint32_t>(dataLen - skipLastElem - static_cast<int64_t>(rightUbStartIdx_));
            outIdxCnt[UB_IDX_SLOT].outIdx[CONST2] = static_cast<uint64_t>(
                CONST2 * (inShapeUb - notModeI) + leftPadUb - modeI -
                (inIdxUb + static_cast<int64_t>(rightUbStartIdx_) + static_cast<int64_t>(rightUbCopyLen_) - 1));
        }

        for (uint8_t i = 0; i < mDim - 1; ++i) {
            CalcAxisOutIdx(i, outIdxCnt[i]);
        }

        PadOneLine(src, idx);

        CopyOut(src, idx, outIdxCnt, slotReuse);
    }

    // 计算单根前置轴的候选输出偏移(已乘 outStride)，最多 3 个: 恒等位置、左镜像位置、右镜像位置。
    // 负 pad(裁剪)时恒等位置可能落到输出之外，必须按可见性过滤，否则会写出非法 GM 地址；
    // 镜像位置只在对应侧 pad > 0 时存在，此时恒落在 [0, outShape) 内(host 已保证 inShape + pad >= 0)
    __aicore__ inline void CalcAxisOutIdx(uint8_t axis, outIdxAndTimes& slot)
    {
        const int64_t inIdx = static_cast<int64_t>(inIndex_[axis]);
        const int64_t lp = tilingData_->leftPad[axis];
        const int64_t inShapeI = static_cast<int64_t>(tilingData_->inShape[axis]);
        const int64_t outShapeI = static_cast<int64_t>(tilingData_->outShape[axis]);
        const int64_t rp = outShapeI - lp - inShapeI;
        const uint64_t stride = tilingData_->outStride[axis];
        const int64_t modeI = static_cast<int64_t>(mode);
        const int64_t notModeI = static_cast<int64_t>(!mode);
        slot.cnt = 0;

        const int64_t idOut = inIdx + lp;
        if (idOut >= 0 && idOut < outShapeI) {
            slot.outIdx[slot.cnt++] = static_cast<uint64_t>(idOut) * stride;
        }
        if (lp > 0 && inIdx >= notModeI && inIdx <= lp - modeI) {
            slot.outIdx[slot.cnt++] = static_cast<uint64_t>(lp - modeI - inIdx) * stride;
        }
        if (rp > 0 && inIdx >= inShapeI - rp - notModeI && inIdx < inShapeI - notModeI) {
            slot.outIdx[slot.cnt++] = static_cast<uint64_t>(CONST2 * (inShapeI - notModeI) + lp - modeI - inIdx) *
                                      stride;
        }
    }

    __aicore__ inline void PadOneLine(LocalTensor<T> src, uint32_t idx)
    {
        if (leftUbCopyLen_ == 0 && rightUbCopyLen_ == 0 && ubHeadLen_ == 0) {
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

            PadBothSide<AscendC::Reg::RegTraitNumOne>(src);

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
    // 故把非对齐头部(< BLK_ELEMS 个元素)用向量非对齐读写搬到左镜像区暂存，再由 MTE3 从暂存区搬出。
    // 头部仅在 leftPad < 0 时存在，此时左镜像区必然空闲(leftUbCopyLen_ == 0)，两者不会冲突
    __aicore__ inline void StageVisHead(LocalTensor<T> src)
    {
        if (ubHeadLen_ == 0) {
            return;
        }
        __ubuf__ T* slotAddr = (__ubuf__ T*)src.GetPhyAddr();
        __ubuf__ T* headSrcAddr = slotAddr + inStart + ubVisOff_;
        __ubuf__ T* stageAddr = slotAddr + outLeftStart;
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<T> vReg;
            AscendC::Reg::UnalignRegForLoad uReg;
            AscendC::Reg::UnalignRegForStore uReg1;

            AscendC::Reg::LoadUnAlignPre(uReg, headSrcAddr);
            AscendC::Reg::LoadUnAlign(vReg, uReg, headSrcAddr);
            AscendC::Reg::StoreUnAlign(stageAddr, vReg, uReg1, ubHeadLen_);
            AscendC::Reg::StoreUnAlignPost(stageAddr, uReg1, 0);
        }
    }

    template <const AscendC::Reg::RegTrait& Trait>
    __aicore__ inline void PadBothSide(LocalTensor<T> dst)
    {
        __ubuf__ T* dstAddr = (__ubuf__ T*)dst.GetPhyAddr();

        const uint16_t needPadleftVF = (leftUbCopyLen_ != 0);
        const uint16_t needPadRightVF = (rightUbCopyLen_ != 0);

        uint32_t leftUbCopyLenVF = (uint32_t)leftUbCopyLen_;
        uint32_t rightUbCopyLenVF = (uint32_t)rightUbCopyLen_;

        uint32_t leftUbCopyLenVFB8 = 2 * leftUbCopyLen_;
        uint32_t rightUbCopyLenVFB8 = 2 * rightUbCopyLen_;

        constexpr uint16_t oneRepeatSize = AscendC::GetVecLen() / sizeof(CastType);

        uint16_t repeatLeftTimes = CeilDivision(leftUbCopyLen_, oneRepeatSize);
        uint16_t repeatRightTimes = CeilDivision(rightUbCopyLen_, oneRepeatSize);

        uint16_t rangeStart = GetVecLen() / sizeof(RangeType) - 1;

        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<RangeType> idxReg;
            AscendC::Reg::RegTensor<T> dataReg;
            AscendC::Reg::MaskReg maskReg;

            AscendC::Reg::RegTensor<T> dataB16ToB8Reg;
            AscendC::Reg::MaskReg maskRegLowHalf = AscendC::Reg::CreateMask<T, AscendC::Reg::MaskPattern::H>();

            __ubuf__ T* srcAddr = dstAddr + inStart;
            for (uint16_t j = 0; j < needPadleftVF; j++) {
                __ubuf__ T* ubLeftAddr = dstAddr + outLeftStart;
                uint16_t leftIdxStart = leftUbStartIdx_ + leftUbCopyLen_ - 1;
                for (uint16_t k = 0; k < repeatLeftTimes; k++) {
                    maskReg = AscendC::Reg::UpdateMask<CastType>(leftUbCopyLenVF);
                    Reg::Arange<RangeType, AscendC::Reg::IndexOrder::DECREASE_ORDER>(
                        idxReg, (RangeType)(leftIdxStart - rangeStart - k * oneRepeatSize));
                    Reg::Gather((Reg::RegTensor<CastType>&)dataReg, srcAddr, (Reg::RegTensor<IdxType>&)idxReg, maskReg);
                    if constexpr (sizeof(T) != 1) {
                        Reg::StoreAlign(ubLeftAddr + k * oneRepeatSize, dataReg, maskReg);
                    } else {
                        maskRegLowHalf = AscendC::Reg::UpdateMask<T>(leftUbCopyLenVFB8);
                        Reg::Pack(dataB16ToB8Reg, (Reg::RegTensor<CastType>&)dataReg);
                        Reg::StoreAlign(ubLeftAddr + k * oneRepeatSize, dataB16ToB8Reg, maskRegLowHalf);
                    }
                }
            }

            for (uint16_t j = 0; j < needPadRightVF; j++) {
                __ubuf__ T* ubRightAddr = dstAddr + outRightStart;
                uint16_t rightIdxStart = rightUbStartIdx_ + rightUbCopyLen_ - 1;
                for (uint16_t k = 0; k < repeatRightTimes; k++) {
                    maskReg = AscendC::Reg::UpdateMask<CastType>(rightUbCopyLenVF);
                    Reg::Arange<RangeType, AscendC::Reg::IndexOrder::DECREASE_ORDER>(
                        idxReg, (RangeType)(rightIdxStart - rangeStart - k * oneRepeatSize));
                    Reg::Gather((Reg::RegTensor<CastType>&)dataReg, srcAddr, (Reg::RegTensor<IdxType>&)idxReg, maskReg);
                    if constexpr (sizeof(T) != 1) {
                        Reg::StoreAlign(ubRightAddr + k * oneRepeatSize, dataReg, maskReg);
                    } else {
                        maskRegLowHalf = AscendC::Reg::UpdateMask<T>(rightUbCopyLenVFB8);
                        Reg::Pack(dataB16ToB8Reg, (Reg::RegTensor<CastType>&)dataReg);
                        Reg::StoreAlign(ubRightAddr + k * oneRepeatSize, dataB16ToB8Reg, maskRegLowHalf);
                    }
                }
            }
        }
    }

    __aicore__ inline void CopyOutOneLine(const LocalTensor<T>& src, uint64_t outAddr, const outIdxAndTimes* outIdxCnt)
    {
        // 恒等拷出: 负 pad(裁剪)时只拷可见区间 [ubVisOff_, ubVisOff_ + ubVisLen_)，
        // 其中非对齐头部已预先搬到左镜像区暂存(此时左镜像区必然空闲)，对齐主体直接从主区搬出
        if (ubVisLen_ != 0) {
            if (ubHeadLen_ != 0) {
                copyOutParams.blockLen = ubHeadLen_ * sizeof(T);
                DataCopyPad(output_[outAddr + ubVisOutIdx_], src[outLeftStart], copyOutParams);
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
            DataCopyPad(output_[outAddr + outIdxCnt[UB_IDX_SLOT].outIdx[1]], src[outLeftStart], copyOutParams);
        }

        if (rightUbCopyLen_ != 0) {
            copyOutParams.blockLen = rightUbCopyLen_ * sizeof(T);
            DataCopyPad(output_[outAddr + outIdxCnt[UB_IDX_SLOT].outIdx[CONST2]], src[outRightStart], copyOutParams);
        }
    }

    __aicore__ inline void CopyOut(const LocalTensor<T>& src, uint32_t idx, const outIdxAndTimes* outIdxCnt,
                                   bool slotReuse)
    {
        // 遍历各前置轴候选输出位置的笛卡尔积(每轴 0~3 个候选)，偏移为各轴选中候选之和。
        // 轴数随 dimNum 变化，用进位法替代固定层数嵌套，使 dimNum 最大支持到 PAD_MAX_DIMS_NUM；
        // 某轴候选数为 0(该轴坐标被裁剪且无镜像副本)时整个 tile 无输出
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
                    offset += outIdxCnt[a].outIdx[sel[a]];
                }
                CopyOutOneLine(src, offset, outIdxCnt);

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
