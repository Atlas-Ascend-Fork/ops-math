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
 * \file reduce_any_dag.h
 * \brief reduce any dag
 */

#ifndef REDUCE_ANY_DAG_H
#define REDUCE_ANY_DAG_H

#include <type_traits>
#include "atvoss/util/elems.h"
#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"
#include "atvoss/reduce/reduce_operator.h"
#ifdef __CCE_AICORE__
#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "op_kernel/math_util.h"
#endif

namespace NsReduceAny {
using namespace Ops::Base;
using OutDtype = uint8_t;

template <typename T, typename R>
struct CastB32Any : public Vec::ElemwiseUnaryOP<T, R> {
#ifdef __CCE_AICORE__
    template <uint32_t Lanes>
    static __simd_vf__ inline void CastB32AnyVF(__ubuf__ T* dstAddr, __ubuf__ R* srcAddr, uint32_t count,
                                                uint16_t loopTimes)
    {
        uint32_t inSize = count;
        uint32_t outSize = count;
        Reg::RegTensor<R> srcReg;
        Reg::RegTensor<T> dstReg;
        Reg::MaskReg cmpMask;
        Reg::MaskReg inMask;
        Reg::MaskReg outMask;
        for (uint16_t j = 0; j < loopTimes; j++) {
            inMask = Reg::UpdateMask<R>(inSize);
            outMask = Reg::UpdateMask<T>(outSize);
            Reg::LoadAlign<R, Reg::PostLiteral::POST_MODE_UPDATE>(srcReg, srcAddr, Lanes);
            Reg::Compares<R, CMPMODE::NE>(cmpMask, srcReg, 0.0f, inMask);
            Reg::Duplicate(dstReg, 0);
            Reg::Duplicate(dstReg, 1, cmpMask);
            Reg::StoreAlign<T, Reg::PostLiteral::POST_MODE_UPDATE>(dstAddr, dstReg, Lanes, outMask);
        }
    }
#endif

    __aicore__ inline CastB32Any(const LocalTensor<T>& dst, const LocalTensor<R>& src, const uint32_t& count)
    {
#ifdef __CCE_AICORE__
        constexpr uint32_t vectorLength = Ops::Base::GetVRegSize();
        constexpr uint32_t vlB32 = vectorLength / sizeof(T);
        uint16_t loopTimes = CeilDiv(count, vlB32);
        auto srcAddr = (__ubuf__ R*)src.GetPhyAddr();
        auto dstAddr = (__ubuf__ T*)dst.GetPhyAddr();
        asc_vf_call<CastB32AnyVF<vlB32>>(dstAddr, srcAddr, count, loopTimes);
#endif
    }
};

template <typename T, typename PromoteT>
struct ReduceAnyDagB32 {
    using OpCopyIn0 = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;
    using FloatInput = std::conditional_t<sizeof(T) == sizeof(float), OpCopyIn0,
                                          Bind<Vec::Cast<float, T, 0>, OpCopyIn0>>;
    using Cast0 = Bind<CastB32Any<PromoteT, float>, FloatInput>;
    using ReduceOp0 = Bind<Vec::ReduceAnyOp<PromoteT>, Cast0>;
    using Cast1 = Bind<Vec::Cast<OutDtype, PromoteT, 0>, ReduceOp0>;
    using OpCopyOut = Bind<Vec::CopyOut<OutDtype>, Placeholder::Out0<OutDtype>, Cast1>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

template <typename T, typename PromoteT>
struct ReduceAnyDag {
    using OpCopyIn0 = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;
    using Cast0 = Bind<Vec::Cast<PromoteT, T, 0>, OpCopyIn0>;
    using ReduceOp0 = Bind<Vec::ReduceAnyOp<PromoteT>, Cast0>;
    using Cast1 = Bind<Vec::Cast<T, PromoteT, 1>, ReduceOp0>;
    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, Cast1>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};
} // namespace NsReduceAny

#endif
