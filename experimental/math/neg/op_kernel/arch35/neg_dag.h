/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CUSTOM_OPS_NEG_DAG_H_
#define CANN_CUSTOM_OPS_NEG_DAG_H_
#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

namespace NsNeg {
using namespace Ops::Base;
#ifdef __CCE_AICORE__
template <typename T>
__simd_vf__ inline void NegVF(__ubuf__ T* xLocal, __ubuf__ T* yLocal, uint32_t count, uint16_t loopNum)
{
    constexpr uint32_t vecLen = AscendC::VECTOR_REG_WIDTH / sizeof(T);
    AscendC::Reg::RegTensor<T, AscendC::Reg::RegTraitNumOne> vregInput;
    AscendC::Reg::RegTensor<T, AscendC::Reg::RegTraitNumOne> vregOutput;
    for (uint16_t i = 0; i < loopNum; ++i) {
        auto mask = AscendC::Reg::UpdateMask<T, AscendC::Reg::RegTraitNumOne>(count);
        AscendC::Reg::LoadAlign(vregInput, xLocal + i * vecLen);
        AscendC::Reg::Neg(vregOutput, vregInput, mask);
        AscendC::Reg::StoreAlign(yLocal + i * vecLen, vregOutput, mask);
    }
}
#endif

template <typename T>
struct NegCustom : public Ops::Base::Vec::ElemwiseUnaryOP<T, T> {
    __aicore__ inline NegCustom(LocalTensor<T>& yLocal, LocalTensor<T>& xLocal, uint32_t count)
    {
#ifdef __CCE_AICORE__
        constexpr uint32_t vecLen = AscendC::VECTOR_REG_WIDTH / sizeof(T);
        const uint16_t loopNum = AscendC::CeilDivision(count, vecLen);
        asc_vf_call<NegVF<T>>(reinterpret_cast<__ubuf__ T*>(xLocal.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ T*>(yLocal.GetPhyAddr()), count, loopNum);
#endif
    }
};

template <typename T>
struct NegNoCast {
    using OpCopyIn0 = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;
    using Neg0 = Bind<NegCustom<T>, OpCopyIn0>;
    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, Neg0>;
    using Outputs = Elems<OpCopyOut>;
    using OpDag = DAGSch<Outputs>;
};

template <typename T>
struct NegNeedCast {
    using OpCopyIn0 = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;
    using Cast0 = Bind<Vec::Cast<float, T, 0>, OpCopyIn0>;
    using Neg0 = Bind<NegCustom<float>, Cast0>;
    using Cast1 = Bind<Vec::Cast<T, float, 1>, Neg0>;
    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, Cast1>;
    using Outputs = Elems<OpCopyOut>;
    using OpDag = DAGSch<Outputs>;
};
} // namespace NsNeg
#endif // CANN_CUSTOM_OPS_NEG_DAG_H
