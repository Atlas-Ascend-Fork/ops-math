/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file cos_dag.h
 * \brief
 */

#ifndef CANN_CUSTOM_OPS_COS_DAG_H
#define CANN_CUSTOM_OPS_COS_DAG_H

#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"
#ifdef __CCE_AICORE__
#ifdef __CCE_AICORE_SUPPORT_SIMT__
#include "simt_api/math_functions.h"
#include "simt_api/asc_simt.h"
#endif
#endif

namespace CosOp {
using namespace Ops::Base;
const int CAST_MODE_NONE = 0;
const int CAST_MODE_RINT = 1;
constexpr uint32_t THREAD_NUM = 1024;

#ifdef __CCE_AICORE__
#ifdef __CCE_AICORE_SUPPORT_SIMT__
using namespace AscendC;

template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void CosSimtCompute(__ubuf__ T* x, __ubuf__ T* y,
                                                                           const int64_t totalNum)
{
    for (int64_t i = threadIdx.x; i < totalNum; i += blockDim.x) {
        y[i] = cosf(x[i]);
    }
}

template <class T>
struct CosCustom : public Vec::ElemwiseUnaryOP<T, T> {
    __aicore__ inline CosCustom(LocalTensor<T>& dst, LocalTensor<T>& src, uint32_t count)
    {
        __ubuf__ T* srcAddr = (__ubuf__ T*)src.GetPhyAddr();
        __ubuf__ T* dstAddr = (__ubuf__ T*)dst.GetPhyAddr();
        asc_vf_call<CosSimtCompute<T>>(dim3(THREAD_NUM), srcAddr, dstAddr, count);
    }
};
#endif
#endif

template <typename U, typename T = float>
struct CosDAG {
    using OpCopyIn0 = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
    using OpCopyIn0Cast = Bind<Vec::Cast<T, U, CAST_MODE_NONE>, OpCopyIn0>;
#ifdef __CCE_AICORE_SUPPORT_SIMT__
    using OpResult1 = Bind<CosCustom<T>, OpCopyIn0Cast>;
#else
    using OpResult1 = Bind<Vec::Cos<T>, OpCopyIn0Cast>;
#endif
    using OpResultCast = Bind<Vec::Cast<U, T, CAST_MODE_RINT>, OpResult1>;
    using OpCopyOut = Bind<Vec::CopyOut<U>, Placeholder::Out0<U>, OpResultCast>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};
} // namespace CosOp
#endif // CANN_CUSTOM_OPS_COS_DAG_H
