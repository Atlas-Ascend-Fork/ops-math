/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GREATER_DAG_H
#define GREATER_DAG_H

#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

namespace GreaterOp {
using namespace AscendC;
using namespace Ops::Base;
constexpr int GREATER_CMP_MODE = 1;
constexpr int GREATER_SEL_MODE = 2;

template <typename T>
struct GreaterCompute {
    using InputX1 = Bind<Vec::CopyInBrc<T>, Placeholder::In0<T>>;
    using InputX2 = Bind<Vec::CopyInBrc<T>, Placeholder::In1<T>>;

    using CompareRes = Bind<Vec::Compare<uint8_t, T, GREATER_CMP_MODE>, InputX1, InputX2>;

    using ConstZero = MAKE_CONST(uint8_t, 0);
    using DupZero = Bind<Vec::Duplicate<uint8_t>, ConstZero>;
    using ConstOne = MAKE_CONST(uint8_t, 1);
    using DupOne = Bind<Vec::Duplicate<uint8_t>, ConstOne>;
    using SelectRes = Bind<Vec::Select<uint8_t, uint8_t, GREATER_SEL_MODE>, CompareRes, DupOne, DupZero>;

    using OpCopyOut = Bind<Vec::CopyOut<uint8_t>, Placeholder::Out0<uint8_t>, SelectRes>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

// fp8 解码节点：输入为框架按 uint8 搬入 UB 的原始字节，ReinterpretCast 为 fp8 视图后经硬件 vcvt 解码到 float
// fp8 类型为 ccec 内建、宿主编译器不可见，仅在 __CCE_AICORE__ 内引用
template <typename F8>
struct Fp8ToF32 : public Vec::ElemwiseUnaryOP<float, uint8_t> {
    __aicore__ inline Fp8ToF32(LocalTensor<float>& dst, const LocalTensor<uint8_t>& src, const uint32_t& count)
    {
        (void)dst;
        (void)src;
        (void)count;
#ifdef __CCE_AICORE__
        Cast<float, F8>(dst, src.template ReinterpretCast<F8>(), RoundMode::CAST_NONE, static_cast<int32_t>(count));
#endif
    }
};

// FP8 视图 DAG：x1/x2 按 uint8 位搬运，解码为 float 后走 Compare<float>。
// 与 GreaterCompute 同构（InputSize/CopyBrcSize/VecBrcSize = 2/2/0），BroadcastBaseTilingData 大小一致。
// host tiling 以 GreaterFp8ViewCompute<uint8_t> 占位实例化（1B 输入 -> 4B 中间量）。
template <typename F8>
struct GreaterFp8ViewCompute {
    using InputX1 = Bind<Vec::CopyInBrc<uint8_t>, Placeholder::In0<uint8_t>>;
    using InputX2 = Bind<Vec::CopyInBrc<uint8_t>, Placeholder::In1<uint8_t>>;
    using DecX1 = Bind<Fp8ToF32<F8>, InputX1>;
    using DecX2 = Bind<Fp8ToF32<F8>, InputX2>;
    using CompareRes = Bind<Vec::Compare<uint8_t, float, GREATER_CMP_MODE>, DecX1, DecX2>;
    using ConstZero = MAKE_CONST(uint8_t, 0);
    using DupZero = Bind<Vec::Duplicate<uint8_t>, ConstZero>;
    using ConstOne = MAKE_CONST(uint8_t, 1);
    using DupOne = Bind<Vec::Duplicate<uint8_t>, ConstOne>;
    using SelectRes = Bind<Vec::Select<uint8_t, uint8_t, GREATER_SEL_MODE>, CompareRes, DupOne, DupZero>;
    using OpCopyOut = Bind<Vec::CopyOut<uint8_t>, Placeholder::Out0<uint8_t>, SelectRes>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

} // namespace GreaterOp

#endif // GREATER_DAG_H
