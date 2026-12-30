/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file stateless_bernoulli.cpp
 * \brief StatelessBernoulli kernel 入口（tilingKey 分派三 MODE 实例化 StatelessBernoulliSimdImpl）
 */

#include "arch35/stateless_bernoulli_simd_impl.h"

using namespace StatelessBernoulli;

// 场景化 tilingKey：100=标量（交织），101=张量非广播（直接索引），102=张量广播（stride 寻址）。
// 注：TILING_KEY_IS 的预编译解析（kernel_info_infer）仅识别数字与宏，tilingKey 须以 #define 承载
#define STATELESS_BERNOULLI_SCALAR_KEY 100
#define STATELESS_BERNOULLI_TENSOR_DENSE_KEY 101
#define STATELESS_BERNOULLI_TENSOR_BCAST_KEY 102

// 场景化入口的分发型辅助：与 tilingKey 分支一一对应，保持每个 tilingKey 的
// kernel symbol 只编对应路径（kernel 内不做语义分支判断）；bool 输出以 int8 承载
template <typename Tp, typename To, typename MODE>
__aicore__ inline void RunBernoulli(GM_ADDR prob, GM_ADDR seed, GM_ADDR offset, GM_ADDR y,
                                    const StatelessBernoulliSimdTilingData* tilingData, TPipe* pipe)
{
    StatelessBernoulliSimdImpl<Tp, To, MODE> op;
    op.Init(prob, seed, offset, y, tilingData, pipe);
    op.Process(tilingData);
}

// prob dtype 三型分发：def 层 probDataType = {FLOAT16, FLOAT, BFLOAT16}
template <typename To, typename MODE>
__aicore__ inline void RunProbDispatch(GM_ADDR prob, GM_ADDR seed, GM_ADDR offset, GM_ADDR y,
                                       const StatelessBernoulliSimdTilingData* tilingData, TPipe* pipe)
{
    if constexpr (AscendC::IsSameType<DTYPE_PROB, float>::value) {
        RunBernoulli<float, To, MODE>(prob, seed, offset, y, tilingData, pipe);
    } else if constexpr (AscendC::IsSameType<DTYPE_PROB, half>::value) {
        RunBernoulli<half, To, MODE>(prob, seed, offset, y, tilingData, pipe);
    } else if constexpr (AscendC::IsSameType<DTYPE_PROB, bfloat16_t>::value) {
        RunBernoulli<bfloat16_t, To, MODE>(prob, seed, offset, y, tilingData, pipe);
    }
}

extern "C" __global__ __aicore__ void stateless_bernoulli(GM_ADDR shape, GM_ADDR prob, GM_ADDR seed, GM_ADDR offset,
                                                          GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(StatelessBernoulliSimdTilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;

    // bool 输出以 int8 承载（0/1 值域位级一致）
    using To = typename AscendC::Conditional<AscendC::IsSameType<DTYPE_Y, bool>::value, int8_t, DTYPE_Y>::type;
    if (TILING_KEY_IS(STATELESS_BERNOULLI_SCALAR_KEY)) {
        RunProbDispatch<To, BernoulliScalarMode>(prob, seed, offset, y, &tilingData, &pipe);
    } else if (TILING_KEY_IS(STATELESS_BERNOULLI_TENSOR_DENSE_KEY)) {
        RunProbDispatch<To, BernoulliTensorDenseMode>(prob, seed, offset, y, &tilingData, &pipe);
    } else if (TILING_KEY_IS(STATELESS_BERNOULLI_TENSOR_BCAST_KEY)) {
        RunProbDispatch<To, BernoulliTensorBcastMode>(prob, seed, offset, y, &tilingData, &pipe);
    }
}
