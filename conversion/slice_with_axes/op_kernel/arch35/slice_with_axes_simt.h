/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SLICE_WITH_AXES_SIMT_H
#define SLICE_WITH_AXES_SIMT_H

#include <type_traits>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/common_functions.h"
#include "simt_api/asc_simt.h"
#include "slice_with_axes_tiling_data.h"

namespace NsSliceWithAxes {

template <typename T>
__simt_vf__ __aicore__ __launch_bounds__(SIMT_THREADS) inline void GatherSlice(__gm__ const T* x, __gm__ T* y,
                                                                               uint32_t totalCount, uint32_t rank,
                                                                               uint32_t baseOffset,
                                                                               __ubuf__ const uint32_t* params)
{
    for (uint32_t index = blockIdx.x * blockDim.x + threadIdx.x; index < totalCount; index += gridDim.x * blockDim.x) {
        uint32_t remaining = index;
        uint32_t inputOffset = baseOffset;
        for (uint32_t dim = rank - 1; dim > 0; --dim) {
            const uint32_t quotient = AscendC::Simt::UintDiv<uint32_t>(remaining, params[2 * MAX_AXIS_COUNT + dim],
                                                                       params[3 * MAX_AXIS_COUNT + dim]);
            const uint32_t coordinate = remaining - quotient * params[dim];
            inputOffset += coordinate * params[MAX_AXIS_COUNT + dim];
            remaining = quotient;
        }
        inputOffset += remaining * params[MAX_AXIS_COUNT];
        y[index] = x[inputOffset];
    }
}

template <typename T>
__aicore__ inline void ProcessSimtSlice(GM_ADDR x, GM_ADDR y, const SliceWithAxesTilingData* td)
{
    // Copy raw words so floating-point payloads, including NaNs, remain bit-identical.
    using Word = std::conditional_t<
        sizeof(T) == 1, uint8_t,
        std::conditional_t<sizeof(T) == 2, uint16_t, std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>>>;
    AscendC::LocalMemAllocator<AscendC::Hardware::UB> allocator;
    auto local = allocator.Alloc<uint32_t>(SIMT_PARAM_COUNT);
    __ubuf__ uint32_t* params = (__ubuf__ uint32_t*)local.GetPhyAddr();
    uint32_t stride = 1;
    uint32_t baseOffset = 0;
    for (int32_t dim = static_cast<int32_t>(td->rank) - 1; dim >= 0; --dim) {
        params[dim] = static_cast<uint32_t>(td->outShape[dim]);
        params[MAX_AXIS_COUNT + dim] = stride;
        uint32_t magic = 0;
        uint32_t shift = 0;
        AscendC::GetUintDivMagicAndShift<uint32_t>(magic, shift, params[dim]);
        params[2 * MAX_AXIS_COUNT + dim] = magic;
        params[3 * MAX_AXIS_COUNT + dim] = shift;
        baseOffset += static_cast<uint32_t>(td->fullOffsets[dim]) * stride;
        stride *= static_cast<uint32_t>(td->inShape[dim]);
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::UB>();
    asc_vf_call<GatherSlice<Word>>(dim3(SIMT_THREADS), (__gm__ const Word*)x, (__gm__ Word*)y,
                                   static_cast<uint32_t>(td->totalCount), static_cast<uint32_t>(td->rank), baseOffset,
                                   (__ubuf__ const uint32_t*)params);
}
} // namespace NsSliceWithAxes
#endif // SLICE_WITH_AXES_SIMT_H
