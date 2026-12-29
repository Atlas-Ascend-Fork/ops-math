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
 * \file top_k_v2_apt.cpp
 * \brief top k v2 impl
 */

#ifndef TOP_K_V2_APT_H
#define TOP_K_V2_APT_H

#include <type_traits>
#include <utility>

#ifdef __CCE_AICORE_SUPPORT_SIMT__
#include "arch35/radix_sort_top_k.h"
#endif
#include "arch35/radix_topk_constant.h"
#include "arch35/top_k_merge_sort.h"
#include "arch35/top_k_merge_sort_more_core.h"
#include "arch35/top_k_merge_sort_intra_core.h"
#include "arch35/radix_sort_top_k_single_block.h"
#ifdef __CCE_AICORE_SUPPORT_SIMT__
#include "arch35/radix_sort_top_k_single_core.h"
#endif
#include "arch35/radix_sort_top_k_inter_core_template_optimization.h"
#ifdef __CCE_AICORE_SUPPORT_SIMT__
#include "arch35/sort_and_top_k_more_core.h"
#include "arch35/top_k_non_last_small_non_transpose.h"
#include "arch35/top_k_small_axis_insertion.h"
#include "arch35/top_k_small_axis_two_stage.h"
#include "arch35/top_k_small_k_simt_gm_select.h"
#if (__NPU_ARCH__ != 5162) && (__NPU_ARCH__ != 5102)
#include "arch35/top_k_deep_select_filter_by_block.h"
#include "arch35/top_k_deep_select_multi_core.h"
#include "arch35/top_k_deep_select_paged_radix.h"
#endif
#endif

using namespace AscendC;
#ifdef __CCE_AICORE_SUPPORT_SIMT__
using namespace SortAndTopK;
#endif

#define TOPK_COMMON_TILING_KEY_INT64 1004
#define TOPK_COMMON_TILING_KEY_INT32 1003
#define TOPK_COMMON_TILING_KEY_INT16 1002
#define TOPK_COMMON_TILING_KEY_INT8 1001
#define TOPK_COMMON_TILING_KEY_UINT64 2004
#define TOPK_COMMON_TILING_KEY_UINT32 2003
#define TOPK_COMMON_TILING_KEY_UINT16 2002
#define TOPK_COMMON_TILING_KEY_UINT8 2001
#define TOPK_COMMON_TILING_KEY_FLOAT 3003
#define TOPK_COMMON_TILING_KEY_FLOAT16 3002
#define TOPK_COMMON_TILING_KEY_BF16 4002
#define TOPK_MERGE_SORT_TILING_KEY_FLOAT 13003
#define TOPK_MERGE_SORT_TILING_KEY_FLOAT16 13002
#define TOPK_MERGE_SORT_TILING_KEY_BF16 14002
#define TOPK_MERGE_SORT_MORE_CORE_TILING_KEY_FLOAT 23003
#define TOPK_MERGE_SORT_INTRA_CORE_TILING_KEY_FLOAT 33003
#define TOPK_BITONIC_TILING_KEY_INT64 51004
#define TOPK_BITONIC_TILING_KEY_INT32 51003
#define TOPK_BITONIC_TILING_KEY_INT16 51002
#define TOPK_BITONIC_TILING_KEY_INT8 51001
#define TOPK_BITONIC_TILING_KEY_UINT64 52004
#define TOPK_BITONIC_TILING_KEY_UINT32 52003
#define TOPK_BITONIC_TILING_KEY_UINT16 52002
#define TOPK_BITONIC_TILING_KEY_UINT8 52001
#define TOPK_BITONIC_TILING_KEY_FLOAT 53003
#define TOPK_BITONIC_TILING_KEY_FLOAT16 53002
#define TOPK_BITONIC_TILING_KEY_BF16 54002
#define TOPK_BITONIC_MERGE_SORT_TILING_KEY_FLOAT 63003
#define TOPK_BITONIC_MERGE_SORT_TILING_KEY_FLOAT16 63002
#define TOPK_BITONIC_MERGE_SORT_TILING_KEY_BF16 64002
#define TOPK_DEEP_SELECT_TILING_KEY 70000

const uint32_t SINGLE_CORE_MODE = 1;
const uint32_t SINGLE_BLOCK_MODE = 3;
const uint32_t MULT_CORE_OPTIM_MODE = 4;
const uint32_t SORT_AND_TOP_K_MODE = 5;
const uint32_t NON_LAST_SMALL_AXIS_MODE = 8;
const uint32_t NON_LAST_SMALL_AXIS_MERGE_SORT = 1;
const uint32_t SMALL_AXIS_INSERTION_MODE = 9;
const uint32_t SMALL_AXIS_TWO_STAGE_MODE = 10;

#ifdef __CCE_AICORE_SUPPORT_SIMT__
template <typename T, typename T_INDEX_TO>
__aicore__ inline void TopKSmallAxisInsertionOpObject(GM_ADDR x, GM_ADDR values, GM_ADDR indices, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    bool isLargest = (tilingData.isLargest > 0) ? true : false;
    TPipe pipe;
    if (isLargest) {
        if constexpr (std::is_same_v<bfloat16_t, T>) {
            TopKSmallAxisInsertion<T, float, T_INDEX_TO, true> op;
            op.Init(x, values, indices, &tilingData, &pipe);
            op.Process();
        } else {
            TopKSmallAxisInsertion<T, T, T_INDEX_TO, true> op;
            op.Init(x, values, indices, &tilingData, &pipe);
            op.Process();
        }
    } else {
        if constexpr (std::is_same_v<bfloat16_t, T>) {
            TopKSmallAxisInsertion<T, float, T_INDEX_TO, false> op;
            op.Init(x, values, indices, &tilingData, &pipe);
            op.Process();
        } else {
            TopKSmallAxisInsertion<T, T, T_INDEX_TO, false> op;
            op.Init(x, values, indices, &tilingData, &pipe);
            op.Process();
        }
    }
}

template <typename T, typename UNSINGED_TYPE, int32_t NUM_PASS, typename T_INDEX, typename T_INDEX_TO,
          bool IS_BITONIC_SORT>
__aicore__ inline void RadixSortTopKOpObject(GM_ADDR x, GM_ADDR k, GM_ADDR values, GM_ADDR indices,
                                             GM_ADDR globalWorkGm, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    bool isLargest = (tilingData.isLargest > 0) ? true : false;
    bool isSort = (tilingData.isSort > 0) ? true : false;
    if (isLargest) {
        if (isSort) {
            RadixSortTopK<T, UNSINGED_TYPE, NUM_PASS, true, true, T_INDEX, T_INDEX_TO, IS_BITONIC_SORT> radixSortTopK;
            radixSortTopK.Init(x, k, values, indices, globalWorkGm, &tilingData);
            radixSortTopK.ProcessTopK();
        } else {
            RadixSortTopK<T, UNSINGED_TYPE, NUM_PASS, true, false, T_INDEX, T_INDEX_TO, IS_BITONIC_SORT> radixSortTopK;
            radixSortTopK.Init(x, k, values, indices, globalWorkGm, &tilingData);
            radixSortTopK.ProcessTopK();
        }
    } else {
        if (isSort) {
            RadixSortTopK<T, UNSINGED_TYPE, NUM_PASS, false, true, T_INDEX, T_INDEX_TO, IS_BITONIC_SORT> radixSortTopK;
            radixSortTopK.Init(x, k, values, indices, globalWorkGm, &tilingData);
            radixSortTopK.ProcessTopK();
        } else {
            RadixSortTopK<T, UNSINGED_TYPE, NUM_PASS, false, false, T_INDEX, T_INDEX_TO, IS_BITONIC_SORT> radixSortTopK;
            radixSortTopK.Init(x, k, values, indices, globalWorkGm, &tilingData);
            radixSortTopK.ProcessTopK();
        }
    }
}

template <typename T, typename UNSINGED_TYPE, int32_t NUM_PASS, typename T_INDEX, typename T_INDEX_TO,
          bool IS_BITONIC_SORT>
__aicore__ inline void SortAndTopKOpObject(GM_ADDR x, GM_ADDR values, GM_ADDR indices, GM_ADDR globalWorkGm,
                                           GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    bool isLargest = (tilingData.isLargest > 0) ? true : false;
    TPipe tPipe;
    if (isLargest) {
        SortAndTopK::SortAndTopKMoreCore<T, T_INDEX_TO, UNSINGED_TYPE, T_INDEX, 1, IS_BITONIC_SORT> sortAndTopKMoreCore;
        sortAndTopKMoreCore.InitParam(x, values, indices, globalWorkGm, &tilingData, &tPipe);
        sortAndTopKMoreCore.ProcessTopK();
    } else {
        SortAndTopK::SortAndTopKMoreCore<T, T_INDEX_TO, UNSINGED_TYPE, T_INDEX, 0, IS_BITONIC_SORT> sortAndTopKMoreCore;
        sortAndTopKMoreCore.InitParam(x, values, indices, globalWorkGm, &tilingData, &tPipe);
        sortAndTopKMoreCore.ProcessTopK();
    }
}

template <typename T, typename T_INDEX_TO, bool UseMergeSort, bool IS_BITONIC_SORT>
__aicore__ inline void TopKNonLastSmallAxisOpObject(GM_ADDR x, GM_ADDR values, GM_ADDR indices, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    bool isLargest = (tilingData.isLargest > 0) ? true : false;
    bool isSort = (tilingData.isSort > 0) ? true : false;
    TPipe pipe;
    if (isLargest) {
        if (isSort) {
            topkV2::TopKNonLastSmallAxisNonTranspose<T, T_INDEX_TO, true, true, UseMergeSort, IS_BITONIC_SORT> op;
            op.Init(x, values, indices, &tilingData, &pipe);
            op.Process();
        } else {
            topkV2::TopKNonLastSmallAxisNonTranspose<T, T_INDEX_TO, true, false, UseMergeSort, IS_BITONIC_SORT> op;
            op.Init(x, values, indices, &tilingData, &pipe);
            op.Process();
        }
    } else {
        if (isSort) {
            topkV2::TopKNonLastSmallAxisNonTranspose<T, T_INDEX_TO, false, true, UseMergeSort, IS_BITONIC_SORT> op;
            op.Init(x, values, indices, &tilingData, &pipe);
            op.Process();
        } else {
            topkV2::TopKNonLastSmallAxisNonTranspose<T, T_INDEX_TO, false, false, UseMergeSort, IS_BITONIC_SORT> op;
            op.Init(x, values, indices, &tilingData, &pipe);
            op.Process();
        }
    }
}

template <typename T, typename UNSINGED_TYPE, int32_t NUM_PASS, typename T_INDEX, typename T_INDEX_TO,
          bool IS_BITONIC_SORT>
__aicore__ inline void RadixSortTopKSingleCoreOpObject(GM_ADDR x, GM_ADDR k, GM_ADDR values, GM_ADDR indices,
                                                       GM_ADDR globalWorkGm, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    bool isLargest = (tilingData.isLargest > 0) ? true : false;
    bool isSort = (tilingData.isSort > 0) ? true : false;
    TPipe tPipe;
    if (isLargest) {
        if (isSort) {
            RadixSortTopKSingleCore<T, UNSINGED_TYPE, NUM_PASS, true, true, T_INDEX, T_INDEX_TO, IS_BITONIC_SORT>
                radixSortTopKSingleCore;
            radixSortTopKSingleCore.Init(x, k, values, indices, globalWorkGm, &tilingData, &tPipe);
            radixSortTopKSingleCore.Process();
        } else {
            RadixSortTopKSingleCore<T, UNSINGED_TYPE, NUM_PASS, true, false, T_INDEX, T_INDEX_TO, IS_BITONIC_SORT>
                radixSortTopKSingleCore;
            radixSortTopKSingleCore.Init(x, k, values, indices, globalWorkGm, &tilingData, &tPipe);
            radixSortTopKSingleCore.Process();
        }
    } else {
        if (isSort) {
            RadixSortTopKSingleCore<T, UNSINGED_TYPE, NUM_PASS, false, true, T_INDEX, T_INDEX_TO, IS_BITONIC_SORT>
                radixSortTopKSingleCore;
            radixSortTopKSingleCore.Init(x, k, values, indices, globalWorkGm, &tilingData, &tPipe);
            radixSortTopKSingleCore.Process();
        } else {
            RadixSortTopKSingleCore<T, UNSINGED_TYPE, NUM_PASS, false, false, T_INDEX, T_INDEX_TO, IS_BITONIC_SORT>
                radixSortTopKSingleCore;
            radixSortTopKSingleCore.Init(x, k, values, indices, globalWorkGm, &tilingData, &tPipe);
            radixSortTopKSingleCore.Process();
        }
    }
}
#endif

template <typename T, typename T_INDEX_TO, bool IS_BITONIC_SORT>
__aicore__ inline void RadixSortTopKMultiCoreOpObject(GM_ADDR x, GM_ADDR k, GM_ADDR values, GM_ADDR indices,
                                                      GM_ADDR globalWorkGm, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    bool isLargest = (tilingData.isLargest > 0) ? true : false;
    bool isSort = (tilingData.isSort > 0) ? true : false;
    if (isLargest) {
        if (isSort) {
            RadixSortTopKMultiCoreOptimization<T, true, true, T_INDEX_TO, IS_BITONIC_SORT>
                radixSortTopKMultiCoreOptimization;
            radixSortTopKMultiCoreOptimization.Init(x, k, values, indices, globalWorkGm, &tilingData);
            radixSortTopKMultiCoreOptimization.Process();
        } else {
            RadixSortTopKMultiCoreOptimization<T, true, false, T_INDEX_TO, IS_BITONIC_SORT>
                radixSortTopKMultiCoreOptimization;
            radixSortTopKMultiCoreOptimization.Init(x, k, values, indices, globalWorkGm, &tilingData);
            radixSortTopKMultiCoreOptimization.Process();
        }
    } else {
        if (isSort) {
            RadixSortTopKMultiCoreOptimization<T, false, true, T_INDEX_TO, IS_BITONIC_SORT>
                radixSortTopKMultiCoreOptimization;
            radixSortTopKMultiCoreOptimization.Init(x, k, values, indices, globalWorkGm, &tilingData);
            radixSortTopKMultiCoreOptimization.Process();
        } else {
            RadixSortTopKMultiCoreOptimization<T, false, false, T_INDEX_TO, IS_BITONIC_SORT>
                radixSortTopKMultiCoreOptimization;
            radixSortTopKMultiCoreOptimization.Init(x, k, values, indices, globalWorkGm, &tilingData);
            radixSortTopKMultiCoreOptimization.Process();
        }
    }
}

template <typename T, typename UNSINGED_TYPE, int32_t NUM_PASS, typename T_INDEX, typename T_INDEX_TO,
          bool IS_BITONIC_SORT>
__aicore__ inline void RadixSortTopKSingleBlockOpObject(GM_ADDR x, GM_ADDR k, GM_ADDR values, GM_ADDR indices,
                                                        GM_ADDR globalWorkGm, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    bool isLargest = (tilingData.isLargest > 0) ? true : false;
    bool isSort = (tilingData.isSort > 0) ? true : false;
    TPipe tPipe;
    if (isLargest) {
        if (isSort) {
            RadixSortTopKSingleBlock<T, UNSINGED_TYPE, true, true, T_INDEX, T_INDEX_TO, IS_BITONIC_SORT>
                radixSortTopKSingleBlock;
            radixSortTopKSingleBlock.Init(x, k, values, indices, globalWorkGm, &tilingData, &tPipe);
            radixSortTopKSingleBlock.Process();
        } else {
            RadixSortTopKSingleBlock<T, UNSINGED_TYPE, true, false, T_INDEX, T_INDEX_TO, IS_BITONIC_SORT>
                radixSortTopKSingleBlock;
            radixSortTopKSingleBlock.Init(x, k, values, indices, globalWorkGm, &tilingData, &tPipe);
            radixSortTopKSingleBlock.Process();
        }
    } else {
        if (isSort) {
            RadixSortTopKSingleBlock<T, UNSINGED_TYPE, false, true, T_INDEX, T_INDEX_TO, IS_BITONIC_SORT>
                radixSortTopKSingleBlock;
            radixSortTopKSingleBlock.Init(x, k, values, indices, globalWorkGm, &tilingData, &tPipe);
            radixSortTopKSingleBlock.Process();
        } else {
            RadixSortTopKSingleBlock<T, UNSINGED_TYPE, false, false, T_INDEX, T_INDEX_TO, IS_BITONIC_SORT>
                radixSortTopKSingleBlock;
            radixSortTopKSingleBlock.Init(x, k, values, indices, globalWorkGm, &tilingData, &tPipe);
            radixSortTopKSingleBlock.Process();
        }
    }
}

#ifdef __CCE_AICORE_SUPPORT_SIMT__
template <typename T, typename T_INDEX_TO>
__aicore__ inline void TopKSmallAxisTwoStageOpObject(GM_ADDR x, GM_ADDR values, GM_ADDR indices, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    GET_TILING_DATA(tilingData, tiling);
    bool isLargest = (tilingData.isLargest > 0) ? true : false;
    TPipe pipe;
    if (isLargest) {
        TopKSmallAxisTwoStage<T, T_INDEX_TO, true> op;
        op.Init(x, values, indices, &tilingData, &pipe);
        op.Process();
    } else {
        TopKSmallAxisTwoStage<T, T_INDEX_TO, false> op;
        op.Init(x, values, indices, &tilingData, &pipe);
        op.Process();
    }
}
#endif

#if defined(__CCE_AICORE_SUPPORT_SIMT__) && (__NPU_ARCH__ != 5162) && (__NPU_ARCH__ != 5102)
template <uint32_t MODE, typename T, typename I, bool LARGEST, bool SORTED>
__aicore__ inline void RunDeepSelectMode(GM_ADDR x, GM_ADDR values, GM_ADDR indices, GM_ADDR workspace,
                                         const TopKV2TilingDataSimd& tilingData, TPipe& pipe)
{
    if constexpr (MODE == topkV2::TOPK_DEEP_SELECT_MULTI_CORE) {
        return topkV2::RunDeepSelectMultiCore<T, I, LARGEST, SORTED>(x, values, indices, workspace, tilingData, pipe);
    } else if constexpr (MODE == topkV2::TOPK_DEEP_SELECT_PAGED_RADIX) {
        using Paged = topkV2::TopKDeepSelectPagedRadix<T, I, LARGEST, SORTED>;
        return topkV2::RunDeepSelectOp<Paged>(x, values, indices, workspace, tilingData, pipe);
    } else {
        static_assert(MODE == topkV2::TOPK_DEEP_SELECT_FILTER_BY_BLOCK);
        return topkV2::RunDeepSelectFilter<T, I, LARGEST, SORTED>(x, values, indices, workspace, tilingData, pipe);
    }
}

// 各模式只在核入口分派一次。64 位整数保留内联，避免双字比较路径增加调用开销。
// 其他位宽独立编译各模式，减少分页排序、多核选择与分块过滤之间的寄存器和栈分配干扰。
template <uint32_t MODE, typename T, typename I>
#if ORIG_DTYPE_X == DT_INT64 || ORIG_DTYPE_X == DT_UINT64
__aicore__ inline
#else
__aicore__
    __attribute__((noinline))
#endif
    void
    DispatchDeepSelectOrder(GM_ADDR x, GM_ADDR values, GM_ADDR indices, GM_ADDR workspace,
                            const TopKV2TilingDataSimd& tilingData, TPipe& pipe)
{
    if (tilingData.isLargest) {
        if (tilingData.isSort) {
            return RunDeepSelectMode<MODE, T, I, true, true>(x, values, indices, workspace, tilingData, pipe);
        }
        return RunDeepSelectMode<MODE, T, I, true, false>(x, values, indices, workspace, tilingData, pipe);
    }
    if (tilingData.isSort) {
        return RunDeepSelectMode<MODE, T, I, false, true>(x, values, indices, workspace, tilingData, pipe);
    }
    return RunDeepSelectMode<MODE, T, I, false, false>(x, values, indices, workspace, tilingData, pipe);
}

template <typename T, typename T_INDEX_TO>
__aicore__ inline void TopKDeepSelectOpObject(GM_ADDR x, GM_ADDR values, GM_ADDR indices, GM_ADDR workspace,
                                              GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    using namespace topkV2;
    switch (tilingData.modeType) {
        case TOPK_DEEP_SELECT_MULTI_CORE:
            return DispatchDeepSelectOrder<TOPK_DEEP_SELECT_MULTI_CORE, T, T_INDEX_TO>(x, values, indices, workspace,
                                                                                       tilingData, pipe);
        case TOPK_DEEP_SELECT_PAGED_RADIX:
            return DispatchDeepSelectOrder<TOPK_DEEP_SELECT_PAGED_RADIX, T, T_INDEX_TO>(x, values, indices, workspace,
                                                                                        tilingData, pipe);
        case TOPK_DEEP_SELECT_FILTER_BY_BLOCK:
            return DispatchDeepSelectOrder<TOPK_DEEP_SELECT_FILTER_BY_BLOCK, T, T_INDEX_TO>(
                x, values, indices, workspace, tilingData, pipe);
        default:
            ascendc_assert(false, "unsupported DeepSelect modeType");
    }
}
#endif

template <typename T, typename UNSINGED_TYPE, int32_t NUM_PASS, typename T_INDEX_TO, bool IS_BITONIC_SORT>
__aicore__ inline void generateOpObject(GM_ADDR x, GM_ADDR k, GM_ADDR values, GM_ADDR indices, GM_ADDR globalWorkGm,
                                        GM_ADDR tiling)
{
    GET_TILING_DATA_PTR_WITH_STRUCT(TopKV2TilingDataSimd, data, tiling);
#ifdef __CCE_AICORE_SUPPORT_SIMT__
    if (data->modeType == SMALL_AXIS_TWO_STAGE_MODE) {
        TopKSmallAxisTwoStageOpObject<T, T_INDEX_TO>(x, values, indices, tiling);
        return;
    }
#endif
    GET_TILING_DATA(tilingData, tiling);
    bool isLargest = (tilingData.isLargest > 0) ? true : false;
    bool isSort = (tilingData.isSort > 0) ? true : false;
    bool isSingleBlock = (tilingData.modeType == SINGLE_BLOCK_MODE);
    bool isSingleCore = (tilingData.modeType == SINGLE_CORE_MODE) ? true : false;
    bool isSortAndTopK = (tilingData.modeType == SORT_AND_TOP_K_MODE) ? true : false;
    bool isInInt32Range = (tilingData.isInInt32Range > 0) ? true : false;
    bool isMultiCoreOptimMode = (tilingData.modeType == MULT_CORE_OPTIM_MODE) ? true : false;
#ifdef __CCE_AICORE_SUPPORT_SIMT__
    bool isNonLastSmallAxis = (tilingData.modeType == NON_LAST_SMALL_AXIS_MODE) ? true : false;
    bool isSmallAxisInsertion = (tilingData.modeType == SMALL_AXIS_INSERTION_MODE) ? true : false;

    // Host selects the direct GM path before adding the Bitonic tiling-key offset.
    if constexpr (!IS_BITONIC_SORT) {
        if (tilingData.modeType == topkV2::TOPK_DIRECT_MODE) {
            KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
            if (isLargest) {
                topkV2::RunTopKSmallKSimtGmSelect<T, T_INDEX_TO, true>(x, values, indices, tilingData);
            } else {
                topkV2::RunTopKSmallKSimtGmSelect<T, T_INDEX_TO, false>(x, values, indices, tilingData);
            }
            return;
        }
    }

    // 插入排序
    if (isSmallAxisInsertion) {
        TopKSmallAxisInsertionOpObject<T, T_INDEX_TO>(x, values, indices, tiling);
        return;
    }

    if (isNonLastSmallAxis) {
        if (tilingData.keyParams0 == NON_LAST_SMALL_AXIS_MERGE_SORT) {
            if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>) {
                TopKNonLastSmallAxisOpObject<T, T_INDEX_TO, true, IS_BITONIC_SORT>(x, values, indices, tiling);
            } else {
                TopKNonLastSmallAxisOpObject<T, T_INDEX_TO, false, IS_BITONIC_SORT>(x, values, indices, tiling);
            }
        } else {
            TopKNonLastSmallAxisOpObject<T, T_INDEX_TO, false, IS_BITONIC_SORT>(x, values, indices, tiling);
        }
        return;
    }
#endif

    // 核内模板
    if (isSingleBlock) {
        if (isInInt32Range) {
            RadixSortTopKSingleBlockOpObject<T, UNSINGED_TYPE, NUM_PASS, int32_t, T_INDEX_TO, IS_BITONIC_SORT>(
                x, k, values, indices, globalWorkGm, tiling);
        } else {
            RadixSortTopKSingleBlockOpObject<T, UNSINGED_TYPE, NUM_PASS, int64_t, T_INDEX_TO, IS_BITONIC_SORT>(
                x, k, values, indices, globalWorkGm, tiling);
        }
        return;
    }

#ifdef __CCE_AICORE_SUPPORT_SIMT__
    // SortAndTopK模板
    if (isSortAndTopK) {
        if (isInInt32Range) {
            SortAndTopKOpObject<T, UNSINGED_TYPE, NUM_PASS, uint32_t, T_INDEX_TO, IS_BITONIC_SORT>(
                x, values, indices, globalWorkGm, tiling);
        } else {
            SortAndTopKOpObject<T, UNSINGED_TYPE, NUM_PASS, int64_t, T_INDEX_TO, IS_BITONIC_SORT>(x, values, indices,
                                                                                                  globalWorkGm, tiling);
        }
        return;
    }

    // 单核多次处理模板（930新增模板用于性能优化）
    if (isSingleCore) {
        if (isInInt32Range) {
            RadixSortTopKSingleCoreOpObject<T, UNSINGED_TYPE, NUM_PASS, int32_t, T_INDEX_TO, IS_BITONIC_SORT>(
                x, k, values, indices, globalWorkGm, tiling);
        } else {
            RadixSortTopKSingleCoreOpObject<T, UNSINGED_TYPE, NUM_PASS, int64_t, T_INDEX_TO, IS_BITONIC_SORT>(
                x, k, values, indices, globalWorkGm, tiling);
        }
        return;
    }
#endif

    if (isMultiCoreOptimMode) {
        if (isInInt32Range) {
            RadixSortTopKMultiCoreOpObject<T, T_INDEX_TO, IS_BITONIC_SORT>(x, k, values, indices, globalWorkGm, tiling);
        }
        return;
    }

#ifdef __CCE_AICORE_SUPPORT_SIMT__
    // 多核处理排序轴模板
    if (isInInt32Range) {
        RadixSortTopKOpObject<T, UNSINGED_TYPE, NUM_PASS, int32_t, T_INDEX_TO, IS_BITONIC_SORT>(x, k, values, indices,
                                                                                                globalWorkGm, tiling);
    } else {
        RadixSortTopKOpObject<T, UNSINGED_TYPE, NUM_PASS, int64_t, T_INDEX_TO, IS_BITONIC_SORT>(x, k, values, indices,
                                                                                                globalWorkGm, tiling);
    }
#endif
}

template <typename T, typename CONVERT_TYPE, typename INDEX_DTYPE, bool IS_BITONIC_SORT>
__aicore__ inline void generateMergeTopKObject(GM_ADDR x, GM_ADDR values, GM_ADDR indices, GM_ADDR globalWorkGm,
                                               GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    bool isLargest = (tilingData.isLargest > 0) ? true : false;
    TPipe pipe;
    if (isLargest) {
        topkV2::MergeSort<T, CONVERT_TYPE, TopKV2TilingDataSimd, true, INDEX_DTYPE, IS_BITONIC_SORT> mergeSort;
        mergeSort.Init(x, values, indices, globalWorkGm, &tilingData, &pipe);
        mergeSort.ProcessSort();
    } else {
        topkV2::MergeSort<T, CONVERT_TYPE, TopKV2TilingDataSimd, false, INDEX_DTYPE, IS_BITONIC_SORT> mergeSort;
        mergeSort.Init(x, values, indices, globalWorkGm, &tilingData, &pipe);
        mergeSort.ProcessSort();
    }
}

template <typename T, typename CONVERT_TYPE, typename INDEX_DTYPE>
__aicore__ inline void generateMergeTopKMoreCoreObject(GM_ADDR x, GM_ADDR values, GM_ADDR indices, GM_ADDR globalWorkGm,
                                                       GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    bool isLargest = (tilingData.isLargest > 0) ? true : false;
    TPipe pipe;
    if (isLargest) {
        topkV2::TopKMergeSortMoreCore<T, CONVERT_TYPE, true, INDEX_DTYPE> mergeSort;
        mergeSort.Init(x, values, indices, globalWorkGm, &tilingData, &pipe);
        mergeSort.Process();
    } else {
        topkV2::TopKMergeSortMoreCore<T, CONVERT_TYPE, false, INDEX_DTYPE> mergeSort;
        mergeSort.Init(x, values, indices, globalWorkGm, &tilingData, &pipe);
        mergeSort.Process();
    }
}

template <typename T, typename CONVERT_TYPE, typename INDEX_DTYPE>
__aicore__ inline void generateMergeTopKIntraCoreObject(GM_ADDR x, GM_ADDR values, GM_ADDR indices,
                                                        GM_ADDR globalWorkGm, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    bool isLargest = (tilingData.isLargest > 0) ? true : false;
    TPipe pipe;
    if (isLargest) {
        topkV2::TopKMergeSortIntraCore<T, INDEX_DTYPE, true> mergeSort;
        mergeSort.Init(x, values, indices, globalWorkGm, &tilingData, &pipe);
        mergeSort.Process();
    } else {
        topkV2::TopKMergeSortIntraCore<T, INDEX_DTYPE, false> mergeSort;
        mergeSort.Init(x, values, indices, globalWorkGm, &tilingData, &pipe);
        mergeSort.Process();
    }
}

#ifdef __CCE_AICORE_SUPPORT_SIMT__
template <typename T, typename I, uint32_t N>
__aicore__ inline bool TryGenerateTopKScalarN(GM_ADDR x, GM_ADDR values, GM_ADDR indices,
                                              const TopKV2TilingDataSimd& data)
{
    if (data.lastAxisNum != N) {
        return false;
    }
    uint32_t rows = static_cast<uint32_t>(data.unsortedDimNum);
    uint32_t count = static_cast<uint32_t>(data.topKRealValue);
    if (data.isLargest) {
        topkV2::DispatchTopKSimtGmScalarK<T, I, true, N>(x, values, indices, rows, count,
                                                         std::make_index_sequence<N - 1U>{});
    } else {
        topkV2::DispatchTopKSimtGmScalarK<T, I, false, N>(x, values, indices, rows, count,
                                                          std::make_index_sequence<N - 1U>{});
    }
    return true;
}

template <typename T, typename I, uint32_t FirstN, std::size_t... Ns>
__aicore__ inline void GenerateTopKScalarGroup(GM_ADDR x, GM_ADDR values, GM_ADDR indices, GM_ADDR tiling,
                                               std::index_sequence<Ns...>)
{
    GET_TILING_DATA(data, tiling);
    static_cast<void>((TryGenerateTopKScalarN<T, I, FirstN + Ns>(x, values, indices, data) || ...));
}
#endif

extern "C" __global__ __aicore__ void top_k_v2(GM_ADDR x, GM_ADDR k, GM_ADDR values, GM_ADDR indices,
                                               GM_ADDR globalWorkGm, GM_ADDR tiling)
{
    globalWorkGm = GetSysWorkSpacePtr();
#if ORIG_DTYPE_X == DT_INT8 || ORIG_DTYPE_X == DT_UINT8 || ORIG_DTYPE_X == DT_INT16 || ORIG_DTYPE_X == DT_UINT16 || \
    ORIG_DTYPE_X == DT_FLOAT16 || ORIG_DTYPE_X == DT_BF16
#ifdef __CCE_AICORE_SUPPORT_SIMT__
    TILING_KEY_IS(TOPK_GM_SCALAR_N3_10_KEY);
    KERNEL_TASK_TYPE(TOPK_GM_SCALAR_N3_10_KEY, KERNEL_TYPE_MIX_AIV_1_0);
    TILING_KEY_IS(TOPK_GM_SCALAR_N11_18_KEY);
    KERNEL_TASK_TYPE(TOPK_GM_SCALAR_N11_18_KEY, KERNEL_TYPE_MIX_AIV_1_0);
    TILING_KEY_IS(TOPK_GM_SCALAR_N19_26_KEY);
    KERNEL_TASK_TYPE(TOPK_GM_SCALAR_N19_26_KEY, KERNEL_TYPE_MIX_AIV_1_0);
    TILING_KEY_IS(TOPK_GM_SCALAR_N27_32_KEY);
    KERNEL_TASK_TYPE(TOPK_GM_SCALAR_N27_32_KEY, KERNEL_TYPE_MIX_AIV_1_0);
#if TILING_KEY_VAR >= TOPK_GM_SCALAR_N3_10_KEY && TILING_KEY_VAR <= TOPK_GM_SCALAR_N27_32_KEY
    constexpr uint32_t firstN = topkV2::TOPK_SCALAR_MIN_N +
                                (TILING_KEY_VAR - TOPK_GM_SCALAR_KEY_BASE) * topkV2::TOPK_GM_SCALAR_N_PER_KEY;
    constexpr uint32_t remainingN = topkV2::TOPK_SCALAR_MAX_N - firstN + 1U;
    constexpr uint32_t countN = remainingN < topkV2::TOPK_GM_SCALAR_N_PER_KEY ? remainingN :
                                                                                topkV2::TOPK_GM_SCALAR_N_PER_KEY;
    GenerateTopKScalarGroup<DTYPE_X, DTYPE_INDICES, firstN>(x, values, indices, tiling,
                                                            std::make_index_sequence<countN>{});
    return;
#endif
#endif
#endif

#if ORIG_DTYPE_X == DT_INT64
    TILING_KEY_IS(TOPK_COMMON_TILING_KEY_INT64);
    TILING_KEY_IS(TOPK_BITONIC_TILING_KEY_INT64);
#if TILING_KEY_VAR == TOPK_COMMON_TILING_KEY_INT64
    generateOpObject<int64_t, uint64_t, topkV2::B64_BITE_SIZE, DTYPE_INDICES, false>(x, k, values, indices,
                                                                                     globalWorkGm, tiling);
#elif TILING_KEY_VAR == TOPK_BITONIC_TILING_KEY_INT64
    generateOpObject<int64_t, uint64_t, topkV2::B64_BITE_SIZE, DTYPE_INDICES, true>(x, k, values, indices, globalWorkGm,
                                                                                    tiling);
#endif
#endif

#if ORIG_DTYPE_X == DT_INT32
    TILING_KEY_IS(TOPK_COMMON_TILING_KEY_INT32);
    TILING_KEY_IS(TOPK_BITONIC_TILING_KEY_INT32);
#if TILING_KEY_VAR == TOPK_COMMON_TILING_KEY_INT32
    generateOpObject<int32_t, uint32_t, topkV2::B32_BITE_SIZE, DTYPE_INDICES, false>(x, k, values, indices,
                                                                                     globalWorkGm, tiling);
#elif TILING_KEY_VAR == TOPK_BITONIC_TILING_KEY_INT32
    generateOpObject<int32_t, uint32_t, topkV2::B32_BITE_SIZE, DTYPE_INDICES, true>(x, k, values, indices, globalWorkGm,
                                                                                    tiling);
#endif
#endif

#if ORIG_DTYPE_X == DT_INT16
    TILING_KEY_IS(TOPK_COMMON_TILING_KEY_INT16);
    TILING_KEY_IS(TOPK_BITONIC_TILING_KEY_INT16);
#if TILING_KEY_VAR == TOPK_COMMON_TILING_KEY_INT16
    generateOpObject<int16_t, uint16_t, topkV2::B16_BITE_SIZE, DTYPE_INDICES, false>(x, k, values, indices,
                                                                                     globalWorkGm, tiling);
#elif TILING_KEY_VAR == TOPK_BITONIC_TILING_KEY_INT16
    generateOpObject<int16_t, uint16_t, topkV2::B16_BITE_SIZE, DTYPE_INDICES, true>(x, k, values, indices, globalWorkGm,
                                                                                    tiling);
#endif
#endif

#if ORIG_DTYPE_X == DT_INT8
    TILING_KEY_IS(TOPK_COMMON_TILING_KEY_INT8);
    TILING_KEY_IS(TOPK_BITONIC_TILING_KEY_INT8);
#if TILING_KEY_VAR == TOPK_COMMON_TILING_KEY_INT8
    generateOpObject<int8_t, uint8_t, topkV2::B8_BITE_SIZE, DTYPE_INDICES, false>(x, k, values, indices, globalWorkGm,
                                                                                  tiling);
#elif TILING_KEY_VAR == TOPK_BITONIC_TILING_KEY_INT8
    generateOpObject<int8_t, uint8_t, topkV2::B8_BITE_SIZE, DTYPE_INDICES, true>(x, k, values, indices, globalWorkGm,
                                                                                 tiling);
#endif
#endif

#if ORIG_DTYPE_X == DT_UINT64
    TILING_KEY_IS(TOPK_COMMON_TILING_KEY_UINT64);
    TILING_KEY_IS(TOPK_BITONIC_TILING_KEY_UINT64);
#if TILING_KEY_VAR == TOPK_COMMON_TILING_KEY_UINT64
    generateOpObject<uint64_t, uint64_t, topkV2::B64_BITE_SIZE, DTYPE_INDICES, false>(x, k, values, indices,
                                                                                      globalWorkGm, tiling);
#elif TILING_KEY_VAR == TOPK_BITONIC_TILING_KEY_UINT64
    generateOpObject<uint64_t, uint64_t, topkV2::B64_BITE_SIZE, DTYPE_INDICES, true>(x, k, values, indices,
                                                                                     globalWorkGm, tiling);
#endif
#endif

#if ORIG_DTYPE_X == DT_UINT32
    TILING_KEY_IS(TOPK_COMMON_TILING_KEY_UINT32);
    TILING_KEY_IS(TOPK_BITONIC_TILING_KEY_UINT32);
#if TILING_KEY_VAR == TOPK_COMMON_TILING_KEY_UINT32
    generateOpObject<uint32_t, uint32_t, topkV2::B32_BITE_SIZE, DTYPE_INDICES, false>(x, k, values, indices,
                                                                                      globalWorkGm, tiling);
#elif TILING_KEY_VAR == TOPK_BITONIC_TILING_KEY_UINT32
    generateOpObject<uint32_t, uint32_t, topkV2::B32_BITE_SIZE, DTYPE_INDICES, true>(x, k, values, indices,
                                                                                     globalWorkGm, tiling);
#endif
#endif

#if ORIG_DTYPE_X == DT_UINT16
    TILING_KEY_IS(TOPK_COMMON_TILING_KEY_UINT16);
    TILING_KEY_IS(TOPK_BITONIC_TILING_KEY_UINT16);
#if TILING_KEY_VAR == TOPK_COMMON_TILING_KEY_UINT16
    generateOpObject<uint16_t, uint16_t, topkV2::B16_BITE_SIZE, DTYPE_INDICES, false>(x, k, values, indices,
                                                                                      globalWorkGm, tiling);
#elif TILING_KEY_VAR == TOPK_BITONIC_TILING_KEY_UINT16
    generateOpObject<uint16_t, uint16_t, topkV2::B16_BITE_SIZE, DTYPE_INDICES, true>(x, k, values, indices,
                                                                                     globalWorkGm, tiling);
#endif
#endif

#if ORIG_DTYPE_X == DT_UINT8
    TILING_KEY_IS(TOPK_COMMON_TILING_KEY_UINT8);
    TILING_KEY_IS(TOPK_BITONIC_TILING_KEY_UINT8);
#if TILING_KEY_VAR == TOPK_COMMON_TILING_KEY_UINT8
    generateOpObject<uint8_t, uint8_t, topkV2::B8_BITE_SIZE, DTYPE_INDICES, false>(x, k, values, indices, globalWorkGm,
                                                                                   tiling);
#elif TILING_KEY_VAR == TOPK_BITONIC_TILING_KEY_UINT8
    generateOpObject<uint8_t, uint8_t, topkV2::B8_BITE_SIZE, DTYPE_INDICES, true>(x, k, values, indices, globalWorkGm,
                                                                                  tiling);
#endif
#endif

#if ORIG_DTYPE_X == DT_FLOAT
    TILING_KEY_IS(TOPK_COMMON_TILING_KEY_FLOAT);
    TILING_KEY_IS(TOPK_BITONIC_TILING_KEY_FLOAT);
    TILING_KEY_IS(TOPK_MERGE_SORT_TILING_KEY_FLOAT);
#if (__NPU_ARCH__ != 5162)
    TILING_KEY_IS(TOPK_MERGE_SORT_MORE_CORE_TILING_KEY_FLOAT);
    TILING_KEY_IS(TOPK_MERGE_SORT_INTRA_CORE_TILING_KEY_FLOAT);
    TILING_KEY_IS(TOPK_BITONIC_MERGE_SORT_TILING_KEY_FLOAT);
#endif

#if TILING_KEY_VAR == TOPK_COMMON_TILING_KEY_FLOAT
    generateOpObject<float, uint32_t, topkV2::B32_BITE_SIZE, DTYPE_INDICES, false>(x, k, values, indices, globalWorkGm,
                                                                                   tiling);
#elif TILING_KEY_VAR == TOPK_MERGE_SORT_TILING_KEY_FLOAT
    generateMergeTopKObject<float, float, DTYPE_INDICES, false>(x, values, indices, globalWorkGm, tiling);
#elif TILING_KEY_VAR == TOPK_MERGE_SORT_MORE_CORE_TILING_KEY_FLOAT
    generateMergeTopKMoreCoreObject<float, float, DTYPE_INDICES>(x, values, indices, globalWorkGm, tiling);
#elif TILING_KEY_VAR == TOPK_MERGE_SORT_INTRA_CORE_TILING_KEY_FLOAT
    generateMergeTopKIntraCoreObject<float, float, DTYPE_INDICES>(x, values, indices, globalWorkGm, tiling);
#elif TILING_KEY_VAR == TOPK_BITONIC_TILING_KEY_FLOAT
    generateOpObject<float, uint32_t, topkV2::B32_BITE_SIZE, DTYPE_INDICES, true>(x, k, values, indices, globalWorkGm,
                                                                                  tiling);
#elif TILING_KEY_VAR == TOPK_BITONIC_MERGE_SORT_TILING_KEY_FLOAT
    generateMergeTopKObject<float, float, DTYPE_INDICES, true>(x, values, indices, globalWorkGm, tiling);
#endif
#endif

#if ORIG_DTYPE_X == DT_FLOAT16
    TILING_KEY_IS(TOPK_COMMON_TILING_KEY_FLOAT16);

    TILING_KEY_IS(TOPK_BITONIC_TILING_KEY_FLOAT16);
    TILING_KEY_IS(TOPK_MERGE_SORT_TILING_KEY_FLOAT16);
#if (__NPU_ARCH__ != 5162)
    TILING_KEY_IS(TOPK_BITONIC_MERGE_SORT_TILING_KEY_FLOAT16);
#endif

#if TILING_KEY_VAR == TOPK_COMMON_TILING_KEY_FLOAT16
    generateOpObject<half, uint16_t, topkV2::B16_BITE_SIZE, DTYPE_INDICES, false>(x, k, values, indices, globalWorkGm,
                                                                                  tiling);
#elif TILING_KEY_VAR == TOPK_MERGE_SORT_TILING_KEY_FLOAT16
#if (__NPU_ARCH__ == 5162)
    // Ascend5162A：half 按 float 使用高级 RADIX_SORT 排序，再转回 half。
    generateMergeTopKObject<half, float, DTYPE_INDICES, false>(x, values, indices, globalWorkGm, tiling);
#else
    generateMergeTopKObject<half, half, DTYPE_INDICES, false>(x, values, indices, globalWorkGm, tiling);
#endif
#elif TILING_KEY_VAR == TOPK_BITONIC_TILING_KEY_FLOAT16
    generateOpObject<half, uint16_t, topkV2::B16_BITE_SIZE, DTYPE_INDICES, true>(x, k, values, indices, globalWorkGm,
                                                                                 tiling);
#elif TILING_KEY_VAR == TOPK_BITONIC_MERGE_SORT_TILING_KEY_FLOAT16
    generateMergeTopKObject<half, half, DTYPE_INDICES, true>(x, values, indices, globalWorkGm, tiling);
#endif
#endif

#if ORIG_DTYPE_X == DT_BF16
    TILING_KEY_IS(TOPK_COMMON_TILING_KEY_BF16);

    TILING_KEY_IS(TOPK_BITONIC_TILING_KEY_BF16);
    TILING_KEY_IS(TOPK_MERGE_SORT_TILING_KEY_BF16);
#if (__NPU_ARCH__ != 5162)
    TILING_KEY_IS(TOPK_BITONIC_MERGE_SORT_TILING_KEY_BF16);
#endif

#if TILING_KEY_VAR == TOPK_COMMON_TILING_KEY_BF16
    generateOpObject<bfloat16_t, uint16_t, topkV2::B16_BITE_SIZE, DTYPE_INDICES, false>(x, k, values, indices,
                                                                                        globalWorkGm, tiling);
#elif TILING_KEY_VAR == TOPK_MERGE_SORT_TILING_KEY_BF16
    generateMergeTopKObject<bfloat16_t, float, DTYPE_INDICES, false>(x, values, indices, globalWorkGm, tiling);
#elif TILING_KEY_VAR == TOPK_BITONIC_TILING_KEY_BF16
    generateOpObject<bfloat16_t, uint16_t, topkV2::B16_BITE_SIZE, DTYPE_INDICES, true>(x, k, values, indices,
                                                                                       globalWorkGm, tiling);
#elif TILING_KEY_VAR == TOPK_BITONIC_MERGE_SORT_TILING_KEY_BF16
    generateMergeTopKObject<bfloat16_t, float, DTYPE_INDICES, true>(x, values, indices, globalWorkGm, tiling);
#endif
#endif

#if defined(__CCE_AICORE_SUPPORT_SIMT__) && (__NPU_ARCH__ != 5162) && (__NPU_ARCH__ != 5102)
    TILING_KEY_IS(TOPK_DEEP_SELECT_TILING_KEY);
#if TILING_KEY_VAR == TOPK_DEEP_SELECT_TILING_KEY
    TopKDeepSelectOpObject<DTYPE_X, DTYPE_INDICES>(x, values, indices, globalWorkGm, tiling);
#endif
#endif
}
#endif // TOP_K_V2_APT_H
