/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AICPU_KERNELS_NORMALIZED_TOP_K_PQ_DISTANCE_V2_H_
#define AICPU_KERNELS_NORMALIZED_TOP_K_PQ_DISTANCE_V2_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "cpu_kernel.h"

namespace aicpu {
class TopKPQDistanceV2CpuKernel : public CpuKernel {
public:
    TopKPQDistanceV2CpuKernel() = default;
    ~TopKPQDistanceV2CpuKernel() override = default;

    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    template <typename T>
    struct Item {
        T val;
        int32_t idx;
    };

    template <typename T>
    struct InputsData {
        const T* pq_distances = nullptr;
        const T* grouped_extreme_distances = nullptr;
    };

    std::string order_;
    Tensor* pq_distance_tensor_ = nullptr;
    Tensor* grouped_extreme_tensor_ = nullptr;
    Tensor* topk_distance_tensor_ = nullptr;
    Tensor* topk_index_tensor_ = nullptr;
    int64_t batch_ = 0;
    int64_t element_num_ = 0;
    int32_t k_ = 0;
    int32_t group_size_ = 0;
    // element_num / group_size_ and k_ % group_size_ are loop invariant: computed once next to the group_size_
    // guard so no division by group_size_ is left in the per-row compute path.
    int32_t extreme_size_ = 0;
    int32_t init_group_offset_ = 0;
    bool is_min_heap_ = true;

    uint32_t CheckTensors(const CpuKernelContext& ctx);

    uint32_t CheckInputAndAttr(const CpuKernelContext& ctx);

    uint32_t ParseAndCheckAttr(const CpuKernelContext& ctx, int64_t element_num);

    uint32_t CheckBufferElementNum(int64_t batch, int64_t element_num) const;

    uint32_t CheckDataType() const;

    template <typename T>
    uint32_t DoCompute(const CpuKernelContext& ctx);

    template <typename T>
    bool ComputeWithBlock(int64_t start, int64_t end) const;

    template <typename T>
    void ComputeWithBlockBody(int64_t start, int64_t end, Item<T>* grp_extreme, Item<T>* topk) const;

    template <typename T, std::size_t StackCapacity>
    void ComputeWithBlockOnStack(int64_t start, int64_t end) const;

    template <typename T>
    bool ComputeWithOutputHeap(int64_t start, int64_t end) const;

    template <bool Descending, typename T>
    void ComputeOutputHeapRow(const T* row, const T* extremes, T* values, int32_t* indices) const;

    template <bool Descending, typename T>
    bool ComputeGroupedOutputHeapRow(const T* row, const T* extremes, T* values, int32_t* indices, Item<T>* groups,
                                     bool preserve_legacy_order) const;

    template <bool Descending, typename T>
    bool ComputeGroupedWithScratch(const T* row, const T* extremes, T* values, int32_t* indices,
                                   bool preserve_legacy_order, std::unique_ptr<uint32_t[]>& overflow) const;

    template <bool Descending, typename T>
    bool ComputeLargeGroupsInOutput(const T* row, const T* extremes, T* values, int32_t* indices,
                                    std::unique_ptr<uint32_t[]>& overflow) const;

    template <bool Descending, std::size_t IndexBytes, typename T>
    bool ComputeIndexedWithScratch(const T* row, const T* extremes, T* values, int32_t* indices,
                                   uint32_t first_pending_group, std::unique_ptr<uint32_t[]>& overflow) const;

    template <bool Descending, std::size_t IndexBytes, bool CacheScores, typename T>
    void ComputeIndexedGroupRow(const T* row, const T* extremes, T* values, int32_t* indices,
                                uint32_t first_pending_group, uint32_t packed_groups, uint32_t* overflow,
                                T* scores) const;

    template <bool Descending, std::size_t IndexBytes, bool CacheScores, typename T>
    void UpdateIndexedCandidates(const T* row, const T* extremes, T* values, int32_t* indices, uint32_t pending_count,
                                 uint32_t packed_groups, const uint32_t* overflow, T* scores) const;

    template <typename T>
    int32_t InitGroupedOutput(const T* row, const Item<T>* groups, T* values, int32_t* indices) const;

    template <bool Descending, typename T>
    bool SortGroupedOutput(const T* row, const T* extremes, T* values, int32_t* indices) const;

    template <typename T>
    void InitTopKHeap(int32_t& group_idx, Item<T> topk_ptr[], const Item<T> grp_extreme_ptr[],
                      const InputsData<T>& inputs_data) const;

    template <typename T>
    void GetDistanceTopKHeap(Item<T> topk_ptr[], const Item<T> grp_extreme_ptr[],
                             const InputsData<T>& inputs_data) const;

    template <typename T>
    void GetGroupedDistanceTopKHeap(Item<T> grp_extreme_ptr[], const InputsData<T>& input_data) const;

    template <typename T>
    void InitGrpExtreme(Item<T> grp_extreme_ptr[], const InputsData<T>& input_data, int32_t size, int32_t& idx) const;

    template <typename T>
    void MakeHeap(Item<T> arr_ptr[], const int32_t n) const;

    template <typename T>
    void PopHeap(Item<T> arr_ptr[], const int32_t n, Item<T>* const res) const;

    template <typename T>
    void HeapFixdown(Item<T> a[], int32_t index, int32_t n) const;

    template <typename T>
    void SortHeap(Item<T> arr_ptr[], const int32_t n) const;

    template <typename T>
    void ProcessResultWithBlock(Item<T> topk_ptr[], T* topk_distance_ptr, int32_t* topk_index_ptr) const;
};
} // namespace aicpu
#endif
