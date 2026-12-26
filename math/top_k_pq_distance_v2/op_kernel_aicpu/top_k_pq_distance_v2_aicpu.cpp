/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "top_k_pq_distance_v2_aicpu.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <limits>
#include <new>
#include <type_traits>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "aicpu/math_aicpu_register.h"
#include "cpu_kernel_utils.h"
#include "cpu_types.h"
#include "log.h"
#include "status.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const char* const kTopKPQDistanceV2 = "TopKPQDistanceV2";
constexpr uint32_t kPqDistanceInputIndex = 0;
constexpr uint32_t kGroupedExtremeDistanceInputIndex = 1;
constexpr uint32_t kTopkDistanceOutputIndex = 0;
constexpr uint32_t kTopkIndexOutputIndex = 1;
constexpr uint32_t kInputNum = 2;
constexpr uint32_t kOutputNum = 2;
constexpr int32_t kBatchDimIndex = 0;
constexpr int32_t kElementDimIndex = 1;
constexpr int32_t kPqDistanceDimNum = 2;
constexpr std::size_t kSmallStackHeapCapacity = 8;
constexpr std::size_t kMinGroupStackCapacity = 16;
constexpr std::size_t kMaxGroupStackCapacity = 8192;
constexpr std::size_t kMaxGroupIndexStackCapacity = 16384;
constexpr std::size_t kMaxCachedDistanceCapacity = 16384;
constexpr std::size_t kGroupStackGrowth = 2;
constexpr std::size_t kPackedGroupIndexBytes = 3;
constexpr auto kBitsPerByte = std::numeric_limits<unsigned char>::digits;
constexpr const char* kOrderAsc = "ASC";
constexpr const char* kOrderDes = "DES";

template <std::size_t Capacity, typename Item, typename Compute>
__attribute__((noinline)) void ComputeWithGroupStack(const Compute& compute)
{
    std::array<Item, Capacity> groups;
    compute(groups.data());
}

template <std::size_t Capacity, std::size_t MaxCapacity, typename Item>
struct GroupScratch {
    template <typename Compute>
    static bool Run(std::size_t count, std::unique_ptr<Item[]>* scratch, const Compute& compute)
    {
        if (count <= Capacity) {
            ComputeWithGroupStack<Capacity, Item>(compute);
            return true;
        }
        return GroupScratch<Capacity * kGroupStackGrowth, MaxCapacity, Item>::Run(count, scratch, compute);
    }
};

template <std::size_t MaxCapacity, typename Item>
struct GroupScratch<MaxCapacity, MaxCapacity, Item> {
    template <typename Compute>
    static bool Run(std::size_t count, std::unique_ptr<Item[]>* scratch, const Compute& compute)
    {
        if (count <= MaxCapacity) {
            ComputeWithGroupStack<MaxCapacity, Item>(compute);
            return true;
        }
        if (scratch == nullptr) {
            return false;
        }
        if (*scratch == nullptr) {
            scratch->reset(new (std::nothrow) Item[count]);
            if (*scratch == nullptr) {
                return false;
            }
        }
        compute(scratch->get());
        return true;
    }
};
} // namespace

namespace aicpu {
uint32_t TopKPQDistanceV2CpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_CHECK_ERROR(CheckTensors(ctx));
    const DataType data_type = pq_distance_tensor_->GetDataType();
    switch (data_type) {
        case DT_FLOAT16:
            return DoCompute<Eigen::half>(ctx);
        case DT_FLOAT:
            return DoCompute<float>(ctx);
        case DT_INT32:
            return DoCompute<int32_t>(ctx);
        default:
            KERNEL_LOG_ERROR("[%s] Input pq_distance supports only DT_FLOAT16, DT_FLOAT, and DT_INT32, but got [%s].",
                             kTopKPQDistanceV2, DTypeStr(data_type).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

uint32_t TopKPQDistanceV2CpuKernel::CheckTensors(const CpuKernelContext& ctx)
{
    const auto input_count = ctx.GetInputsSize();
    const auto output_count = ctx.GetOutputsSize();
    KERNEL_CHECK_FALSE(input_count == kInputNum && output_count == kOutputNum, KERNEL_STATUS_PARAM_INVALID,
                       "Expected %u inputs and %u outputs, but received %u inputs and %u outputs.", kInputNum,
                       kOutputNum, input_count, output_count);
    pq_distance_tensor_ = ctx.Input(kPqDistanceInputIndex);
    grouped_extreme_tensor_ = ctx.Input(kGroupedExtremeDistanceInputIndex);
    topk_distance_tensor_ = ctx.Output(kTopkDistanceOutputIndex);
    topk_index_tensor_ = ctx.Output(kTopkIndexOutputIndex);
    const std::array<const Tensor*, kInputNum + kOutputNum> tensors = {pq_distance_tensor_, grouped_extreme_tensor_,
                                                                       topk_distance_tensor_, topk_index_tensor_};
    constexpr std::array<const char*, kInputNum + kOutputNum> names = {"pq_distance", "grouped_extreme_distance",
                                                                       "topk_distance", "topk_index"};
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto* tensor = tensors[i];
        KERNEL_CHECK_NULLPTR(tensor, KERNEL_STATUS_INNER_ERROR, "Get tensor [%s] failed.", names[i]);
        KERNEL_CHECK_NULLPTR(tensor->GetTensorShape(), KERNEL_STATUS_PARAM_INVALID, "Get shape of tensor [%s] failed.",
                             names[i]);
    }
    return KERNEL_STATUS_OK;
}

uint32_t TopKPQDistanceV2CpuKernel::CheckInputAndAttr(const CpuKernelContext& ctx)
{
    Tensor* pq_distance_tensor = pq_distance_tensor_;
    auto pq_distance_tensor_shape = pq_distance_tensor->GetTensorShape();
    KERNEL_CHECK_NULLPTR(pq_distance_tensor_shape, KERNEL_STATUS_PARAM_INVALID, "Get input pq_distance shape failed.")
    KERNEL_CHECK_FALSE((pq_distance_tensor_shape->GetDims() == kPqDistanceDimNum), KERNEL_STATUS_PARAM_INVALID,
                       "Input pq_distance should be 2D, but got dim num[%d].", pq_distance_tensor_shape->GetDims())
    element_num_ = pq_distance_tensor_shape->GetDimSize(kElementDimIndex);
    batch_ = pq_distance_tensor_shape->GetDimSize(kBatchDimIndex);
    pq_distance_tensor_shape.reset();
    const int64_t element_num = element_num_;
    KERNEL_CHECK_FALSE(element_num > 0 && element_num <= std::numeric_limits<int32_t>::max(),
                       KERNEL_STATUS_PARAM_INVALID, "Invalid number of PQ distances.");

    KERNEL_CHECK_ERROR(ParseAndCheckAttr(ctx, element_num));

    auto grouped_extreme_shape = grouped_extreme_tensor_->GetTensorShape();
    KERNEL_CHECK_NULLPTR(grouped_extreme_shape, KERNEL_STATUS_PARAM_INVALID,
                         "Get input grouped_extreme_distance shape failed.")
    KERNEL_CHECK_FALSE((grouped_extreme_shape->GetDims() == kPqDistanceDimNum), KERNEL_STATUS_PARAM_INVALID,
                       "Input grouped_extreme_distance should be 2D, but got dim num[%d].",
                       grouped_extreme_shape->GetDims())

    grouped_extreme_shape.reset();
    const int64_t batch = batch_;
    KERNEL_CHECK_FALSE(batch >= 0 && batch <= std::numeric_limits<int64_t>::max() / element_num,
                       KERNEL_STATUS_PARAM_INVALID, "Invalid total number of PQ distances.");
    KERNEL_CHECK_ERROR(CheckBufferElementNum(batch, element_num));

    KERNEL_LOG_DEBUG("[%s] order[%s], is_min_heap_ is[%d], element_num is[%ld], group_size is[%d]", kTopKPQDistanceV2,
                     order_.c_str(), is_min_heap_, element_num, group_size_);
    return KERNEL_STATUS_OK;
}

uint32_t TopKPQDistanceV2CpuKernel::ParseAndCheckAttr(const CpuKernelContext& ctx, int64_t element_num)
{
    AttrValue* order = ctx.GetAttr("order");
    KERNEL_CHECK_NULLPTR(order, KERNEL_STATUS_PARAM_INVALID, "Get attr [order] failed.")
    order_ = order->GetString();
    KERNEL_CHECK_FALSE(((order_ == kOrderAsc) || (order_ == kOrderDes)), KERNEL_STATUS_PARAM_INVALID,
                       "order should be ASC or DES, but got [%s].", order_.c_str())
    // ASC keeps the k smallest values, so the heap root must hold the largest candidate to evict.
    is_min_heap_ = (order_ == kOrderAsc) ? false : true;

    AttrValue* k = ctx.GetAttr("k");
    KERNEL_CHECK_NULLPTR(k, KERNEL_STATUS_PARAM_INVALID, "Get attr [k] failed.")
    k_ = static_cast<int32_t>(k->GetInt());
    KERNEL_CHECK_FALSE((k_ > 0 && k_ <= element_num), KERNEL_STATUS_PARAM_INVALID,
                       "k should be in range (0, element_num], but got k[%d], element_num[%ld].", k_, element_num)

    AttrValue* group_size = ctx.GetAttr("group_size");
    KERNEL_CHECK_NULLPTR(group_size, KERNEL_STATUS_PARAM_INVALID, "Get attr [group_size] failed.")
    group_size_ = static_cast<int32_t>(group_size->GetInt());
    // group_size divides element_num / k below; keep the `== 0` check standalone so the div-by-zero static check
    // recognizes it as the guard, and reject negatives with a separate `< 0` check (a merged `<= 0` would no longer
    // match the recognized guard form).
    if (group_size_ == 0) {
        KERNEL_LOG_ERROR("[%s] group_size must not be 0.", kTopKPQDistanceV2);
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (group_size_ < 0) {
        KERNEL_LOG_ERROR("[%s] group_size should be greater than zero, but got group_size[%d].", kTopKPQDistanceV2,
                         group_size_);
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if ((element_num % static_cast<int64_t>(group_size_)) != 0) {
        KERNEL_LOG_ERROR(
            "[%s] element num should be an integer multiple of group size, but element_num is [%ld], group_size is "
            "[%d].",
            kTopKPQDistanceV2, element_num, group_size_);
        return KERNEL_STATUS_PARAM_INVALID;
    }
    extreme_size_ = static_cast<int32_t>(element_num / static_cast<int64_t>(group_size_));
    init_group_offset_ = k_ % group_size_;
    return KERNEL_STATUS_OK;
}

uint32_t TopKPQDistanceV2CpuKernel::CheckBufferElementNum(int64_t batch, int64_t element_num) const
{
    // Every shard walks pq_distance / grouped_extreme_distance and both outputs by batch, so the buffers must be
    // large enough for the whole batch before any parallel work starts.
    int64_t extreme_num_per_batch = static_cast<int64_t>(extreme_size_);
    KERNEL_CHECK_FALSE((pq_distance_tensor_->NumElements() >= batch * element_num), KERNEL_STATUS_PARAM_INVALID,
                       "Input pq_distance element num[%ld] is less than batch[%ld] * element_num[%ld].",
                       pq_distance_tensor_->NumElements(), batch, element_num)
    KERNEL_CHECK_FALSE((grouped_extreme_tensor_->NumElements() >= batch * extreme_num_per_batch),
                       KERNEL_STATUS_PARAM_INVALID,
                       "Input grouped_extreme_distance element num[%ld] is less than batch[%ld] * [%ld].",
                       grouped_extreme_tensor_->NumElements(), batch, extreme_num_per_batch)
    KERNEL_CHECK_FALSE((topk_distance_tensor_->NumElements() >= batch * static_cast<int64_t>(k_)),
                       KERNEL_STATUS_PARAM_INVALID,
                       "Output topk_distance element num[%ld] is less than batch[%ld] * k[%d].",
                       topk_distance_tensor_->NumElements(), batch, k_)
    KERNEL_CHECK_FALSE((topk_index_tensor_->NumElements() >= batch * static_cast<int64_t>(k_)),
                       KERNEL_STATUS_PARAM_INVALID,
                       "Output topk_index element num[%ld] is less than batch[%ld] * k[%d].",
                       topk_index_tensor_->NumElements(), batch, k_)
    if (batch != 0) {
        KERNEL_CHECK_NULLPTR(pq_distance_tensor_->GetData(), KERNEL_STATUS_PARAM_INVALID,
                             "Get data of input [pq_distance] failed.");
        KERNEL_CHECK_NULLPTR(grouped_extreme_tensor_->GetData(), KERNEL_STATUS_PARAM_INVALID,
                             "Get data of input [grouped_extreme_distance] failed.");
        KERNEL_CHECK_NULLPTR(topk_distance_tensor_->GetData(), KERNEL_STATUS_PARAM_INVALID,
                             "Get data of output [topk_distance] failed.");
        KERNEL_CHECK_NULLPTR(topk_index_tensor_->GetData(), KERNEL_STATUS_PARAM_INVALID,
                             "Get data of output [topk_index] failed.");
    }
    return KERNEL_STATUS_OK;
}

uint32_t TopKPQDistanceV2CpuKernel::CheckDataType() const
{
    // pq_distance, grouped_extreme_distance and topk_distance are all read/written through T.
    DataType pq_distance_type = pq_distance_tensor_->GetDataType();
    DataType grouped_extreme_type = grouped_extreme_tensor_->GetDataType();
    KERNEL_CHECK_FALSE((grouped_extreme_type == pq_distance_type), KERNEL_STATUS_PARAM_INVALID,
                       "Input grouped_extreme_distance type[%s] must be the same as pq_distance type[%s].",
                       DTypeStr(grouped_extreme_type).c_str(), DTypeStr(pq_distance_type).c_str())
    DataType topk_distance_type = topk_distance_tensor_->GetDataType();
    KERNEL_CHECK_FALSE((topk_distance_type == pq_distance_type), KERNEL_STATUS_PARAM_INVALID,
                       "Output topk_distance type[%s] must be the same as pq_distance type[%s].",
                       DTypeStr(topk_distance_type).c_str(), DTypeStr(pq_distance_type).c_str())
    DataType topk_index_type = topk_index_tensor_->GetDataType();
    KERNEL_CHECK_FALSE((topk_index_type == DT_INT32), KERNEL_STATUS_PARAM_INVALID,
                       "Output topk_index supports only DT_INT32, but got [%s].", DTypeStr(topk_index_type).c_str())

    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t TopKPQDistanceV2CpuKernel::DoCompute(const CpuKernelContext& ctx)
{
    KERNEL_CHECK_ERROR(CheckInputAndAttr(ctx));
    KERNEL_CHECK_ERROR(CheckDataType());

    const int64_t batch = batch_;
    if (batch == 0) {
        KERNEL_LOG_DEBUG("[%s] batch is zero, nothing to compute.", kTopKPQDistanceV2);
        return KERNEL_STATUS_OK;
    }

    std::atomic<bool> scratch_failed{false};
    auto sharder = [this, &scratch_failed](int64_t start, int64_t end) {
        if (!ComputeWithBlock<T>(start, end)) {
            scratch_failed.store(true, std::memory_order_relaxed);
        }
    };
    int64_t max_core_num = std::min(batch, static_cast<int64_t>(CpuKernelUtils::GetCPUNum(ctx)));
    if (max_core_num <= 0) {
        max_core_num = 1;
    }
    int64_t per_unit_size = CeilMultiple(batch, max_core_num);
    KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, batch, per_unit_size, sharder),
                        "[%s] parallel compute failed.", kTopKPQDistanceV2);
    KERNEL_CHECK_FALSE(!scratch_failed.load(std::memory_order_relaxed), KERNEL_STATUS_INNER_ERROR,
                       "[%s] failed to allocate scratch for %d group candidates.", kTopKPQDistanceV2,
                       std::min(k_, extreme_size_));
    return KERNEL_STATUS_OK;
}

template <typename T>
bool TopKPQDistanceV2CpuKernel::ComputeWithBlock(int64_t start, int64_t end) const
{
    if (static_cast<std::size_t>(k_) <= kSmallStackHeapCapacity) {
        ComputeWithBlockOnStack<T, kSmallStackHeapCapacity>(start, end);
        return true;
    }
    return ComputeWithOutputHeap<T>(start, end);
}

template <typename T>
void TopKPQDistanceV2CpuKernel::ComputeWithBlockBody(int64_t start, int64_t end, Item<T>* grp_extreme,
                                                     Item<T>* topk) const
{
    Tensor* pq_distance_tensor = pq_distance_tensor_;
    const int64_t element_num = element_num_;
    int64_t extreme_num_per_batch = static_cast<int64_t>(extreme_size_);

    const T* pq_distance_addr = static_cast<const T*>(pq_distance_tensor->GetData()) + start * element_num;
    const T* grouped_extreme_addr = static_cast<const T*>(grouped_extreme_tensor_->GetData()) +
                                    start * extreme_num_per_batch;
    T* output_topk_distance_addr = static_cast<T*>(topk_distance_tensor_->GetData()) + start * static_cast<int64_t>(k_);
    int32_t* output_topk_index_addr = static_cast<int32_t*>(topk_index_tensor_->GetData()) +
                                      start * static_cast<int64_t>(k_);

    for (int64_t i = start; i < end; i++) {
        InputsData<T> input_data;
        input_data.pq_distances = pq_distance_addr;
        input_data.grouped_extreme_distances = grouped_extreme_addr;

        GetGroupedDistanceTopKHeap(grp_extreme, input_data);
        GetDistanceTopKHeap(topk, grp_extreme, input_data);
        ProcessResultWithBlock(topk, output_topk_distance_addr, output_topk_index_addr);

        pq_distance_addr += element_num;
        grouped_extreme_addr += extreme_num_per_batch;
        output_topk_distance_addr += k_;
        output_topk_index_addr += k_;
    }
}

template <typename T, std::size_t StackCapacity>
void TopKPQDistanceV2CpuKernel::ComputeWithBlockOnStack(int64_t start, int64_t end) const
{
    // The selected capacity is a compile-time bound. It keeps normal k values on the stack without using a VLA.
    constexpr std::size_t heap_count = 2; // Group extremes and selected distances.
    std::array<Item<T>, heap_count * StackCapacity> heaps;
    ComputeWithBlockBody<T>(start, end, heaps.data(), heaps.data() + k_);
}

namespace {
template <typename T>
inline T HeapKey(T value)
{
    return value;
}

inline float HeapKey(Eigen::half value)
{
#if defined(__aarch64__)
    return static_cast<float>(*aicpu::PtrToPtr<const Eigen::half, const __fp16>(&value));
#else
    return static_cast<float>(value);
#endif
}

template <typename T>
bool ContainsNaN(const T* data, uint64_t count)
{
    return std::any_of(data, data + count, [](T value) { return value != value; });
}

#if defined(__aarch64__)
bool ContainsNaN(const float* data, uint64_t count)
{
    constexpr uint64_t lanes = sizeof(float32x4_t) / sizeof(float);
    uint32x4_t ordered = vdupq_n_u32(std::numeric_limits<uint32_t>::max());
    while (count >= lanes) {
        const float32x4_t values = vld1q_f32(data);
        ordered = vandq_u32(ordered, vceqq_f32(values, values));
        data += lanes;
        count -= lanes;
    }
    return vminvq_u32(ordered) == 0U || ContainsNaN<float>(data, count);
}

bool ContainsNaN(const Eigen::half* data, uint64_t count)
{
    constexpr uint64_t lanes = sizeof(uint16x8_t) / sizeof(uint16_t);
    constexpr uint16_t magnitude_mask = 0x7fffU;
    constexpr uint16_t infinity = 0x7c00U;
    uint16x8_t unordered = vdupq_n_u16(0U);
    while (count >= lanes) {
        const auto raw = aicpu::PtrToPtr<const Eigen::half, const __fp16>(data);
        const uint16x8_t magnitude = vandq_u16(vreinterpretq_u16_f16(vld1q_f16(raw)), vdupq_n_u16(magnitude_mask));
        unordered = vorrq_u16(unordered, vcgtq_u16(magnitude, vdupq_n_u16(infinity)));
        data += lanes;
        count -= lanes;
    }
    return vmaxvq_u16(unordered) != 0U || ContainsNaN<Eigen::half>(data, count);
}
#endif

template <bool Descending, typename T>
bool IsWorseTopKCandidate(T lhs, int32_t lhs_index, T rhs, int32_t rhs_index)
{
    const auto left = HeapKey(lhs);
    const auto right = HeapKey(rhs);
    if (left == right) {
        return lhs_index > rhs_index;
    }
    return Descending ? left < right : left > right;
}

template <bool Descending, typename T>
void SiftOutputHeap(T* values, int32_t* indices, uint32_t root, uint32_t count)
{
    const auto value = values[root];
    const auto index = indices[root];
    constexpr uint32_t children_per_node = 2;
    for (uint32_t child = children_per_node * root + 1U; child < count; child = children_per_node * root + 1U) {
        const uint32_t right = child + 1U;
        if (right < count &&
            IsWorseTopKCandidate<Descending>(values[right], indices[right], values[child], indices[child])) {
            child = right;
        }
        if (!IsWorseTopKCandidate<Descending>(values[child], indices[child], value, index)) {
            break;
        }
        values[root] = values[child];
        indices[root] = indices[child];
        root = child;
    }
    values[root] = value;
    indices[root] = index;
}

template <bool Descending, typename T>
void SortOutputHeap(const T* row, T* values, int32_t* indices, uint32_t count)
{
    const auto compare = [row](int32_t left, int32_t right) {
        return IsWorseTopKCandidate<Descending>(row[right], right, row[left], left);
    };
    std::sort(indices, indices + count, compare);
    std::transform(indices, indices + count, values, [row](int32_t index) { return row[index]; });
}

template <bool Descending, typename T>
bool LegacySkip(T value, T root)
{
    return Descending ? HeapKey(value) <= HeapKey(root) : HeapKey(value) >= HeapKey(root);
}

template <bool Descending, typename T>
void SiftLegacyOutputHeap(T* values, int32_t* indices, uint32_t root, uint32_t count)
{
    if (root >= count) {
        return;
    }
    constexpr uint32_t children_per_node = 2;
    const auto value = values[root];
    const auto index = indices[root];
    for (uint32_t child = children_per_node * root + 1U; child < count; child = children_per_node * root + 1U) {
        const uint32_t right = child + 1U;
        if (right < count && (Descending ? HeapKey(values[child]) > HeapKey(values[right]) :
                                           HeapKey(values[child]) < HeapKey(values[right]))) {
            child = right;
        }
        if (LegacySkip<Descending>(value, values[child])) {
            break;
        }
        values[root] = values[child];
        indices[root] = indices[child];
        root = child;
    }
    values[root] = value;
    indices[root] = index;
}

template <bool Descending, typename T>
void BuildLegacyOutputHeap(T* values, int32_t* indices, uint32_t count)
{
    for (uint32_t i = count >> 1; i > 0; --i) {
        SiftLegacyOutputHeap<Descending>(values, indices, i - 1, count);
    }
}

template <bool Descending, typename T>
void SortLegacyOutputHeap(T* values, int32_t* indices, uint32_t count)
{
    for (uint32_t last = count - 1; last > 0; --last) {
        std::swap(values[0], values[last]);
        std::swap(indices[0], indices[last]);
        SiftLegacyOutputHeap<Descending>(values, indices, 0, last);
    }
}

template <std::size_t Bytes>
void StoreGroupIndex(unsigned char* address, uint32_t index)
{
    for (std::size_t byte = 0; byte < Bytes; ++byte) {
        address[byte] = static_cast<unsigned char>(index >> (byte * kBitsPerByte));
    }
}

template <std::size_t Bytes>
uint32_t LoadGroupIndex(const unsigned char* address)
{
    uint32_t index = 0;
    for (std::size_t byte = 0; byte < Bytes; ++byte) {
        index |= static_cast<uint32_t>(address[byte]) << (byte * kBitsPerByte);
    }
    return index;
}

template <bool Descending, typename T>
void SiftLegacyIndices(const T* scores, int32_t* indices, uint32_t root, uint32_t count)
{
    const int32_t index = indices[root];
    const auto key = HeapKey(scores[index]);
    constexpr uint32_t children_per_node = 2;
    for (uint32_t child = children_per_node * root + 1U; child < count; child = children_per_node * root + 1U) {
        const uint32_t right = child + 1U;
        auto child_key = HeapKey(scores[indices[child]]);
        if (right < count) {
            const auto right_key = HeapKey(scores[indices[right]]);
            if (Descending ? child_key > right_key : child_key < right_key) {
                child = right;
                child_key = right_key;
            }
        }
        if (Descending ? key <= child_key : key >= child_key) {
            break;
        }
        indices[root] = indices[child];
        root = child;
    }
    indices[root] = index;
}

template <bool Descending, typename T>
void BuildLegacyIndices(const T* scores, int32_t* indices, uint32_t count)
{
    for (uint32_t i = count >> 1; i > 0; --i) {
        SiftLegacyIndices<Descending>(scores, indices, i - 1, count);
    }
}

template <bool Descending, typename T>
void SortLegacyIndices(const T* scores, int32_t* indices, uint32_t count)
{
    for (uint32_t last = count - 1; last > 0; --last) {
        std::swap(indices[0], indices[last]);
        SiftLegacyIndices<Descending>(scores, indices, 0, last);
    }
}

template <bool Descending, typename T>
void SelectLegacyGroupsInOutputs(const T* extremes, T* values, int32_t* indices, uint32_t count, uint32_t extreme_count)
{
    for (uint32_t i = 0; i < count; ++i) {
        values[i] = extremes[i];
        indices[i] = static_cast<int32_t>(i);
    }
    BuildLegacyOutputHeap<Descending>(values, indices, count);
    auto root = HeapKey(values[0]);
    for (uint32_t i = count; i < extreme_count; ++i) {
        const T value = extremes[i];
        const auto key = HeapKey(value);
        if (Descending ? root > key : root < key) {
            continue;
        }
        values[0] = value;
        indices[0] = static_cast<int32_t>(i);
        SiftLegacyOutputHeap<Descending>(values, indices, 0, count);
        root = HeapKey(values[0]);
    }
    SortLegacyOutputHeap<Descending>(values, indices, count);
}

void FillInitialCandidateIndices(int32_t* indices, uint32_t count, uint32_t group_span, uint32_t first_pending_group)
{
    uint32_t end = count;
    // Work backwards so expanding a group leaves the preceding group indices available.
    for (uint32_t next_group = first_pending_group + 1U; next_group > 0; --next_group) {
        const uint32_t group = next_group - 1U;
        const uint32_t first = group * group_span;
        // With no partial group, the pending group starts after the initial candidates.
        if (first == end) {
            continue;
        }
        const uint32_t source = static_cast<uint32_t>(indices[group]) * group_span;
        for (uint32_t i = first; i < end; ++i) {
            indices[i] = static_cast<int32_t>(source + (i - first));
        }
        end = first;
    }
}
} // namespace

template <bool Descending, typename T>
void TopKPQDistanceV2CpuKernel::ComputeOutputHeapRow(const T* row, const T* extremes, T* values, int32_t* indices) const
{
    const auto count = static_cast<uint32_t>(k_);
    for (uint32_t i = 0; i < count; ++i) {
        values[i] = row[i];
        indices[i] = static_cast<int32_t>(i);
    }
    for (uint32_t i = count >> 1; i > 0; --i) {
        SiftOutputHeap<Descending>(values, indices, i - 1, count);
    }
    const auto group_size = static_cast<uint32_t>(group_size_);
    if (group_size == 0U) {
        return;
    }
    for (uint32_t group = count / group_size; group < static_cast<uint32_t>(extreme_size_); ++group) {
        const uint32_t group_start = group * group_size;
        const uint32_t end = group_start + group_size;
        // All unvisited indices are greater, so equal scores cannot displace the heap root.
        auto root = HeapKey(values[0]);
        const auto extreme = HeapKey(extremes[group]);
        if (!(Descending ? extreme > root : extreme < root)) {
            continue;
        }
        for (uint32_t i = std::max(group_start, count); i < end; ++i) {
            const auto value = HeapKey(row[i]);
            if (Descending ? value > root : value < root) {
                values[0] = row[i];
                indices[0] = static_cast<int32_t>(i);
                SiftOutputHeap<Descending>(values, indices, 0, count);
                root = HeapKey(values[0]);
            }
        }
    }
    SortOutputHeap<Descending>(row, values, indices, count);
}

template <typename T>
int32_t TopKPQDistanceV2CpuKernel::InitGroupedOutput(const T* row, const Item<T>* groups, T* values,
                                                     int32_t* indices) const
{
    const int32_t group_count = std::min(k_, extreme_size_);
    const auto count = static_cast<uint32_t>(k_);
    const auto group_span = static_cast<uint32_t>(group_size_);
    uint32_t filled = 0;
    int32_t group = 0;
    for (; group < group_count && filled < count; ++group) {
        const uint32_t start = static_cast<uint32_t>(groups[group].idx) * group_span;
        const uint32_t copied = std::min(group_span, count - filled);
        for (uint32_t offset = 0; offset < copied; ++offset) {
            values[filled] = row[start + offset];
            indices[filled] = static_cast<int32_t>(start + offset);
            ++filled;
        }
        if (copied < group_span) {
            break;
        }
    }
    return group;
}

template <bool Descending, typename T>
bool TopKPQDistanceV2CpuKernel::SortGroupedOutput(const T* row, const T* extremes, T* values, int32_t* indices) const
{
    const auto cutoff = HeapKey(values[0]);
    const auto count = static_cast<uint32_t>(k_);
    const auto group_span = static_cast<uint32_t>(group_size_);
    // Keep scores strictly beyond the cutoff and select boundary ties in input order.
    uint32_t filled = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (HeapKey(values[i]) != cutoff) {
            indices[filled++] = indices[i];
        }
    }
    for (uint32_t group = 0; group < static_cast<uint32_t>(extreme_size_) && filled < count; ++group) {
        const auto extreme = HeapKey(extremes[group]);
        if (Descending ? extreme < cutoff : extreme > cutoff) {
            continue;
        }
        const uint32_t end = (group + 1U) * group_span;
        for (uint32_t index = group * group_span; index < end && filled < count; ++index) {
            if (HeapKey(row[index]) == cutoff) {
                indices[filled++] = static_cast<int32_t>(index);
            }
        }
    }
    if (filled != count) {
        return false;
    }
    SortOutputHeap<Descending>(row, values, indices, count);
    return true;
}

template <bool Descending, typename T>
__attribute__((noinline)) bool TopKPQDistanceV2CpuKernel::ComputeGroupedOutputHeapRow(const T* row, const T* extremes,
                                                                                      T* values, int32_t* indices,
                                                                                      Item<T>* groups,
                                                                                      bool preserve_legacy_order) const
{
    const int32_t group_count = std::min(k_, extreme_size_);
    GetGroupedDistanceTopKHeap(groups, InputsData<T>{row, extremes});
    const auto count = static_cast<uint32_t>(k_);
    const auto group_span = static_cast<uint32_t>(group_size_);
    int32_t group = InitGroupedOutput(row, groups, values, indices);
    bool has_nan = preserve_legacy_order || ContainsNaN(values, count);
    BuildLegacyOutputHeap<Descending>(values, indices, count);
    uint32_t offset = static_cast<uint32_t>(init_group_offset_);
    for (; group < group_count; ++group, offset = 0U) {
        if (LegacySkip<Descending>(groups[group].val, values[0])) {
            continue;
        }
        const uint32_t start = static_cast<uint32_t>(groups[group].idx) * group_span;
        for (; offset < group_span; ++offset) {
            const uint32_t index = start + offset;
            const auto value = row[index];
            if (LegacySkip<Descending>(value, values[0])) {
                continue;
            }
            // An unordered comparison cannot skip a NaN, so only replacements need this check.
            const auto key = HeapKey(value);
            has_nan = has_nan || key != key;
            values[0] = value;
            indices[0] = static_cast<int32_t>(index);
            SiftLegacyOutputHeap<Descending>(values, indices, 0, count);
        }
    }
    if (!has_nan) {
        return SortGroupedOutput<Descending>(row, extremes, values, indices);
    }
    SortLegacyOutputHeap<Descending>(values, indices, count);
    return true;
}

template <typename T>
bool TopKPQDistanceV2CpuKernel::ComputeWithOutputHeap(int64_t start, int64_t end) const
{
    const auto* pq_distance = static_cast<const T*>(pq_distance_tensor_->GetData());
    const auto* grouped_extremes = static_cast<const T*>(grouped_extreme_tensor_->GetData());
    auto* values = static_cast<T*>(topk_distance_tensor_->GetData());
    auto* indices = static_cast<int32_t*>(topk_index_tensor_->GetData());
    constexpr int32_t min_pruning_group_size = 64;
    constexpr int32_t min_wide_row_elements = 64 * 1024;
    constexpr int32_t min_wide_row_group_size = 8;
    const bool can_prune_wide_row = element_num_ >= min_wide_row_elements && group_size_ >= min_wide_row_group_size &&
                                    extreme_size_ >= k_;
    const auto group_count = static_cast<std::size_t>(std::min(k_, extreme_size_));
    const bool use_group_pruning = group_count <= kMaxGroupStackCapacity &&
                                   std::is_floating_point<decltype(HeapKey(T{}))>::value &&
                                   (group_size_ >= min_pruning_group_size || can_prune_wide_row);
    std::unique_ptr<uint32_t[]> overflow;
    for (int64_t row = start; row < end; ++row) {
        const int64_t output_start = row * k_;
        const auto* distances = pq_distance + row * element_num_;
        const auto* extremes = grouped_extremes + row * extreme_size_;
        const bool has_nan = (!use_group_pruning && ContainsNaN(distances, static_cast<uint64_t>(element_num_))) ||
                             ContainsNaN(extremes, static_cast<uint64_t>(extreme_size_));
        if (use_group_pruning || has_nan) {
            const bool completed = is_min_heap_ ?
                                       ComputeGroupedWithScratch<true>(distances, extremes, values + output_start,
                                                                       indices + output_start, has_nan, overflow) :
                                       ComputeGroupedWithScratch<false>(distances, extremes, values + output_start,
                                                                        indices + output_start, has_nan, overflow);
            if (!completed) {
                return false;
            }
        } else {
            if (is_min_heap_) {
                ComputeOutputHeapRow<true>(distances, extremes, values + output_start, indices + output_start);
            } else {
                ComputeOutputHeapRow<false>(distances, extremes, values + output_start, indices + output_start);
            }
        }
    }
    return true;
}

template <bool Descending, typename T>
bool TopKPQDistanceV2CpuKernel::ComputeGroupedWithScratch(const T* row, const T* extremes, T* values, int32_t* indices,
                                                          bool preserve_legacy_order,
                                                          std::unique_ptr<uint32_t[]>& overflow) const
{
    const auto group_count = static_cast<std::size_t>(std::min(k_, extreme_size_));
    if (group_count > kMaxGroupStackCapacity) {
        return ComputeLargeGroupsInOutput<Descending>(row, extremes, values, indices, overflow);
    }
    const auto compute = [this, row, extremes, values, indices, preserve_legacy_order](Item<T>* groups) {
        if (!ComputeGroupedOutputHeapRow<Descending>(row, extremes, values, indices, groups, preserve_legacy_order)) {
            // If the summaries do not cover the cutoff ties, use the original heap result.
            ComputeGroupedOutputHeapRow<Descending>(row, extremes, values, indices, groups, true);
        }
    };
    return GroupScratch<kMinGroupStackCapacity, kMaxGroupStackCapacity, Item<T>>::Run(group_count, nullptr, compute);
}

template <bool Descending, typename T>
bool TopKPQDistanceV2CpuKernel::ComputeLargeGroupsInOutput(const T* row, const T* extremes, T* values, int32_t* indices,
                                                           std::unique_ptr<uint32_t[]>& overflow) const
{
    const auto group_span = static_cast<uint32_t>(group_size_);
    if (group_span == 0U) {
        return false;
    }
    const auto count = static_cast<uint32_t>(k_);
    const uint32_t first_pending_group = count / group_span;
    constexpr uint32_t max_uint16_group_count = static_cast<uint32_t>(std::numeric_limits<uint16_t>::max()) + 1U;
    constexpr uint32_t max_packed_group_count = 1U << (kPackedGroupIndexBytes * kBitsPerByte);
    const auto extreme_count = static_cast<uint32_t>(extreme_size_);
    if (extreme_count <= max_uint16_group_count) {
        return ComputeIndexedWithScratch<Descending, sizeof(uint16_t)>(row, extremes, values, indices,
                                                                       first_pending_group, overflow);
    }
    if (extreme_count <= max_packed_group_count) {
        return ComputeIndexedWithScratch<Descending, kPackedGroupIndexBytes>(row, extremes, values, indices,
                                                                             first_pending_group, overflow);
    }
    return ComputeIndexedWithScratch<Descending, sizeof(uint32_t)>(row, extremes, values, indices, first_pending_group,
                                                                   overflow);
}

template <bool Descending, std::size_t IndexBytes, typename T>
bool TopKPQDistanceV2CpuKernel::ComputeIndexedWithScratch(const T* row, const T* extremes, T* values, int32_t* indices,
                                                          uint32_t first_pending_group,
                                                          std::unique_ptr<uint32_t[]>& overflow) const
{
    static_assert(IndexBytes > 0 && IndexBytes <= sizeof(uint32_t), "Invalid packed group index width.");
    const auto pending_count = static_cast<std::size_t>(std::min(k_, extreme_size_)) - first_pending_group;
    const auto value_bytes = static_cast<std::size_t>(k_) * sizeof(T);
    const auto packed_groups = static_cast<uint32_t>(std::min(pending_count, value_bytes / IndexBytes));
    const auto compute = [this, row, extremes, values, indices, first_pending_group, packed_groups](uint32_t* spill) {
        const auto count = static_cast<std::size_t>(k_);
        const bool use_score_cache = (std::is_same<T, Eigen::half>::value && spill != nullptr) ||
                                     (std::is_same<T, float>::value && IndexBytes == kPackedGroupIndexBytes);
        if (use_score_cache) {
            const auto with_scores = [this, row, extremes, values, indices, first_pending_group, packed_groups,
                                      spill](T* scores) {
                ComputeIndexedGroupRow<Descending, IndexBytes, true>(row, extremes, values, indices,
                                                                     first_pending_group, packed_groups, spill, scores);
            };
            std::unique_ptr<T[]> large_scores;
            if (GroupScratch<kMinGroupStackCapacity, kMaxCachedDistanceCapacity, T>::Run(count, &large_scores,
                                                                                         with_scores)) {
                return;
            }
        }
        ComputeIndexedGroupRow<Descending, IndexBytes, false>(row, extremes, values, indices, first_pending_group,
                                                              packed_groups, spill, static_cast<T*>(nullptr));
    };
    if (pending_count == packed_groups) {
        compute(nullptr);
        return true;
    }
    return GroupScratch<kMinGroupStackCapacity, kMaxGroupIndexStackCapacity, uint32_t>::Run(
        pending_count - packed_groups, &overflow, compute);
}

template <bool Descending, std::size_t IndexBytes, bool CacheScores, typename T>
void TopKPQDistanceV2CpuKernel::ComputeIndexedGroupRow(const T* row, const T* extremes, T* values, int32_t* indices,
                                                       uint32_t first_pending_group, uint32_t packed_groups,
                                                       uint32_t* overflow, T* scores) const
{
    const auto group_count = static_cast<uint32_t>(std::min(k_, extreme_size_));
    const auto group_span = static_cast<uint32_t>(group_size_);
    const auto count = static_cast<uint32_t>(k_);
    SelectLegacyGroupsInOutputs<Descending>(extremes, values, indices, group_count,
                                            static_cast<uint32_t>(extreme_size_));
    // The candidate heap holds indices, so the distance output is free until the final gather.
    auto* storage = aicpu::PtrToPtr<T, unsigned char>(values);
    const uint32_t pending_count = group_count - first_pending_group;
    for (uint32_t i = 0; i < pending_count; ++i) {
        const auto group = static_cast<uint32_t>(indices[first_pending_group + i]);
        if (i < packed_groups) {
            StoreGroupIndex<IndexBytes>(storage + static_cast<std::size_t>(i) * IndexBytes, group);
        } else {
            overflow[i - packed_groups] = group;
        }
    }
    FillInitialCandidateIndices(indices, count, group_span, first_pending_group);
    if (CacheScores) {
        std::transform(indices, indices + count, scores, [row](int32_t index) { return row[index]; });
        BuildLegacyOutputHeap<Descending>(scores, indices, count);
    } else {
        BuildLegacyIndices<Descending>(row, indices, count);
    }
    UpdateIndexedCandidates<Descending, IndexBytes, CacheScores>(row, extremes, values, indices, pending_count,
                                                                 packed_groups, overflow, scores);
}

template <bool Descending, std::size_t IndexBytes, bool CacheScores, typename T>
void TopKPQDistanceV2CpuKernel::UpdateIndexedCandidates(const T* row, const T* extremes, T* values, int32_t* indices,
                                                        uint32_t pending_count, uint32_t packed_groups,
                                                        const uint32_t* overflow, T* scores) const
{
    const auto* storage = aicpu::PtrToPtr<T, unsigned char>(values);
    const auto group_span = static_cast<uint32_t>(group_size_);
    const auto count = static_cast<uint32_t>(k_);
    uint32_t offset = static_cast<uint32_t>(init_group_offset_);
    for (uint32_t i = 0; i < pending_count; ++i, offset = 0U) {
        const uint32_t group = i < packed_groups ?
                                   LoadGroupIndex<IndexBytes>(storage + static_cast<std::size_t>(i) * IndexBytes) :
                                   overflow[i - packed_groups];
        auto root = HeapKey(CacheScores ? scores[0] : row[indices[0]]);
        const auto extreme = HeapKey(extremes[group]);
        if (Descending ? extreme <= root : extreme >= root) {
            continue;
        }
        const uint32_t start = group * group_span;
        for (; offset < group_span; ++offset) {
            const uint32_t index = start + offset;
            const T candidate = row[index];
            const auto key = HeapKey(candidate);
            if (Descending ? key <= root : key >= root) {
                continue;
            }
            indices[0] = static_cast<int32_t>(index);
            if (CacheScores) {
                scores[0] = candidate;
                SiftLegacyOutputHeap<Descending>(scores, indices, 0, count);
                root = HeapKey(scores[0]);
            } else {
                SiftLegacyIndices<Descending>(row, indices, 0, count);
                root = HeapKey(row[indices[0]]);
            }
        }
    }
    if (CacheScores) {
        SortLegacyOutputHeap<Descending>(scores, indices, count);
        std::copy(scores, scores + count, values);
    } else {
        SortLegacyIndices<Descending>(row, indices, count);
        std::transform(indices, indices + count, values, [row](int32_t index) { return row[index]; });
    }
}

template <typename T>
void TopKPQDistanceV2CpuKernel::ProcessResultWithBlock(Item<T> topk_ptr[], T* topk_distance_ptr,
                                                       int32_t* topk_index_ptr) const
{
    // Popping the heap yields the extremes in reverse, so fill the output back to front.
    for (int32_t i = k_; i > 0; i--) {
        Item<T> res;
        PopHeap<T>(topk_ptr, i, &res);
        topk_distance_ptr[i - 1] = res.val;
        topk_index_ptr[i - 1] = res.idx;
    }
}

template <typename T>
void TopKPQDistanceV2CpuKernel::InitTopKHeap(int32_t& group_idx, Item<T> topk_ptr[], const Item<T> grp_extreme_ptr[],
                                             const InputsData<T>& inputs_data) const
{
    const T* ptr = inputs_data.pq_distances;
    int32_t cnt = 0;
    for (; group_idx < k_ && cnt < k_; group_idx++) {
        int32_t idx = grp_extreme_ptr[group_idx].idx * group_size_;
        const T* itemvalptr = ptr + idx;
        for (int32_t index = 0; index < group_size_; index++, cnt++) {
            if (cnt == k_) {
                return;
            }
            topk_ptr[cnt] = {itemvalptr[index], idx + index};
        }
    }
}

template <typename T>
void TopKPQDistanceV2CpuKernel::GetDistanceTopKHeap(Item<T> topk_ptr[], const Item<T> grp_extreme_ptr[],
                                                    const InputsData<T>& inputs_data) const
{
    int32_t group_idx = 0;
    const T* ptr = inputs_data.pq_distances;
    InitTopKHeap(group_idx, topk_ptr, grp_extreme_ptr, inputs_data);
    MakeHeap(topk_ptr, k_);
    // Offset inside the group that InitTopKHeap stopped at.
    int32_t index = init_group_offset_;
    int32_t size = std::min(k_, extreme_size_);
    for (; group_idx < size; group_idx++, index = 0) {
        if (is_min_heap_) {
            if (grp_extreme_ptr[group_idx].val <= topk_ptr[0].val) {
                continue;
            }
        } else if (grp_extreme_ptr[group_idx].val >= topk_ptr[0].val) {
            continue;
        }
        int32_t idx = grp_extreme_ptr[group_idx].idx * group_size_;
        const T* itemvalptr = ptr + idx;
        for (; index < group_size_; index++) {
            const T& itemval = itemvalptr[index];
            if (is_min_heap_) {
                if (itemval <= topk_ptr[0].val) {
                    continue;
                }
            } else if (itemval >= topk_ptr[0].val) {
                continue;
            }
            topk_ptr[0] = {itemval, idx + index};
            HeapFixdown(topk_ptr, 0, k_);
        }
    }
}

template <typename T>
void TopKPQDistanceV2CpuKernel::GetGroupedDistanceTopKHeap(Item<T> grp_extreme_ptr[],
                                                           const InputsData<T>& input_data) const
{
    const T* ptr = input_data.grouped_extreme_distances;
    int32_t size = std::min(k_, extreme_size_);
    // idx points at the position inside grouped_extreme_distances.
    int32_t idx = 0;
    InitGrpExtreme<T>(grp_extreme_ptr, input_data, size, idx);
    MakeHeap(grp_extreme_ptr, size);
    auto root = HeapKey(grp_extreme_ptr[0].val);
    const auto extreme_count = static_cast<uint32_t>(extreme_size_);
    for (uint32_t i = static_cast<uint32_t>(idx); i < extreme_count; ++i) {
        T temp = ptr[i];
        const auto value = HeapKey(temp);
        if (is_min_heap_ ? root > value : root < value) {
            continue;
        }
        grp_extreme_ptr[0] = {temp, static_cast<int32_t>(i)};
        HeapFixdown(grp_extreme_ptr, 0, size);
        root = HeapKey(grp_extreme_ptr[0].val);
    }
    SortHeap(grp_extreme_ptr, size);
}

template <typename T>
void TopKPQDistanceV2CpuKernel::InitGrpExtreme(Item<T> grp_extreme_ptr[], const InputsData<T>& input_data, int32_t size,
                                               int32_t& idx) const
{
    int32_t n = 0;
    const T* ptr = input_data.grouped_extreme_distances;
    for (; idx < size; idx++, n++) {
        grp_extreme_ptr[n] = {ptr[idx], idx};
    }
}

template <typename T>
void TopKPQDistanceV2CpuKernel::MakeHeap(Item<T> arr_ptr[], const int32_t n) const
{
    for (int32_t i = static_cast<int32_t>(static_cast<uint32_t>(n) >> 1) - 1; i >= 0; i--) {
        HeapFixdown(arr_ptr, i, n);
    }
}

template <typename T>
void TopKPQDistanceV2CpuKernel::PopHeap(Item<T> arr_ptr[], const int32_t n, Item<T>* const res) const
{
    *res = arr_ptr[0];
    arr_ptr[0] = arr_ptr[n - 1];
    HeapFixdown(arr_ptr, 0, n - 1);
}

template <typename T>
inline void TopKPQDistanceV2CpuKernel::HeapFixdown(Item<T> a[], const int32_t index, const int32_t n) const
{
    uint32_t i = static_cast<uint32_t>(index);
    const uint32_t size = static_cast<uint32_t>(n);
    Item<T> temp = a[i];

    uint32_t j = 2U * i + 1U;
    while (j < size) {
        if (is_min_heap_) {
            if (j + 1U < size && a[j].val > a[j + 1].val) {
                j++;
            }
            if (a[j].val >= temp.val) {
                break;
            }
        } else {
            if (j + 1U < size && a[j].val < a[j + 1].val) {
                j++;
            }
            if (a[j].val <= temp.val) {
                break;
            }
        }

        a[i] = a[j];
        i = j;
        j = 2U * i + 1U;
    }
    a[i] = temp;
}

template <typename T>
void TopKPQDistanceV2CpuKernel::SortHeap(Item<T> arr_ptr[], const int32_t n) const
{
    for (int32_t i = n - 1; i >= 0; i--) {
        Item<T> temp = arr_ptr[0];
        arr_ptr[0] = arr_ptr[i];
        arr_ptr[i] = temp;
        HeapFixdown(arr_ptr, 0, i);
    }
}

OPS_MATH_REGISTER_CPU_KERNELV2(kTopKPQDistanceV2, TopKPQDistanceV2CpuKernel);
} // namespace aicpu
