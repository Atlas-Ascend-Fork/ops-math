/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING, BUT NOT LIMITED TO, NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TOP_K_DEEP_SELECT_CAPACITY_H
#define TOP_K_DEEP_SELECT_CAPACITY_H

namespace topkV2 {
inline constexpr uint32_t TOPK_KIB_BYTES = 1024U;
inline constexpr uint32_t TOPK_FILTER_STAGE_KIB = 32U;
inline constexpr uint32_t TOPK_UINT8_RAW_KIB = 96U;
inline constexpr uint32_t TOPK_RESIDENT_STATE_EXTRA_WORDS = 64U;
inline constexpr uint32_t TOPK_RESIDENT_SORT_FIXED_BYTES = 512U;
inline constexpr uint32_t TOPK_RESIDENT_SORT_BYTES_PER_SLOT = 11U;
inline constexpr uint32_t TOPK_SINGLE_RUN_ALIGNMENT = 64U;
inline constexpr uint32_t TOPK_NARROW_PAGE_KIB = 16U;
inline constexpr uint32_t TOPK_DEFAULT_PAGE_KIB = 8U;
inline constexpr uint32_t TOPK_WIDE_PAGE_ALIGNMENT = 4096U;
inline constexpr uint32_t TOPK_MIN_WIDE_MERGE_CAPACITY = 64U;
inline constexpr uint32_t TOPK_INITIAL_TILE = 1U;

// 单核和多核分片共用相同的 K 档位，分片长度不参与选档。
TOPK_INPUT_SELECT_CONSTEXPR DeepSelectPageTier DeepSelectFilterTier(uint32_t k)
{
    using namespace page_tier;
    return k <= SMALL.maxK ? SMALL : (k <= MEDIUM.maxK ? MEDIUM : LARGE);
}

TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectMultiCoreWorkspaceBytes(uint32_t valueBytes, uint32_t lanes)
{
    return (lanes * TOPK_DEEP_SELECT_MULTI_CORE_SLOTS + valueBytes * TOPK_DEEP_SELECT_MULTI_CORE_BINS) *
           sizeof(uint32_t);
}

inline constexpr uint32_t TOPK_DEEP_SELECT_FILTER_STAGE_BYTES = TOPK_FILTER_STAGE_KIB * TOPK_KIB_BYTES;

TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectMultiCoreRawBytes(uint32_t valueBytes)
{
    return valueBytes == sizeof(uint8_t) ? TOPK_UINT8_RAW_KIB * TOPK_KIB_BYTES : TOPK_DEEP_SELECT_MULTI_CORE_RAW_BYTES;
}

// 两阶段筛选向下对齐普通分片，末核接收余量。Host 按最大分片校验 UB 容量。
TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectCandidateShardSize(uint32_t n, uint32_t lanes)
{
    return n / lanes / TOPK_DEEP_SELECT_MULTI_CORE_ALIGN * TOPK_DEEP_SELECT_MULTI_CORE_ALIGN;
}

// 局部值和 uint32_t 行内索引均按 32 字节写回。多选真实候选，合并时再取原始 K 项。
TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectShardK(uint32_t k, uint32_t valueBytes)
{
    const uint32_t alignment = TOPK_ALIGNMENT_BYTES / (valueBytes < sizeof(uint32_t) ? valueBytes : sizeof(uint32_t));
    return (k + alignment - 1) / alignment * alignment;
}

TOPK_INPUT_SELECT_CONSTEXPR uint64_t DeepSelectShardRowBytes(uint32_t shardK, uint32_t lanes, uint32_t valueBytes)
{
    return uint64_t(lanes) * shardK * (valueBytes + sizeof(uint32_t));
}

TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectMultiCoreShardSize(uint32_t n, uint32_t lanes)
{
    const uint32_t group = lanes * TOPK_DEEP_SELECT_MULTI_CORE_ALIGN;
    return (n + group - 1) / group * TOPK_DEEP_SELECT_MULTI_CORE_ALIGN;
}

// UB 数组按整向量补齐，覆盖 BF16 每次加载 128 项的场景。
TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectVectorSlots(uint32_t elements)
{
    return (elements + VECTOR_B16_LANES - 1U) / VECTOR_B16_LANES * VECTOR_B16_LANES;
}

inline constexpr uint32_t TOPK_RESIDENT_STATE_WORDS = TOPK_DEEP_SELECT_RADIX_BINS + TOPK_RESIDENT_STATE_EXTRA_WORDS;
TOPK_INPUT_SELECT_CONSTEXPR uint64_t DeepSelectResidentBytes(uint32_t n, uint32_t k, uint32_t valueBytes,
                                                             uint32_t indexBytes)
{
    const uint64_t row = DeepSelectVectorSlots(n);
    const uint64_t output = DeepSelectVectorSlots(k);
    const uint64_t compact = valueBytes == sizeof(uint32_t) ?
                                 DeepSelectVectorSlots(n / TOPK_TWO_FACTOR) * uint64_t(valueBytes) :
                                 0U;
    return row * (valueBytes + sizeof(uint32_t)) + output * (valueBytes + indexBytes) +
           TOPK_RESIDENT_STATE_WORDS * sizeof(uint32_t) + compact;
}

// 基数排序临时空间包含 512 字节桶表，每个槽另占 1 + 2 + 4 + 4 字节。
TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectResidentSortTemp(uint32_t slots)
{
    return TOPK_RESIDENT_SORT_FIXED_BYTES + TOPK_RESIDENT_SORT_BYTES_PER_SLOT * slots;
}

// 驻留排序复用整行缓冲区，依次放置源键、目标键、排列索引和排序临时区。
TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectKeySortBytes(uint32_t slots, uint32_t keyBytes)
{
    return slots * (TOPK_TWO_FACTOR * keyBytes + sizeof(uint32_t)) + DeepSelectResidentSortTemp(slots);
}

// Host 和 Kernel 按相同的对齐粒度和临时空间判断整行能否驻留。
TOPK_INPUT_SELECT_CONSTEXPR bool DeepSelectFitsResident(uint32_t n, uint32_t k, uint32_t valueBytes,
                                                        uint32_t indexBytes, bool nativeInt32Sort, bool sorted)
{
    if (n > TOPK_DEEP_SELECT_UB_BYTES / (valueBytes + sizeof(uint32_t))) {
        return false;
    }
    const uint64_t bytes = DeepSelectResidentBytes(n, k, valueBytes, indexBytes);
    if (!sorted || bytes > TOPK_DEEP_SELECT_UB_BYTES) {
        return bytes <= TOPK_DEEP_SELECT_UB_BYTES;
    }
    const uint32_t output = DeepSelectVectorSlots(k);
    const uint32_t temp = DeepSelectResidentSortTemp(output);
    if (valueBytes == sizeof(uint8_t) || valueBytes == sizeof(uint64_t) || nativeInt32Sort) {
        // 排列索引和排序临时区放在选择状态之后。INT32 还可复用已完成压缩的输入区。
        const uint64_t compactBytes = nativeInt32Sort ?
                                          DeepSelectVectorSlots(n / TOPK_TWO_FACTOR) * uint64_t(valueBytes) :
                                          0U;
        return bytes - compactBytes + output * sizeof(uint32_t) + temp <= TOPK_DEEP_SELECT_UB_BYTES;
    }
    const uint32_t row = DeepSelectVectorSlots(n);
    // 16 位排序的结果、排列、临时区和原位置共需 21S + 512 字节，沿用 23S + 512 的保守预算。
    // FP32 还需保留结果值和原始位置。S 为按向量对齐的输出槽数。
    const uint64_t sortBytes = DeepSelectKeySortBytes(output, sizeof(uint32_t));
    const uint64_t savedBytes = valueBytes == sizeof(float) ? output * (sizeof(float) + sizeof(uint32_t)) : 0;
    return sortBytes + savedBytes <= row * (valueBytes + sizeof(uint32_t));
}

// 单核基数选择共用同一套驻留判定。超过分块筛选上限时，仅 16 位输入支持整行驻留。
TOPK_INPUT_SELECT_CONSTEXPR bool DeepSelectRadixFitsResident(uint32_t n, uint32_t k, uint32_t valueBytes,
                                                             uint32_t indexBytes, bool nativeInt32Sort, bool sorted)
{
    return (k <= TOPK_DEEP_SELECT_UB_MAX_K || valueBytes == sizeof(uint16_t)) &&
           DeepSelectFitsResident(n, k, valueBytes, indexBytes, nativeInt32Sort, sorted);
}

// 64 位值的 GM 分段排序不覆盖源数据，额外预留一份值缓冲。
TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectPagedSortTemp(uint32_t slots, uint32_t valueBytes)
{
    return DeepSelectResidentSortTemp(slots) + (valueBytes == sizeof(uint64_t) ? slots * valueBytes : 0);
}

// 窄类型归并在排序结束后才搬入位置，复用排序临时区。普通段需要同时保留两份索引。
TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectSortRunBytes(uint32_t slots, uint32_t valueBytes, uint32_t indexBytes,
                                                            bool floatKeys, bool narrowMerge = false)
{
    const uint32_t temp = DeepSelectPagedSortTemp(slots, valueBytes);
    const uint32_t indices = TOPK_TWO_FACTOR * slots * indexBytes;
    const uint32_t keys = floatKeys && valueBytes == sizeof(float) ? TOPK_TWO_FACTOR * slots * sizeof(uint32_t) : 0;
    const uint32_t buffers = narrowMerge ? (temp > indices ? temp : indices) : temp + indices + keys;
    return slots * (TOPK_TWO_FACTOR * valueBytes + sizeof(uint32_t)) + buffers;
}

// 按完整向量计算容量。窄类型归并的两份 32 位位置始终小于排序临时区。
TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectSingleRunCapacity(uint32_t valueBytes, uint32_t indexBytes,
                                                                 bool floatKeys, bool narrowMerge = false)
{
    constexpr uint32_t alignment = TOPK_SINGLE_RUN_ALIGNMENT;
    const uint32_t fixed = DeepSelectResidentSortTemp(0);
    const uint32_t group = DeepSelectSortRunBytes(alignment, valueBytes, indexBytes, floatKeys, narrowMerge) - fixed;
    return (TOPK_DEEP_SELECT_UB_BYTES - fixed) / group * alignment;
}

TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectNarrowPageSize(uint32_t valueBytes)
{
    return valueBytes == sizeof(uint8_t) ? TOPK_NARROW_PAGE_KIB * TOPK_KIB_BYTES :
                                           TOPK_DEFAULT_PAGE_KIB * TOPK_KIB_BYTES;
}

TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectWidePageSize(uint32_t valueBytes, uint32_t indexBytes,
                                                            uint32_t positionBytes)
{
    // 每项同时保留输入值、页内位置、输出值和输出索引，四个缓冲区都需要尾部填充。
    const uint32_t itemBytes = TOPK_TWO_FACTOR * valueBytes + positionBytes + indexBytes;
    const uint32_t fixedBytes = TOPK_DEEP_SELECT_RADIX_BINS * sizeof(uint32_t) + TOPK_DEEP_SELECT_RADIX_STATE_BYTES +
                                TOPK_DEEP_SELECT_RADIX_PAGE_PADDING * itemBytes;
    // 扣除桶计数、状态和填充后，按原有的 4096 项分块粒度向下取整。
    constexpr uint32_t alignment = TOPK_WIDE_PAGE_ALIGNMENT;
    return (TOPK_DEEP_SELECT_UB_BYTES - fixedBytes) / (itemBytes * alignment) * alignment;
}

// 窄键分页选择和向量排序共用 UB。候选值和行内位置保留到排序结束，排列索引后紧跟排序临时区。
TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectPagedVectorCapacity(uint32_t valueBytes)
{
    if (valueBytes != sizeof(uint8_t) && valueBytes != sizeof(uint16_t)) {
        return 0;
    }
    constexpr uint32_t align = DeepSelectVectorSlots(TOPK_INITIAL_TILE);
    constexpr uint32_t fixed = DeepSelectResidentSortTemp(0);
    const uint32_t group = TOPK_TWO_FACTOR * align * (valueBytes + sizeof(uint32_t)) +
                           DeepSelectResidentSortTemp(align) - fixed;
    return (TOPK_DEEP_SELECT_UB_BYTES - fixed) / group * align;
}

// MrgSort 的每项由一个 FP32 键和一个 32 位位置组成。输入和输出各预留两段空间，段容量向下对齐到向量边界。
TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectMergeRecordCapacity(uint32_t ubBytes)
{
    constexpr uint32_t alignment = DeepSelectVectorSlots(TOPK_INITIAL_TILE);
    return ubBytes / (TOPK_MERGE_BUFFER_COUNT * (sizeof(float) + sizeof(uint32_t)) * alignment) * alignment;
}

inline constexpr uint32_t TOPK_PAGED_MERGE_RUN = DeepSelectMergeRecordCapacity(TOPK_DEEP_SELECT_UB_BYTES);

// 宽整数归并将 UB 均分为输入区和输出区，每区各容纳左右两个块。
// 按 64 位值、64 位索引及两个 32 位字预留空间，输入区存比较键，输出区存排列索引和排名。
TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectWideMergeTileSize()
{
    constexpr uint32_t itemBytes = TOPK_TWO_FACTOR * sizeof(uint64_t) + TOPK_TWO_FACTOR * sizeof(uint32_t);
    constexpr uint32_t capacity = TOPK_DEEP_SELECT_UB_BYTES / (TOPK_MERGE_BUFFER_COUNT * itemBytes);
    static_assert(capacity >= TOPK_MIN_WIDE_MERGE_CAPACITY, "UB must hold at least one vector per merge block");

    // 二分查找从块长开始逐次减半，取不超过单侧容量的最大 2 的幂。
    uint32_t tile = TOPK_INITIAL_TILE;
    while (tile <= capacity / TOPK_TWO_FACTOR) {
        tile *= TOPK_TWO_FACTOR;
    }
    return tile;
}

inline constexpr uint32_t TOPK_PAGED_WIDE_TILE = DeepSelectWideMergeTileSize();
static_assert((TOPK_PAGED_WIDE_TILE & (TOPK_PAGED_WIDE_TILE - 1)) == 0);

// 单段模式区分候选是否直接驻留 UB，归并模式区分是否需要额外的 GM 工作区。
enum class DeepSelectPagedSort {
    UB_SINGLE_RUN,     // 候选直接追加到 UB，单段排序后写回。
    UB_TWO_RUN_MERGE,  // 候选暂存 GM，两段排序后在 UB 内归并。
    GM_SINGLE_RUN,     // 从 GM 搬入全部候选，单段排序后原地写回。
    GM_MULTI_RUN_MERGE // 分段排序，借助 GM 工作区逐轮归并。
};

// 窄类型和 FP32 使用 MrgSort，每条记录保留 32 位行内位置，最终写回时按需扩展。
TOPK_INPUT_SELECT_CONSTEXPR bool DeepSelectPagedUseMrgSort(uint32_t valueBytes, bool floatKeys)
{
    return valueBytes <= sizeof(uint16_t) || (valueBytes == sizeof(float) && floatKeys);
}

TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectPagedPositionBytes(uint32_t valueBytes, uint32_t indexBytes,
                                                                  bool floatKeys)
{
    return DeepSelectPagedUseMrgSort(valueBytes, floatKeys) ? sizeof(uint32_t) : indexBytes;
}

TOPK_INPUT_SELECT_CONSTEXPR DeepSelectPagedSort DeepSelectPagedSortMode(uint64_t k, uint32_t valueBytes,
                                                                        uint32_t indexBytes, bool floatKeys)
{
    if (valueBytes <= sizeof(uint16_t)) {
        if (k <= DeepSelectPagedVectorCapacity(valueBytes)) {
            return DeepSelectPagedSort::UB_SINGLE_RUN;
        }
        return k <= TOPK_TWO_RUN_COUNT * TOPK_PAGED_MERGE_RUN ? DeepSelectPagedSort::UB_TWO_RUN_MERGE :
                                                                DeepSelectPagedSort::GM_MULTI_RUN_MERGE;
    }
    const uint32_t positionBytes = DeepSelectPagedPositionBytes(valueBytes, indexBytes, floatKeys);
    return k <= DeepSelectSingleRunCapacity(valueBytes, positionBytes, floatKeys) ?
               DeepSelectPagedSort::GM_SINGLE_RUN :
               DeepSelectPagedSort::GM_MULTI_RUN_MERGE;
}

TOPK_INPUT_SELECT_CONSTEXPR uint64_t DeepSelectAlignedRowBytes(uint64_t k, uint32_t width)
{
    return (k * width + TOPK_ALIGNMENT_BYTES - 1) / TOPK_ALIGNMENT_BYTES * TOPK_ALIGNMENT_BYTES;
}

// Host 申请空间和 Kernel 绑定地址使用同一布局。所有偏移量以字节为单位。
struct DeepSelectMultiCoreLayout {
    uint64_t indicesOffset = 0;
    uint64_t valuesOffset = 0;
    // 仅含选择阶段和候选数组，公共排序的临时空间由 Host 另行追加。
    uint64_t workspaceBytes = 0;
};

TOPK_INPUT_SELECT_CONSTEXPR DeepSelectMultiCoreLayout GetDeepSelectMultiCoreLayout(uint64_t rows, uint32_t actualK,
                                                                                   uint32_t capacityK, uint32_t lanes,
                                                                                   uint32_t valueBytes,
                                                                                   uint32_t indexBytes, bool sorted,
                                                                                   DeepSelectMultiCoreStrategy strategy)
{
    DeepSelectMultiCoreLayout layout{};
    if (strategy == DeepSelectMultiCoreStrategy::SHARDED) {
        // 每行先连续存放各核的 K 个候选值，再存放对应的原始行内索引。
        const uint32_t shardK = DeepSelectShardK(capacityK, valueBytes);
        layout.workspaceBytes = rows * DeepSelectShardRowBytes(shardK, lanes, valueBytes);
        layout.indicesOffset = uint64_t(lanes) * shardK * valueBytes;
        return layout;
    }
    // 无序结果直接写入输出，仅需各核计数和各行直方图。
    layout.workspaceBytes = rows * DeepSelectMultiCoreWorkspaceBytes(valueBytes, lanes);
    if (!sorted) {
        return layout;
    }

    // actualK 仍表示最终输出长度，最终写回由 Kernel 按 actualK 完成。
    (void)actualK;
    // 排序候选区按 capacityK 作为行步长，必须为每行的对齐容量完整分配空间。
    // 最终输出仍由 Kernel 按 actualK 写回。此前这里按 actualK 分配，
    // 在 rows>1 且 capacityK>actualK 时会造成候选行重叠和 workspace 越界。
    const uint64_t elements = rows * capacityK;
    // 带索引排序的输入、输出位宽一致，收集时直接写入目标类型的原始行内索引。
    layout.valuesOffset = layout.workspaceBytes;
    layout.indicesOffset = layout.valuesOffset + DeepSelectAlignedRowBytes(elements, valueBytes);
    layout.workspaceBytes = layout.indicesOffset + DeepSelectAlignedRowBytes(elements, indexBytes);
    return layout;
}

} // namespace topkV2

#endif // TOP_K_DEEP_SELECT_CAPACITY_H
