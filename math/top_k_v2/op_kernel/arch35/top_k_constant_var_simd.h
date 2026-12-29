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
 * \file top_k_constant_var_simd.h
 * \brief topk sort constant var
 */
#ifndef TOP_K_CONSTANT_VAR_SIMD_H
#define TOP_K_CONSTANT_VAR_SIMD_H
#include <cstdint>
#include <utility>
// Separate scalar N ranges into independent CANN compilation units.
// KERNEL_TASK_TYPE token-pastes its key, so each registration requires an integer literal.
#define TOPK_GM_SCALAR_KEY_BASE 1000000U
#define TOPK_GM_SCALAR_N3_10_KEY 1000000
#define TOPK_GM_SCALAR_N11_18_KEY 1000001
#define TOPK_GM_SCALAR_N19_26_KEY 1000002
#define TOPK_GM_SCALAR_N27_32_KEY 1000003

namespace topkV2 {
// TopKV2 各模板共用的 SIMT 预留空间。
inline constexpr uint32_t TOPK_SIMT_RESERVED_BYTES = 32U * 1024U;
// 编译期布局的空间需求。Host 从平台查询实际 UB，扣除 SIMT 预留后再检查模板能否放下。
inline constexpr uint32_t TOPK_DEEP_SELECT_UB_BYTES = 248U * 1024U;
inline constexpr uint32_t TOPK_DEEP_SELECT_RADIX_PAGE_PADDING = 256;
inline constexpr uint32_t TOPK_DEEP_SELECT_RADIX_BINS = 256;
inline constexpr uint32_t TOPK_DEEP_SELECT_RADIX_STATE_WORDS = 64;
inline constexpr uint32_t TOPK_DEEP_SELECT_RADIX_STATE_BYTES = TOPK_DEEP_SELECT_RADIX_STATE_WORDS * sizeof(uint32_t);
// maxK 同时表示过滤档位和写入 keyParams1 的值。
struct DeepSelectPageTier {
    uint32_t maxK;
    uint32_t upperAxisPivot;
    uint32_t warmupPages;
    uint32_t lowerExtraCandidates;
    uint32_t upperExtraCandidates;
};

namespace page_tier {
// 各档依次给出 K 上限、Upper 轴长分界点、预热页数和两种筛选方案的额外候选数。
inline constexpr DeepSelectPageTier SMALL = {512, 32832, 2, 4096, 1536};
inline constexpr DeepSelectPageTier MEDIUM = {1024, 36800, 3, 3072, 2560};
inline constexpr DeepSelectPageTier LARGE = {4096, 10432, 4, 2560, 3072};
} // namespace page_tier

inline constexpr uint32_t TOPK_DEEP_SELECT_LONG_AXIS = 128U * 1024U;
inline constexpr uint32_t TOPK_DEEP_SELECT_MIN_AXIS = 16 * 1024;
// Host 准入和直调测试共用轴长上限，包含端点。
inline constexpr int64_t TOPK_DEEP_SELECT_AXIS_LIMIT = 10000000;
inline constexpr uint32_t TOPK_DEEP_SELECT_UB_MAX_K = page_tier::LARGE.maxK;
inline constexpr uint32_t TOPK_DEEP_SELECT_PAGED_RADIX = 13;
inline constexpr uint32_t TOPK_DEEP_SELECT_FILTER_BY_BLOCK = 15;

inline constexpr uint32_t TOPK_DEEP_SELECT_MULTI_CORE = 12;
// 模式 12 的 keyParams1 为多核筛选策略，旧版默认值 0 沿用基数筛选。
enum class DeepSelectMultiCoreStrategy : uint32_t { RADIX = 0, SHARDED = 1 };

// 工作区和 UB 中的分片元数据最多支持 64 路，实际核数由平台核数和行数共同限制。
inline constexpr uint32_t TOPK_DEEP_SELECT_MULTI_CORE_MAX_CORES = 64;
inline constexpr uint32_t TOPK_DEEP_SELECT_MULTI_CORE_BINS = TOPK_DEEP_SELECT_RADIX_BINS;
inline constexpr uint32_t TOPK_DEEP_SELECT_MULTI_CORE_SLOTS = 8;
inline constexpr uint32_t TOPK_DEEP_SELECT_MULTI_CORE_UB_BYTES = TOPK_DEEP_SELECT_UB_BYTES - TOPK_SIMT_RESERVED_BYTES;
inline constexpr uint32_t TOPK_DEEP_SELECT_MULTI_CORE_RAW_BYTES = 188U * 1024U;
inline constexpr uint32_t TOPK_DEEP_SELECT_MULTI_CORE_ALIGN = 128;

// Host/Kernel contracts; algorithm-specific performance thresholds stay with their routes.
constexpr uint32_t TOPK_SMALL_K_CAPACITY = 32U;
constexpr uint32_t TOPK_GM_SCALAR_N_PER_KEY = 8U;
constexpr uint32_t TOPK_BITONIC_SORT_POLICY = 1U;
constexpr uint32_t TOPK_DIRECT_MODE = 11U;
constexpr uint32_t TOPK_DIRECT_SMALL_RANK_MAX_K = 8U;

const uint32_t THREAD_DIM_NUM = 1024;
const int32_t ONE_TIMES_B64_NUM = 32;
const int32_t ONE_TIMES_B32_NUM = 64;
const int32_t ONE_TIMES_B16_NUM = 128;
const int32_t ONE_TIMES_B8_NUM = 256;
// 循环计数和尾块长度使用无符号元素个数，避免 min 的参数类型不一致。
inline constexpr uint32_t VECTOR_B16_LANES = ONE_TIMES_B16_NUM;
inline constexpr uint32_t VECTOR_B32_LANES = ONE_TIMES_B32_NUM;
const uint16_t SORT_DATA_TIMES = 4;
const uint32_t CONST_TWO = 2;
const uint16_t TWO_BIT_SORT_VALUE_0 = 0;
const uint16_t TWO_BIT_SORT_VALUE_1 = 1;
const uint16_t TWO_BIT_SORT_VALUE_2 = 2;
const uint16_t TWO_BIT_SORT_VALUE_3 = 3;
const uint8_t TWO_BIT_SORT_OFFSET_STEP = 2;
const uint16_t RADIX_SORT_BIN_NUM = 256;
const uint32_t SHIFT_BIT_NUM = 8; // radix sort 每趟处理的位数（8 bit/pass -> 256 bins）
const uint32_t BITS_PER_BYTE = 8; // 每字节的位数，用于 bit 掩码字节数换算
const uint32_t B_64_CONV_NUM = 4;
const uint32_t XOR_OP_VALUE = 0x80000000;
const uint64_t XOR_OP_VALUE_B64 = 0x8000000000000000;
const uint16_t XOR_OP_VALUE_B16 = (uint16_t(1) << 15);
const uint8_t XOR_OP_VALUE_B8 = (uint8_t(1) << 7);
const uint16_t LOWEST_KEY_VALUE_B16 = uint16_t(-1);
const uint32_t LOWEST_KEY_VALUE_B32 = uint32_t(-1);
const int16_t STATE_BIT_SHF_VALUE = 30;
const int32_t AGGREGATE_READY_FLAG = 1;
const int32_t PREFIX_READY_FLAG = 2;
const uint32_t UB_CAN_HOLD_SIZE = 4096;
const uint32_t ZERO_VALUE_FLAG_B32 = 0;
const uint16_t ZERO_VALUE_FLAG_B16 = 0;
const uint32_t B64_BITE_SIZE = 8;
const uint32_t B32_BITE_SIZE = 4;
const uint32_t B16_BITE_SIZE = 2;
const uint32_t B8_BITE_SIZE = 1;
const uint32_t LAST_DIM_SINGLE_CORE_MOD = 1;
const uint32_t CLEAR_UB_VALUE = 0;
const uint32_t UB_AGLIN_VALUE = 32;
const uint32_t GATHER_AGLIN_VALUE = 256; // GatherMask/Compares API 要求的对齐字节数
const uint32_t DOUBLE_BUFFER_FACTOR = 2;
const uint32_t AGGREGATE_READY_MASK = 0x40000000;
const uint32_t PREFIX_READY_MASK = 0x80000000;
const uint32_t VALUE_MASK = 0x3fffffff;
const uint32_t HIST_MASK_OUT_LEN = 8;
const uint32_t NOT_INIT_COUNT_INDEX = 0;
const uint32_t AGG_READY_COUNT_INDEX = 8;
const uint32_t PREFIX_READY_COUNT_INDEX = 16;
const uint32_t SORT_AC_SHARE_BUFFER_FACTOR = 20;
const uint32_t SORT_AC_SHARE_BUFFER_FACTOR_2 = 512;
const uint32_t NOT_INIT_MODE = 0;
const uint32_t AGG_READY_MODE = 1;
const uint32_t PREFIX_READY_MODE = 2;
const int32_t XOR_OP_VALUE_FP = 0x80000000;
const int16_t XOR_OP_VALUE_HALF = 0x8000;
const int32_t SMALL_SORT_MAX_DATA_SIZE = 128;
const uint32_t CONCAT_AGLIN_VALUE = 16;
const uint32_t DOUBLE_BUFFER = 2;
constexpr uint32_t BITONIC_SMALL_TOPK_SIZE = TOPK_SMALL_K_CAPACITY; // Bitonic Small TopK 双调排序网络上限
} // namespace topkV2

namespace topkV2 {
// Shared constexpr network and Host cost model. Both the GM SIMT implementation
// and its Host selector consume this definition; keep them in one source.
constexpr uint32_t TOPK_DIRECT_THREADS = 512, TOPK_PAIR_THREADS = 1024, TOPK_SCALAR_THREADS = 256;
constexpr uint32_t TOPK_DIRECT_WARP_SIZE = 32, TOPK_DIRECT_INDEX_BITS = 5;
constexpr uint32_t TOPK_SCALAR_ROW_ALIGNMENT = 32, TOPK_DIRECT_BITONIC_POLICY = TOPK_BITONIC_SORT_POLICY;
constexpr uint32_t TOPK_DIRECT_PAIR_AXIS = 2, TOPK_DIRECT_SCALAR_MAX_AXIS = 8;
constexpr uint32_t TOPK_DIRECT_KEY_SORT_MIN_AXIS = 4, TOPK_DIRECT_KEY_SORT_MAX_AXIS = 16;
constexpr uint32_t TOPK_SCALAR_MIN_N = TOPK_DIRECT_PAIR_AXIS + 1U, TOPK_SCALAR_MAX_N = TOPK_DIRECT_WARP_SIZE;
template <uint32_t Width, uint32_t N = 0U>
inline constexpr uint32_t TOPK_SCALAR_ROW_THREADS = N ? TOPK_SCALAR_THREADS :
                                                        (Width == TOPK_DIRECT_PAIR_AXIS ? TOPK_PAIR_THREADS :
                                                                                          TOPK_DIRECT_THREADS);
static_assert((1U << TOPK_DIRECT_INDEX_BITS) == TOPK_DIRECT_WARP_SIZE);
// The host cost and device exchanges are derived from this same pruned sorting circuit.
template <uint32_t K, uint32_t Limit = TOPK_DIRECT_WARP_SIZE>
struct TopKScalarSelectNetwork {
    struct Exchange {
        uint32_t left, right;
        bool greater;
    };
    Exchange steps[TOPK_DIRECT_WARP_SIZE * TOPK_DIRECT_INDEX_BITS * (TOPK_DIRECT_INDEX_BITS + 1U) / 4U] = {};
    uint32_t count = 0;
    uint32_t order[K] = {};
};
template <uint32_t K, uint32_t Limit>
constexpr TopKScalarSelectNetwork<K, Limit> MakeTopKScalarSelectNetwork()
{
    // Bitonic stages compare pairs: merge widths double and comparison strides halve.
    constexpr uint32_t comparePairSize = 2U;
    TopKScalarSelectNetwork<K, Limit> result;
    int32_t slots[TOPK_DIRECT_WARP_SIZE] = {};
    for (uint32_t i = 0; i < TOPK_DIRECT_WARP_SIZE; ++i) {
        slots[i] = i < K ? static_cast<int32_t>(i) : -1;
    }
    for (uint32_t size = comparePairSize; size <= Limit; size *= comparePairSize) {
        for (uint32_t stride = size / comparePairSize; stride > 0; stride /= comparePairSize) {
            for (uint32_t thread = 0; thread < TOPK_DIRECT_WARP_SIZE / comparePairSize; ++thread) {
                uint32_t a = comparePairSize * thread - (thread & (stride - 1)), b = a + stride;
                bool descending = size != TOPK_DIRECT_WARP_SIZE && (thread & (size / comparePairSize)) != 0;
                if (slots[a] >= 0 && slots[b] >= 0) {
                    result.steps[result.count++] = {static_cast<uint32_t>(slots[a]), static_cast<uint32_t>(slots[b]),
                                                    descending};
                } else if ((slots[b] < 0) == descending) {
                    int32_t tmp = slots[a];
                    slots[a] = slots[b];
                    slots[b] = tmp;
                }
            }
        }
    }
    for (uint32_t i = 0; i < K; ++i) {
        result.order[i] = static_cast<uint32_t>(slots[i]);
    }
    return result;
}
template <uint32_t K, uint32_t Limit = TOPK_DIRECT_WARP_SIZE>
inline constexpr auto TOPK_SCALAR_SELECT_NETWORK = MakeTopKScalarSelectNetwork<K, Limit>();

struct TopKScalarCounts {
    uint16_t values[TOPK_SCALAR_MAX_N];
};
template <std::size_t... K>
constexpr auto TopKScalarComparisonCounts(std::index_sequence<K...>)
{
    return TopKScalarCounts{{TOPK_SCALAR_SELECT_NETWORK<K + 1U>.count...}};
}
inline constexpr auto TOPK_SCALAR_COMPARISONS = TopKScalarComparisonCounts(
    std::make_index_sequence<TOPK_SCALAR_MAX_N>{});
// Relative work units: n*rank models rank insertion, n*k candidate placement,
// and network.count key/index exchanges, weighted by 2, 1 and 8 respectively.
// Weights and the budget are empirical routing parameters for these launch widths.
constexpr uint32_t TOPK_SCALAR_RANK_WORK = 2U, TOPK_SCALAR_COMPARE_WORK = 8U;
constexpr uint32_t TOPK_SCALAR_MAX_WAVE_RATIO = TOPK_SCALAR_THREADS / (TOPK_DIRECT_THREADS / TOPK_DIRECT_WARP_SIZE);
// Compare scalar work with a concurrent warp-row wave using MAX_WAVE_RATIO.
// Revalidate routing when the algorithm, launch configuration or platform changes.
constexpr uint32_t TOPK_SCALAR_WAVE_BUDGET = 112U;
#ifdef __CCE_AICORE__
__aicore__
#endif
    inline constexpr uint32_t
    TopKScalarWork(uint32_t n, uint32_t k)
{
    uint32_t rank = k < n - k + 1U ? k : n - k + 1U;
    return TOPK_SCALAR_RANK_WORK * n * rank + n * k + TOPK_SCALAR_COMPARE_WORK * TOPK_SCALAR_COMPARISONS.values[k - 1U];
}
#ifdef __CCE_AICORE__
__aicore__
#endif
    inline constexpr bool
    IsTopKScalarSelectShape(int64_t n, int64_t k)
{
    return n >= TOPK_SCALAR_MIN_N && n <= TOPK_SCALAR_MAX_N && k > 0 && k < n &&
           TopKScalarWork(n, k) <= TOPK_SCALAR_MAX_WAVE_RATIO * TOPK_SCALAR_WAVE_BUDGET;
}
#ifdef __CCE_AICORE__
__aicore__
#endif
    inline constexpr bool
    CanUseTopKScalarSelect(bool narrowType, uint64_t rows, int64_t n, int64_t k, bool sorted, int64_t policy,
                           bool contiguousLastAxis, uint32_t platformCores)
{
    const bool compatible = narrowType && sorted && contiguousLastAxis && policy == TOPK_DIRECT_BITONIC_POLICY;
    if (!compatible || !IsTopKScalarSelectShape(n, k)) {
        return false;
    }
    if (!platformCores || !rows || rows > UINT32_MAX / uint64_t(n)) {
        return false;
    }
    uint64_t warpRows = uint64_t(platformCores) * (TOPK_DIRECT_THREADS / TOPK_DIRECT_WARP_SIZE);
    uint64_t warpWaves = (rows - 1U) / warpRows + 1U;
    // ceil(ceil(rows / warpRows) / ratio) equals ceil(rows / scalarRows).
    uint64_t scalarWaves = (warpWaves - 1U) / TOPK_SCALAR_MAX_WAVE_RATIO + 1U;
    return TopKScalarWork(n, k) * scalarWaves <= TOPK_SCALAR_WAVE_BUDGET * warpWaves;
}
} // namespace topkV2

#ifdef __CCE_AICORE__
#define TOPK_INPUT_SELECT_CONSTEXPR __aicore__ inline constexpr
#else
#define TOPK_INPUT_SELECT_CONSTEXPR inline constexpr
#endif

namespace topkV2 {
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

inline constexpr uint32_t TOPK_DEEP_SELECT_FILTER_STAGE_BYTES = 32U * 1024U;

TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectMultiCoreRawBytes(uint32_t valueBytes)
{
    return valueBytes == sizeof(uint8_t) ? 96U * 1024U : TOPK_DEEP_SELECT_MULTI_CORE_RAW_BYTES;
}

// 两阶段筛选向下对齐普通分片，末核接收余量。Host 按最大分片校验 UB 容量。
TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectCandidateShardSize(uint32_t n, uint32_t lanes)
{
    return n / lanes / TOPK_DEEP_SELECT_MULTI_CORE_ALIGN * TOPK_DEEP_SELECT_MULTI_CORE_ALIGN;
}

// 局部值和 uint32_t 行内索引均按 32 字节写回。多选真实候选，合并时再取原始 K 项。
TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectShardK(uint32_t k, uint32_t valueBytes)
{
    const uint32_t alignment = 32U / (valueBytes < sizeof(uint32_t) ? valueBytes : sizeof(uint32_t));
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

inline constexpr uint32_t TOPK_RESIDENT_STATE_WORDS = TOPK_DEEP_SELECT_RADIX_BINS + 64U;
TOPK_INPUT_SELECT_CONSTEXPR uint64_t DeepSelectResidentBytes(uint32_t n, uint32_t k, uint32_t valueBytes,
                                                             uint32_t indexBytes)
{
    const uint64_t row = DeepSelectVectorSlots(n);
    const uint64_t output = DeepSelectVectorSlots(k);
    const uint64_t compact = valueBytes == 4 ? DeepSelectVectorSlots(n / 2) * uint64_t(valueBytes) : 0;
    return row * (valueBytes + sizeof(uint32_t)) + output * (valueBytes + indexBytes) +
           TOPK_RESIDENT_STATE_WORDS * sizeof(uint32_t) + compact;
}

// 基数排序临时空间包含 512 字节桶表，每个槽另占 1 + 2 + 4 + 4 字节。
TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectResidentSortTemp(uint32_t slots) { return 512U + 11U * slots; }

// 驻留排序复用整行缓冲区，依次放置源键、目标键、排列索引和排序临时区。
TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectKeySortBytes(uint32_t slots, uint32_t keyBytes)
{
    return slots * (2 * keyBytes + sizeof(uint32_t)) + DeepSelectResidentSortTemp(slots);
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
    if (valueBytes == 1 || valueBytes == 8 || nativeInt32Sort) {
        // 排列索引和排序临时区放在选择状态之后。INT32 还可复用已完成压缩的输入区。
        const uint64_t compactBytes = nativeInt32Sort ? DeepSelectVectorSlots(n / 2) * uint64_t(valueBytes) : 0;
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
    const uint32_t indices = 2 * slots * indexBytes;
    const uint32_t keys = floatKeys && valueBytes == sizeof(float) ? 2 * slots * sizeof(uint32_t) : 0;
    const uint32_t buffers = narrowMerge ? (temp > indices ? temp : indices) : temp + indices + keys;
    return slots * (2 * valueBytes + sizeof(uint32_t)) + buffers;
}

// 按完整向量计算容量。窄类型归并的两份 32 位位置始终小于排序临时区。
TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectSingleRunCapacity(uint32_t valueBytes, uint32_t indexBytes,
                                                                 bool floatKeys, bool narrowMerge = false)
{
    constexpr uint32_t alignment = 64;
    const uint32_t fixed = DeepSelectResidentSortTemp(0);
    const uint32_t group = DeepSelectSortRunBytes(alignment, valueBytes, indexBytes, floatKeys, narrowMerge) - fixed;
    return (TOPK_DEEP_SELECT_UB_BYTES - fixed) / group * alignment;
}

TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectNarrowPageSize(uint32_t valueBytes)
{
    return valueBytes == sizeof(uint8_t) ? 16U * 1024U : 8U * 1024U;
}

TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectWidePageSize(uint32_t valueBytes, uint32_t indexBytes,
                                                            uint32_t positionBytes)
{
    // 每项同时保留输入值、页内位置、输出值和输出索引，四个缓冲区都需要尾部填充。
    const uint32_t itemBytes = 2 * valueBytes + positionBytes + indexBytes;
    const uint32_t fixedBytes = TOPK_DEEP_SELECT_RADIX_BINS * sizeof(uint32_t) + TOPK_DEEP_SELECT_RADIX_STATE_BYTES +
                                TOPK_DEEP_SELECT_RADIX_PAGE_PADDING * itemBytes;
    // 扣除桶计数、状态和填充后，按原有的 4096 项分块粒度向下取整。
    constexpr uint32_t alignment = 4096;
    return (TOPK_DEEP_SELECT_UB_BYTES - fixedBytes) / (itemBytes * alignment) * alignment;
}

// 窄键分页选择和向量排序共用 UB。候选值和行内位置保留到排序结束，排列索引后紧跟排序临时区。
TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectPagedVectorCapacity(uint32_t valueBytes)
{
    if (valueBytes != sizeof(uint8_t) && valueBytes != sizeof(uint16_t)) {
        return 0;
    }
    constexpr uint32_t align = DeepSelectVectorSlots(1);
    constexpr uint32_t fixed = DeepSelectResidentSortTemp(0);
    const uint32_t group = 2 * align * (valueBytes + sizeof(uint32_t)) + DeepSelectResidentSortTemp(align) - fixed;
    return (TOPK_DEEP_SELECT_UB_BYTES - fixed) / group * align;
}

// MrgSort 的每项由一个 FP32 键和一个 32 位位置组成。输入和输出各预留两段空间，段容量向下对齐到向量边界。
TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectMergeRecordCapacity(uint32_t ubBytes)
{
    constexpr uint32_t alignment = DeepSelectVectorSlots(1);
    return ubBytes / (4 * (sizeof(float) + sizeof(uint32_t)) * alignment) * alignment;
}

inline constexpr uint32_t TOPK_PAGED_MERGE_RUN = DeepSelectMergeRecordCapacity(TOPK_DEEP_SELECT_UB_BYTES);

// 宽整数归并将 UB 均分为输入区和输出区，每区各容纳左右两个块。
// 按 64 位值、64 位索引及两个 32 位字预留空间，输入区存比较键，输出区存排列索引和排名。
TOPK_INPUT_SELECT_CONSTEXPR uint32_t DeepSelectWideMergeTileSize()
{
    constexpr uint32_t itemBytes = 2 * sizeof(uint64_t) + 2 * sizeof(uint32_t);
    constexpr uint32_t capacity = TOPK_DEEP_SELECT_UB_BYTES / (4 * itemBytes);
    static_assert(capacity >= 64, "UB must hold at least one vector per merge block");

    // 二分查找从块长开始逐次减半，取不超过单侧容量的最大 2 的幂。
    uint32_t tile = 1;
    while (tile <= capacity / 2) {
        tile *= 2;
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
        return k <= 2 * TOPK_PAGED_MERGE_RUN ? DeepSelectPagedSort::UB_TWO_RUN_MERGE :
                                               DeepSelectPagedSort::GM_MULTI_RUN_MERGE;
    }
    const uint32_t positionBytes = DeepSelectPagedPositionBytes(valueBytes, indexBytes, floatKeys);
    return k <= DeepSelectSingleRunCapacity(valueBytes, positionBytes, floatKeys) ?
               DeepSelectPagedSort::GM_SINGLE_RUN :
               DeepSelectPagedSort::GM_MULTI_RUN_MERGE;
}

TOPK_INPUT_SELECT_CONSTEXPR uint64_t DeepSelectAlignedRowBytes(uint64_t k, uint32_t width)
{
    return (k * width + 31) / 32 * 32;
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

// Host 和 Kernel 共用的内存分配及元数据布局。
constexpr uint32_t INPUT_SELECT_TILING_FLAG = 0x49534C31U;
constexpr uint32_t INPUT_SELECT_GROUP_ROWS = 8U;
// 每行包含 256 个直方图计数和 8 个额外字，其中 2 个存状态、6 个用于预留和对齐。
constexpr uint32_t INPUT_SELECT_HIST_STRIDE = RADIX_SORT_BIN_NUM + 8U;
constexpr uint32_t INPUT_SELECT_METADATA_KEY_WORD = RADIX_SORT_BIN_NUM;
constexpr uint32_t INPUT_SELECT_METADATA_RANK_WORD = INPUT_SELECT_METADATA_KEY_WORD + 1U;
constexpr uint32_t INPUT_SELECT_METADATA_HIGH_SHIFT = 16U;
constexpr uint32_t INPUT_SELECT_METADATA_LOW_MASK = 0xffffU;
constexpr uint32_t INPUT_SELECT_METADATA_HALFWORDS_PER_WORD = 2U;
// B8 threshold selection writes [strictCount:key] directly to KEY. Its consumer
// does not use RANK or perform small-rank decode/repack.
// B16 histogram selection also writes [strictCount:key] directly to KEY, with
// the residual rank in RANK's low half.
// Only B16 small-rank selection first writes [equalQuota:key] to KEY. DecodeAllEq
// reads that quota before RepackSmallRank replaces it with strictCount; RANK is
// not consumed by this path. Collect uses strictCount as the equal-segment start.
// B32 stores the complete 32-bit key in KEY and the residual rank in RANK's low
// half. Packed-halfword helpers apply only to B8/B16 state.
// B64 uses separate selection state and does not consume this metadata layout.
TOPK_INPUT_SELECT_CONSTEXPR uint32_t TopKInputSelectMetadataCount(uint32_t packed)
{
    return packed >> INPUT_SELECT_METADATA_HIGH_SHIFT;
}
TOPK_INPUT_SELECT_CONSTEXPR uint32_t TopKInputSelectMetadataKey(uint32_t packed)
{
    return packed & INPUT_SELECT_METADATA_LOW_MASK;
}
TOPK_INPUT_SELECT_CONSTEXPR uint32_t TopKInputSelectMetadataPack(uint32_t key, uint32_t count)
{
    return (key & INPUT_SELECT_METADATA_LOW_MASK) | (count << INPUT_SELECT_METADATA_HIGH_SHIFT);
}
constexpr uint32_t INPUT_SELECT_LOAD_GUARD_BYTES = 256U;
constexpr uint32_t INPUT_SELECT_CANDIDATES = TOPK_SMALL_K_CAPACITY;
constexpr uint32_t INPUT_SELECT_STRIDE_ALIGN_ELEMENTS = 32U;
constexpr uint32_t INPUT_SELECT_VECTOR_ITEMS = 64U;
constexpr uint32_t INPUT_SELECT_SINGLE_MIN_AXIS = 1025U;
constexpr uint32_t INPUT_SELECT_SINGLE_MAX_AXIS = 8192U;
constexpr uint32_t INPUT_SELECT_B8_SINGLE_MIN_AXIS = 513U;
constexpr uint32_t INPUT_SELECT_B16_SINGLE_MIN_AXIS = 513U;
constexpr uint32_t INPUT_SELECT_B16_SINGLE_MAX_AXIS = 16384U;
constexpr uint32_t INPUT_SELECT_MAX_AXIS = INPUT_SELECT_SINGLE_MAX_AXIS;

// Shared by Host UB budgeting and Kernel input allocation/addressing; the unit is elements.
TOPK_INPUT_SELECT_CONSTEXPR uint32_t TopKInputSelectStride(uint32_t axisLength)
{
    return (axisLength + INPUT_SELECT_STRIDE_ALIGN_ELEMENTS - 1U) / INPUT_SELECT_STRIDE_ALIGN_ELEMENTS *
           INPUT_SELECT_STRIDE_ALIGN_ELEMENTS;
}

// Default Host performance interval only. Medium integer/BF16 routes may prefer
// shorter rows. The Kernel's actual n/k limits are checked by UseTopKUbRadixSelect;
// neither that capability nor the allocation budget is relaxed by a medium route.
TOPK_INPUT_SELECT_CONSTEXPR bool IsTopKInputSelectDefaultAxisPreferred(uint64_t n, uint32_t valueBytes)
{
    uint32_t minAxis = valueBytes == 1U ?
                           INPUT_SELECT_B8_SINGLE_MIN_AXIS :
                           (valueBytes == 2U ? INPUT_SELECT_B16_SINGLE_MIN_AXIS : INPUT_SELECT_SINGLE_MIN_AXIS);
    uint32_t maxAxis = valueBytes == 2U ? INPUT_SELECT_B16_SINGLE_MAX_AXIS : INPUT_SELECT_SINGLE_MAX_AXIS;
    return n >= minAxis && n <= maxAxis;
}

TOPK_INPUT_SELECT_CONSTEXPR uint64_t TopKInputSelectKeyBytesShared(uint32_t stride, uint32_t rows, uint32_t valueBytes)
{
    return uint64_t(stride) * rows * valueBytes + INPUT_SELECT_LOAD_GUARD_BYTES;
}
TOPK_INPUT_SELECT_CONSTEXPR uint64_t TopKInputSelectScratchBytes(uint32_t stride, uint32_t rows, uint32_t valueBytes)
{
    return TopKInputSelectKeyBytesShared(stride, rows, valueBytes) +
           INPUT_SELECT_GROUP_ROWS * INPUT_SELECT_HIST_STRIDE * sizeof(int32_t);
}
TOPK_INPUT_SELECT_CONSTEXPR uint64_t TopKInputSelectUbBytes(uint32_t stride, uint32_t rows, uint32_t valueBytes,
                                                            uint32_t indexBytes)
{
    uint64_t input = uint64_t(stride) * rows * valueBytes + INPUT_SELECT_LOAD_GUARD_BYTES;
    uint64_t value = uint64_t(INPUT_SELECT_CANDIDATES) * rows * valueBytes;
    uint64_t index = uint64_t(INPUT_SELECT_CANDIDATES) * rows * indexBytes + INPUT_SELECT_LOAD_GUARD_BYTES;
    uint64_t indexTmp = indexBytes == sizeof(int64_t) ?
                            uint64_t(INPUT_SELECT_CANDIDATES) * rows * sizeof(int32_t) + INPUT_SELECT_LOAD_GUARD_BYTES :
                            0U;
    return input + value + index + indexTmp + TopKInputSelectScratchBytes(stride, rows, valueBytes);
}
} // namespace topkV2
#undef TOPK_INPUT_SELECT_CONSTEXPR

namespace topkV2 {
// Private mode0 marker: the host has budgeted two input buffers.
constexpr uint32_t INPUT_SELECT_PREFETCH_TILING_FLAG = 0x49534C32U;
constexpr uint32_t INPUT_SELECT_PREFETCH_MAX_ROWS = 6U;
#ifdef __CCE_AICORE__
__aicore__
#endif
    inline constexpr uint64_t
    TopKInputSelectPrefetchUbBytes(uint32_t stride, uint32_t rows, uint32_t valueBytes, uint32_t indexBytes)
{
    return TopKInputSelectUbBytes(stride, rows, valueBytes, indexBytes) + uint64_t(stride) * rows * valueBytes +
           INPUT_SELECT_LOAD_GUARD_BYTES;
}
} // namespace topkV2
#endif
