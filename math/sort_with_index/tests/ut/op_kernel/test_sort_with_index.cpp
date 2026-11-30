/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include "tikicpulib.h"
#include "tiling_case_executor.h"
#include "../../../op_host/arch22/sort_with_index_tiling_arch22.h"

void LaunchSortWithIndex(bool bf16, uint64_t key, size_t blocks, uint8_t* x, uint8_t* index, uint8_t* y,
                         uint8_t* sortedIndex, uint8_t* workspace, uint8_t* tiling);

namespace {
struct SortCase {
    int64_t rows;
    int64_t length;
    int64_t key;
    bool bf16;
};

struct Sample {
    uint16_t inputBits;
    uint16_t outputBits;
    int rank;
};

using GmBuffer = std::unique_ptr<uint8_t, void (*)(void*)>;
using SortParam = std::tuple<SortCase, bool>;

GmBuffer AllocateGm(size_t bytes)
{
    constexpr size_t alignment = 32;
    return GmBuffer(static_cast<uint8_t*>(AscendC::GmAlloc((bytes + alignment - 1) / alignment * alignment)),
                    AscendC::GmFree);
}

int32_t IndexPayload(size_t position)
{
    if (position == 0) {
        return std::numeric_limits<int32_t>::min();
    }
    if (position == 1) {
        return std::numeric_limits<int32_t>::max();
    }
    const int32_t magnitude = static_cast<int32_t>(position) + 1;
    return position % 2 == 0 ? -magnitude : magnitude;
}

class SortWithIndexKernelTest : public testing::TestWithParam<SortParam> {
protected:
    void CheckStableSort(bool allEqual)
    {
        const auto& [test, descending] = GetParam();
        const ge::DataType dtype = test.bf16 ? ge::DT_BF16 : ge::DT_FLOAT16;
        const gert::StorageShape shape({test.rows, test.length}, {test.rows, test.length});
        using Tensor = gert::TilingContextPara::TensorDescription;
        const Tensor values{shape, dtype, ge::FORMAT_ND};
        const Tensor indices{shape, ge::DT_INT32, ge::FORMAT_ND};
        optiling::SortWithIndexCompileInfoA2 compileInfo{40, 196608, 0};
        const gert::TilingContextPara context("SortWithIndex", {values, indices}, {values, indices},
                                              {{"axis", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)},
                                               {"descending", Ops::Math::AnyValue::CreateFrom<bool>(descending)},
                                               {"stable", Ops::Math::AnyValue::CreateFrom<bool>(true)}},
                                              &compileInfo);
        TilingInfo tiling;
        ASSERT_TRUE(ExecuteTiling(context, tiling));
        ASSERT_EQ(tiling.tilingKey, test.key);
        ASSERT_GT(tiling.blockNum, 0U);
        if (test.key == 8) {
            ASSERT_GT(tiling.blockNum, static_cast<size_t>(test.rows));
        }
        ASSERT_EQ(tiling.workspaceSizes.size(), 1U);

        const size_t count = test.rows * test.length;
        const size_t valueBytes = count * sizeof(uint16_t);
        const size_t indexBytes = count * sizeof(int32_t);
        auto x = AllocateGm(valueBytes);
        auto index = AllocateGm(indexBytes);
        auto y = AllocateGm(valueBytes);
        auto sortedIndex = AllocateGm(indexBytes);
        auto workspace = AllocateGm(std::max<int64_t>(tiling.workspaceSizes[0], 32));
        auto data = AllocateGm(tiling.tilingDataSize);
        ASSERT_TRUE(x && index && y && sortedIndex && workspace && data);

        const uint16_t one = test.bf16 ? 0x3f80 : 0x3c00;
        const uint16_t minusOne = one | 0x8000;
        const uint16_t nan = test.bf16 ? 0x7fc1 : 0x7e01;
        const uint16_t outputNan = test.bf16 ? 0x7fff : nan;
        // Signed zeros have the same rank and keep their original value bits.
        const std::array<Sample, 7> samples{{
            {one, one, 2},
            {0x8000, 0x8000, 1},
            {nan, outputNan, 3},
            {0, 0, 1},
            {minusOne, minusOne, 0},
            {one, one, 2},
            {0, 0, 1},
        }};
        const auto sampleAt = [&](size_t position) -> const Sample& {
            return samples[allEqual ? 0 : position % samples.size()];
        };
        auto* input = reinterpret_cast<uint16_t*>(x.get());
        auto* payload = reinterpret_cast<int32_t*>(index.get());
        for (size_t i = 0; i < count; ++i) {
            input[i] = sampleAt(i).inputBits;
            payload[i] = IndexPayload(i);
        }
        std::memset(y.get(), 0, valueBytes);
        std::memset(sortedIndex.get(), 0, indexBytes);
        std::memcpy(data.get(), tiling.tilingData.get(), tiling.tilingDataSize);
        LaunchSortWithIndex(test.bf16, tiling.tilingKey, tiling.blockNum, x.get(), index.get(), y.get(),
                            sortedIndex.get(), workspace.get(), data.get());

        const auto* actualValues = reinterpret_cast<const uint16_t*>(y.get());
        const auto* actualIndices = reinterpret_cast<const int32_t*>(sortedIndex.get());
        std::vector<size_t> positions(test.length);
        for (int64_t row = 0; row < test.rows; ++row) {
            const size_t start = row * test.length;
            std::iota(positions.begin(), positions.end(), start);
            std::stable_sort(positions.begin(), positions.end(), [&](size_t left, size_t right) {
                const int leftRank = sampleAt(left).rank;
                const int rightRank = sampleAt(right).rank;
                return descending ? leftRank > rightRank : leftRank < rightRank;
            });
            for (size_t column = 0; column < positions.size(); ++column) {
                const size_t in = positions[column];
                const size_t out = start + column;
                ASSERT_EQ(actualValues[out], sampleAt(in).outputBits) << "row " << row << ", column " << column;
                ASSERT_EQ(actualIndices[out], IndexPayload(in)) << "row " << row << ", column " << column;
            }
        }
    }
};

TEST_P(SortWithIndexKernelTest, MixedSpecialValues) { CheckStableSort(false); }

TEST_P(SortWithIndexKernelTest, AllEqualValues) { CheckStableSort(true); }

INSTANTIATE_TEST_SUITE_P(Arch22, SortWithIndexKernelTest,
                         testing::Combine(testing::Values(SortCase{1, 2049, 6, false}, SortCase{1, 5601, 8, false},
                                                          SortCase{21, 11745, 9, false}, SortCase{1, 2049, 6, true},
                                                          SortCase{1, 5089, 8, true}, SortCase{21, 11745, 9, true}),
                                          testing::Bool()),
                         ([](const testing::TestParamInfo<SortParam>& info) {
                             const auto& [test, descending] = info.param;
                             return std::string(test.bf16 ? "BF16" : "FP16") + "_Key" + std::to_string(test.key) +
                                    (descending ? "_Descending" : "_Ascending");
                         }));
} // namespace
