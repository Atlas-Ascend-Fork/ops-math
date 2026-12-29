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
#include <numeric>
#include <vector>
#include <limits>
#include <string>
#include "gtest/gtest.h"
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"

namespace {
using namespace aicpu;
constexpr auto INVALID = KERNEL_STATUS_PARAM_INVALID;
template <typename T, typename I = int64_t>
void Check(DataType type, std::vector<T> src, std::vector<I> srcSize, std::vector<I> dstStride, I offset,
           const std::vector<T>& expected, uint32_t status = KERNEL_STATUS_OK, DataType indexType = DT_INT64,
           I rows = 2, int64_t offsetCount = 1, DataType srcType = DT_UNDEFINED, DataType outType = DT_UNDEFINED)
{
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "ViewCopy", "ViewCopy");
    std::vector<T> dst(expected.size(), T(-1));
    T srcSentinel = 1;
    T dstSentinel = -1;
    auto* dstData = dst.empty() ? &dstSentinel : dst.data();
    auto* srcData = src.empty() ? &srcSentinel : src.data();
    I dstSize[] = {rows, 2};
    I srcStride[] = {2, 1};
    I srcOffset = 0;
    I offsets[] = {offset, 1};
    int64_t length = static_cast<int64_t>(expected.size());
    builder.Input({"dst", type, {length}, dstData})
        .Input({"dst_size", indexType, {2}, dstSize})
        .Input({"dst_stride", indexType, {static_cast<int64_t>(dstStride.size())}, dstStride.data()})
        .Input({"dst_storage_offset", indexType, {offsetCount}, offsets})
        .Input({"src", srcType == DT_UNDEFINED ? type : srcType, {static_cast<int64_t>(src.size())}, srcData})
        .Input({"src_size", indexType, {2}, srcSize.data()})
        .Input({"src_stride", indexType, {2}, srcStride})
        .Input({"src_storage_offset", indexType, {1}, &srcOffset})
        .Output({"dst", outType == DT_UNDEFINED ? type : outType, {length}, dstData});
    RUN_KERNEL(node, HOST, status);
    if (status == KERNEL_STATUS_OK) {
        EXPECT_EQ(dst, expected);
        EXPECT_EQ(dstSentinel, T(-1));
    }
}
TEST(ViewCopyTest, OverlappingDestination)
{
    constexpr int64_t rows = 200;
    std::vector<int64_t> src(rows * 2);
    std::iota(src.begin(), src.end(), 1);
    // The last logical write wins for each destination address.
    Check<int64_t, int64_t>(DT_INT64, src, {rows, 2}, {0, 1}, 0, {src[src.size() - 2], src.back()}, KERNEL_STATUS_OK,
                            DT_INT64, rows);
    std::vector<int64_t> expected(rows + 1);
    for (int64_t i = 0; i < rows; ++i) {
        expected[i] = src[2 * i];
    }
    expected.back() = src.back();
    Check<int64_t, int64_t>(DT_INT64, src, {rows, 2}, {1, 1}, 0, expected, KERNEL_STATUS_OK, DT_INT64, rows);
}
TEST(ViewCopyTest, OverlappingColumns)
{
    constexpr int64_t rows = 200;
    std::vector<int64_t> src(rows * 2);
    std::iota(src.begin(), src.end(), 1);
    std::vector<int64_t> expected(rows);
    for (int64_t i = 0; i < rows; ++i) {
        expected[i] = src[2 * i + 1];
    }
    Check<int64_t, int64_t>(DT_INT64, src, {rows, 2}, {1, 0}, 0, expected, KERNEL_STATUS_OK, DT_INT64, rows);
}
TEST(ViewCopyTest, TransposeAndBroadcast)
{
    constexpr int64_t rows = 200;
    std::vector<int64_t> src(rows * 2);
    std::iota(src.begin(), src.end(), 1);
    std::vector<int64_t> expected(src.size());
    for (int64_t i = 0; i < rows; ++i) {
        expected[i] = src[2 * i];
        expected[rows + i] = src[2 * i + 1];
    }
    Check<int64_t, int64_t>(DT_INT64, src, {rows, 2}, {1, rows}, 0, expected, KERNEL_STATUS_OK, DT_INT64, rows);
    std::fill_n(expected.begin(), rows, 1);
    std::fill_n(expected.begin() + rows, rows, 2);
    Check<int64_t, int64_t>(DT_INT64, {1, 2}, {1, 2}, {1, rows}, 0, expected, KERNEL_STATUS_OK, DT_INT64, rows);
}
TEST(ViewCopyTest, OffsetFirstElement)
{
    Check<float, int64_t>(DT_FLOAT, {1, 2, 3, 4}, {2, 2}, {2, 1}, 0, {1, 2, 3, 4}, KERNEL_STATUS_OK, DT_INT64, 2, 2);
    Check<float, int64_t>(DT_FLOAT, {1, 2, 3, 4}, {2, 2}, {2, 1}, 0, {-1, -1, -1, -1}, INVALID, DT_INT64, 2, 0);
}
TEST(ViewCopyTest, StorageWidths)
{
    Check<float, int64_t>(DT_FLOAT, {1, 2, 3, 4}, {2, 2}, {2, 1}, 0, {1, 2, 3, 4}, KERNEL_STATUS_OK, DT_INT64, 2, 1,
                          DT_INT32);
    Check<float, int64_t>(DT_FLOAT, {1, 2, 3, 4}, {2, 2}, {2, 1}, 0, {1, 2, 3, 4}, KERNEL_STATUS_OK, DT_INT64, 2, 1,
                          DT_FLOAT, DT_INT32);
    Check<float, int64_t>(DT_FLOAT, {1, 2, 3, 4}, {2, 2}, {2, 1}, 0, {-1, -1, -1, -1}, INVALID, DT_INT64, 2, 1,
                          DT_INT16);
}
TEST(ViewCopyTest, Gap)
{
    Check<float, int64_t>(DT_FLOAT, {1, 2, 3, 4}, {2, 2}, {4, 2}, 1, {-1, 1, -1, 2, -1, 3, -1, 4});
}
TEST(ViewCopyTest, ReverseRows) { Check<float, int64_t>(DT_FLOAT, {1, 2, 3, 4}, {2, 2}, {-2, 1}, 2, {3, 4, 1, 2}); }
TEST(ViewCopyTest, Broadcast)
{
    Check<double, int32_t>(DT_DOUBLE, {1, 2}, {1, 2}, {2, 1}, 0, {1, 2, 1, 2}, KERNEL_STATUS_OK, DT_INT32);
}
TEST(ViewCopyTest, Contiguous) { Check<int64_t, int64_t>(DT_INT64, {1, 2, 3, 4}, {2, 2}, {2, 1}, 0, {1, 2, 3, 4}); }
TEST(ViewCopyTest, PastEnd) { Check<float, int64_t>(DT_FLOAT, {1, 2, 3, 4}, {2, 2}, {2, 1}, 1, {0, 0, 0, 0}, INVALID); }
TEST(ViewCopyTest, NegativeOffset)
{
    Check<float, int64_t>(DT_FLOAT, {1, 2, 3, 4}, {2, 2}, {2, 1}, -1, {0, 0, 0, 0}, INVALID);
}
TEST(ViewCopyTest, BadBroadcast)
{
    Check<float, int64_t>(DT_FLOAT, {1, 2, 3, 4}, {2, 3}, {2, 1}, 0, {0, 0, 0, 0}, INVALID);
}
TEST(ViewCopyTest, Overflow)
{
    Check<float, int64_t>(DT_FLOAT, {1, 2, 3, 4}, {2, 2}, {std::numeric_limits<int64_t>::max(), 1}, 0, {0, 0, 0, 0},
                          INVALID);
}
TEST(ViewCopyTest, BadStride) { Check<float, int64_t>(DT_FLOAT, {1, 2, 3, 4}, {2, 2}, {2}, 0, {0, 0, 0, 0}, INVALID); }
TEST(ViewCopyTest, BadIndexType)
{
    Check<float, int64_t>(DT_FLOAT, {1, 2, 3, 4}, {2, 2}, {2, 1}, 0, {0, 0, 0, 0}, INVALID, DT_FLOAT);
}
TEST(ViewCopyTest, LargeSingletonStride)
{
    constexpr int64_t stride = int64_t{1} << 33;
    Check<float, int64_t>(DT_FLOAT, {1, 2}, {1, 2}, {stride, 1}, 0, {1, 2}, KERNEL_STATUS_OK, DT_INT64, 1);
}
TEST(ViewCopyTest, EmptyView)
{
    Check<float, int64_t>(DT_FLOAT, {1, 2, 3, 4}, {0, 2}, {2, 1}, 0, {-1, -1, -1, -1}, KERNEL_STATUS_OK, DT_INT64, 0);
}
TEST(ViewCopyTest, EmptyBroadcast)
{
    Check<float, int64_t>(DT_FLOAT, {1, 2}, {1, 2}, {2, 1}, 0, {-1, -1}, KERNEL_STATUS_OK, DT_INT64, 0);
}
TEST(ViewCopyTest, NullStorage)
{
    for (int64_t length : {0, 1}) {
        auto node = CpuKernelUtils::CreateNodeDef();
        NodeDefBuilder builder(node.get(), "ViewCopy", "ViewCopy");
        int64_t stride = 1;
        int64_t offset = 0;
        builder.Input({"dst", DT_FLOAT, {length}, nullptr})
            .Input({"dst_size", DT_INT64, {1}, &length})
            .Input({"dst_stride", DT_INT64, {1}, &stride})
            .Input({"dst_storage_offset", DT_INT64, {1}, &offset})
            .Input({"src", DT_FLOAT, {length}, nullptr})
            .Input({"src_size", DT_INT64, {1}, &length})
            .Input({"src_stride", DT_INT64, {1}, &stride})
            .Input({"src_storage_offset", DT_INT64, {1}, &offset})
            .Output({"dst", DT_FLOAT, {length}, nullptr});
        RUN_KERNEL(node, HOST, length == 0 ? KERNEL_STATUS_OK : INVALID);
    }
}
TEST(ViewCopyTest, EmptyStorage)
{
    Check<float, int64_t>(DT_FLOAT, {}, {0, 2}, {2, 1}, 0, {}, KERNEL_STATUS_OK, DT_INT64, 0);
    Check<float, int64_t>(DT_FLOAT, {1, 2}, {1, 2}, {2, 1}, 0, {}, KERNEL_STATUS_OK, DT_INT64, 0);
    Check<float, int64_t>(DT_FLOAT, {}, {0, 2}, {2, 1}, -1, {}, INVALID, DT_INT64, 0);
    Check<float, int64_t>(DT_FLOAT, {}, {0, 2}, {2, 1}, 1, {}, INVALID, DT_INT64, 0);
    Check<float, int64_t>(DT_FLOAT, {}, {2, 2}, {2, 1}, 0, {}, INVALID);
}
TEST(ViewCopyTest, InvalidEmptyView)
{
    Check<float, int64_t>(DT_FLOAT, {1, 2}, {0, 2}, {2, 1}, 2, {-1, -1}, INVALID, DT_INT64, 0);
    Check<float, int64_t>(DT_FLOAT, {1, 2}, {0, 2}, {2, 1}, 0, {-1, -1}, INVALID);
}
} // namespace
