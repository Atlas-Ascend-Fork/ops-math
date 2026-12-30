/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2021-2021. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "masked_select_aicpu.h"
#include <array>
#include <algorithm>
#include <vector>
#include "Eigen/Core"
#include "securec.h"
#include "cpu_kernel_utils.h"
#include "cpu_types.h"
#include "log.h"
#include "status.h"
#include "broadcast_iterator.h"
#include "utils/kernel_util.h"

namespace {
constexpr uint32_t MASKED_SELECT_INPUT_NUM = 2;
constexpr uint32_t MASKED_SELECT_OUTPUT_NUM = 1;
constexpr int64_t PARALLEL_DATA_NUMS = 32 * 1000;
const char* const MASKED_SELECT = "MaskedSelect";
} // namespace

namespace aicpu {
uint32_t MaskedSelectCpuKernel::Compute(CpuKernelContext& ctx)
{
    // check params
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, MASKED_SELECT_INPUT_NUM, MASKED_SELECT_OUTPUT_NUM),
                        "[%s] check params failed.", MASKED_SELECT);

    // choose compute function depend on dataType
    auto xDataType = static_cast<DataType>(ctx.Input(kFirstInputIndex)->GetDataType());
    auto maskDataType = static_cast<DataType>(ctx.Input(kSecondInputIndex)->GetDataType());
    auto yDataType = static_cast<DataType>(ctx.Output(kFirstOutputIndex)->GetDataType());
    if (maskDataType != DT_BOOL) {
        KERNEL_LOG_ERROR("[%s] Data type of mask requires bool, but got data type [%s].", ctx.GetOpType().c_str(),
                         DTypeStr(maskDataType).c_str());
        return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
    }
    if (xDataType != yDataType) {
        KERNEL_LOG_ERROR("[%s] Data type of x and y requires same, but got data type [%s] and [%s].",
                         ctx.GetOpType().c_str(), DTypeStr(xDataType).c_str(), DTypeStr(yDataType).c_str());
        return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
    }
    switch (xDataType) {
        case DT_FLOAT16:
            return MaskedSelectCompute<Eigen::half>(ctx);
        case DT_BFLOAT16:
            return MaskedSelectCompute<Eigen::bfloat16>(ctx);
        case DT_FLOAT:
            return MaskedSelectCompute<float>(ctx);
        case DT_DOUBLE:
            return MaskedSelectCompute<double>(ctx);
        case DT_INT8:
            return MaskedSelectCompute<int8_t>(ctx);
        case DT_INT16:
            return MaskedSelectCompute<int16_t>(ctx);
        case DT_INT32:
            return MaskedSelectCompute<int32_t>(ctx);
        case DT_INT64:
            return MaskedSelectCompute<int64_t>(ctx);
        case DT_UINT8:
            return MaskedSelectCompute<uint8_t>(ctx);
        case DT_UINT16:
            return MaskedSelectCompute<uint16_t>(ctx);
        case DT_UINT32:
            return MaskedSelectCompute<uint32_t>(ctx);
        case DT_UINT64:
            return MaskedSelectCompute<uint64_t>(ctx);
        case DT_BOOL:
            return MaskedSelectCompute<bool>(ctx);
        default:
            KERNEL_LOG_ERROR("[%s] Data type of input is not support, input data type is [%s].",
                             ctx.GetOpType().c_str(), DTypeStr(xDataType).c_str());
            return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
    }
}

template <typename T>
uint32_t MaskedSelectCpuKernel::ParallelCompute(const CpuKernelContext& ctx, int64_t dataNum)
{
    const auto* x = static_cast<const T*>(ctx.Input(0)->GetData());
    const auto* mask = static_cast<const bool*>(ctx.Input(1)->GetData());
    auto* y = static_cast<T*>(ctx.Output(0)->GetData());

    // Only equal shapes reach this path. Schedule block IDs so the number of callbacks
    // cannot overflow the per-block metadata, even on hosts with many worker threads.
    constexpr int64_t maxBlocks = 100;
    constexpr int64_t minBlockSize = 1000;
    const int64_t blockSize = std::max(minBlockSize, (dataNum - 1) / maxBlocks + 1);
    const int64_t blocks = (dataNum - 1) / blockSize + 1;
    std::array<int64_t, maxBlocks> lengths{};
    auto work = [&](int64_t first, int64_t last) {
        for (int64_t block = first; block < last; ++block) {
            const int64_t start = block * blockSize;
            const int64_t end = start + std::min(blockSize, dataNum - start);
            int64_t count = 0;
            for (int64_t i = start; i < end; ++i) {
                if (mask[i]) {
                    y[start + count++] = x[i];
                }
            }
            lengths[block] = count;
        }
    };
    KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, blocks, 1, work), "MaskedSelect calculate failed.");

    int64_t validOffset = lengths[0];
    constexpr int64_t maxElements = SECUREC_MEM_MAX_LEN / sizeof(T);
    for (int64_t i = 1; i < blocks; ++i) {
        const int64_t copyLen = lengths[i];
        if (copyLen == 0) {
            continue;
        }
        const int64_t source = i * blockSize;
        KERNEL_CHECK_FALSE(validOffset >= 0 && validOffset <= source && copyLen > 0 && source <= dataNum &&
                               copyLen <= dataNum - source,
                           KERNEL_STATUS_PARAM_INVALID, "Invalid compaction range.");
        // Segments only move left. Forward chunks cannot overwrite a later chunk's source.
        for (int64_t moved = 0; moved < copyLen;) {
            const int64_t chunk = std::min(copyLen - moved, maxElements);
            const size_t bytes = static_cast<size_t>(chunk) * sizeof(T);
            const int ret = memmove_s(y + validOffset + moved, bytes, y + source + moved, bytes);
            KERNEL_CHECK_FALSE(ret == EOK, KERNEL_STATUS_PARAM_INVALID, "Memmove failed, result = [%d].", ret);
            moved += chunk;
        }
        validOffset += copyLen;
    }
    ctx.Output(0)->GetTensorShape()->SetDimSizes({validOffset});
    return static_cast<uint32_t>(KERNEL_STATUS_OK);
}

static void ChangeShapeLengths(std::vector<int64_t>& shapeA, std::vector<int64_t>& shapeB)
{
    size_t lenA = shapeA.size();
    size_t lenB = shapeB.size();

    // Pad the shorter shape with leading ones to make both shapes have equal length.
    while (lenA < lenB) {
        shapeA.insert(shapeA.begin(), 1);
        lenA++;
    }
    while (lenB < lenA) {
        shapeB.insert(shapeB.begin(), 1);
        lenB++;
    }
}

template <typename T>
uint32_t MaskedSelectCpuKernel::MaskedSelectCompute(const CpuKernelContext& ctx)
{
    T* x = reinterpret_cast<T*>(ctx.Input(0)->GetData());
    KERNEL_CHECK_NULLPTR(x, static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID), "[%s] get input_data[0] failed.",
                         MASKED_SELECT);
    bool* mask = reinterpret_cast<bool*>(ctx.Input(1)->GetData());
    KERNEL_CHECK_NULLPTR(mask, static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID), "[%s] get input_data[1] failed.",
                         MASKED_SELECT);
    T* y = reinterpret_cast<T*>(ctx.Output(0)->GetData());
    KERNEL_CHECK_NULLPTR(y, static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID), "[%s] get output_data[0] failed.",
                         MASKED_SELECT);

    auto inputShapeX = ctx.Input(0)->GetTensorShape()->GetDimSizes();
    auto inputShapeMask = ctx.Input(1)->GetTensorShape()->GetDimSizes();
    if (IsScalar(inputShapeX) && IsScalar(inputShapeMask)) {
        if (mask[0]) {
            y[0] = x[0];
            ctx.Output(0)->GetTensorShape()->SetDimSizes({1});
        } else {
            ctx.Output(0)->GetTensorShape()->SetDimSizes({0});
        }
        return static_cast<uint32_t>(KERNEL_STATUS_OK);
    }
    std::vector<int64_t> outputShape;
    auto ret = masked_select::GetBroadcastShape(inputShapeX, inputShapeMask, outputShape);
    KERNEL_CHECK_FALSE(ret == KERNEL_STATUS_OK, static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID),
                       "Shape of x and mask can't be broadcast.");
    ChangeShapeLengths(inputShapeX, inputShapeMask);
    int64_t tensorSize = 1;
    for (const int64_t& dimension : outputShape) {
        tensorSize *= dimension;
    }

    bool isShapeSame = inputShapeX == inputShapeMask;
    if (tensorSize >= PARALLEL_DATA_NUMS && isShapeSame) {
        return ParallelCompute<T>(ctx, tensorSize);
    }

    int64_t j = 0;
    masked_select::BroadcastIterator iter(inputShapeX, inputShapeMask, outputShape);
    iter.SetPos(0);
    for (int64_t i = 0; i < tensorSize; ++i) {
        if (mask[iter.GetInputPosB()]) {
            y[j++] = x[iter.GetInputPosA()];
        }
        iter.GenNextPos();
    }
    ctx.Output(0)->GetTensorShape()->SetDimSizes({j});
    return static_cast<uint32_t>(KERNEL_STATUS_OK);
}
REGISTER_CPU_KERNEL(MASKED_SELECT, MaskedSelectCpuKernel);
} // namespace aicpu
