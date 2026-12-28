/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pinverse_aicpu.h"
#include "cpu_kernel_utils.h"
#include "utils/kernel_util.h"
#include <Eigen/Dense>
namespace aicpu {
namespace {
constexpr size_t MATRIX_RANK = 2;
constexpr uint32_t INPUT_COUNT = 1;
constexpr uint32_t OUTPUT_COUNT = 1;
constexpr const char* PINVERSE_OP_NAME = "Pinverse";
template <typename T>
uint32_t PseudoInverse(const CpuKernelContext& ctx, int64_t rows, int64_t cols)
{
    const auto* attr = ctx.GetAttr("rcond");
    const T threshold = attr ? attr->GetFloat() : 0;
    KERNEL_CHECK_FALSE(threshold >= 0, KERNEL_STATUS_PARAM_INVALID, "rcond must be nonnegative, got %g.",
                       static_cast<double>(threshold));
    using Matrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    const Eigen::Map<const Matrix> input(static_cast<const T*>(ctx.Input(0)->GetData()), rows, cols);
    Eigen::Map<Matrix> output(static_cast<T*>(ctx.Output(0)->GetData()), cols, rows);
    const auto svd = input.jacobiSvd(Eigen::ComputeThinU | Eigen::ComputeThinV);
    KERNEL_CHECK_FALSE(svd.info() == Eigen::Success, KERNEL_STATUS_INNER_ERROR, "SVD failed for a %ld x %ld matrix.",
                       rows, cols);
    auto inverse = svd.singularValues();
    for (Eigen::Index i = 0; i < inverse.size(); ++i) {
        inverse(i) = inverse(i) > threshold ? T(1) / inverse(i) : T(0);
    }
    output = svd.matrixV() * inverse.asDiagonal() * svd.matrixU().transpose();
    return KERNEL_STATUS_OK;
}
} // namespace
uint32_t PinverseCpuKernel::Compute(CpuKernelContext& ctx)
{
    const auto status = NormalCheck(ctx, INPUT_COUNT, OUTPUT_COUNT);
    if (status != KERNEL_STATUS_OK) {
        return status;
    }

    const auto input = ctx.Input(0)->GetTensorShape()->GetDimSizes();
    const auto output = ctx.Output(0)->GetTensorShape()->GetDimSizes();
    KERNEL_CHECK_FALSE(input.size() == MATRIX_RANK && output.size() == MATRIX_RANK && input[0] > 0 && input[1] > 0 &&
                           output[0] == input[1] && output[1] == input[0] &&
                           ctx.Input(0)->GetDataType() == ctx.Output(0)->GetDataType(),
                       KERNEL_STATUS_PARAM_INVALID,
                       "Expected a nonempty matrix and transposed output of the same type, got input [%s] type %d and "
                       "output [%s] type %d.",
                       VectorToString(input).c_str(), static_cast<int>(ctx.Input(0)->GetDataType()),
                       VectorToString(output).c_str(), static_cast<int>(ctx.Output(0)->GetDataType()));
    switch (ctx.Input(0)->GetDataType()) {
        case DT_DOUBLE:
            return PseudoInverse<double>(ctx, input[0], input[1]);
        case DT_FLOAT:
            return PseudoInverse<float>(ctx, input[0], input[1]);
        default:
            KERNEL_LOG_ERROR("[%s] Unsupported input type %d.", ctx.GetOpType().c_str(),
                             static_cast<int>(ctx.Input(0)->GetDataType()));
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

REGISTER_CPU_KERNEL(PINVERSE_OP_NAME, PinverseCpuKernel);
} // namespace aicpu
