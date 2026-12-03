/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_pow.h"

namespace {
constexpr int32_t DEVICE_ID = 0;
// Matches the FP32 PowTensorScalar API UT tolerance.
constexpr float RTOL = 0.0001f;
constexpr float ATOL = 0.0001f;

void Check(aclError status, const char* action)
{
    if (status != ACL_SUCCESS) {
        std::cerr << action << " failed: " << status << '\n';
        std::exit(EXIT_FAILURE);
    }
}

class DeviceVector {
public:
    explicit DeviceVector(const std::vector<float>& values) : bytes_(values.size() * sizeof(float))
    {
        Check(aclrtMalloc(&data_, bytes_, ACL_MEM_MALLOC_HUGE_FIRST), "Allocate tensor");
        Check(aclrtMemcpy(data_, bytes_, values.data(), bytes_, ACL_MEMCPY_HOST_TO_DEVICE), "Copy tensor to device");
        const int64_t length = static_cast<int64_t>(values.size());
        constexpr int64_t stride = 1;
        tensor = aclCreateTensor(&length, 1, ACL_FLOAT, &stride, 0, ACL_FORMAT_ND, &length, 1, data_);
        if (tensor == nullptr) {
            Check(ACL_ERROR_FAILURE, "Create tensor");
        }
    }

    ~DeviceVector()
    {
        aclDestroyTensor(tensor);
        aclrtFree(data_);
    }

    std::vector<float> Read() const
    {
        std::vector<float> values(bytes_ / sizeof(float));
        Check(aclrtMemcpy(values.data(), bytes_, data_, bytes_, ACL_MEMCPY_DEVICE_TO_HOST), "Read output");
        return values;
    }

    aclTensor* tensor = nullptr;

private:
    void* data_ = nullptr;
    size_t bytes_ = 0;
};

bool Matches(float result, float expected)
{
    if (std::isnan(expected)) {
        return std::isnan(result);
    }
    if (!std::isfinite(expected) || !std::isfinite(result)) {
        return result == expected;
    }
    return std::abs(result - expected) <= ATOL + RTOL * std::abs(expected);
}

bool Run(aclrtStream stream, const std::vector<float>& values, float exponent, bool inplace)
{
    DeviceVector self(values);
    DeviceVector out(std::vector<float>(values.size(), -12345.0f));
    auto scalar = aclCreateScalar(&exponent, ACL_FLOAT);
    if (scalar == nullptr) {
        Check(ACL_ERROR_FAILURE, "Create exponent");
    }
    uint64_t size = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = inplace ? aclnnInplacePowTensorScalarGetWorkspaceSize(self.tensor, scalar, &size, &executor) :
                         aclnnPowTensorScalarGetWorkspaceSize(self.tensor, scalar, out.tensor, &size, &executor);
    Check(ret, "GetWorkspaceSize");
    void* workspace = nullptr;
    if (size != 0) {
        Check(aclrtMalloc(&workspace, size, ACL_MEM_MALLOC_HUGE_FIRST), "Allocate workspace");
    }
    ret = inplace ? aclnnInplacePowTensorScalar(workspace, size, executor, stream) :
                    aclnnPowTensorScalar(workspace, size, executor, stream);
    Check(ret, "Execute PowTensorScalar");
    Check(aclrtSynchronizeStream(stream), "Synchronize stream");
    const auto actual = inplace ? self.Read() : out.Read();
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclDestroyScalar(scalar);

    size_t mismatches = 0;
    size_t firstMismatch = values.size();
    for (size_t i = 0; i < values.size(); ++i) {
        const float expected = std::pow(values[i], exponent);
        if (!Matches(actual[i], expected)) {
            ++mismatches;
            if (firstMismatch == values.size()) {
                firstMismatch = i;
            }
        }
    }
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10)
              << (mismatches == 0 ? "[PASS] " : "[FAIL] ") << "exponent=" << exponent << " inplace=" << inplace
              << " count=" << values.size() << " mismatches=" << mismatches;
    if (mismatches != 0) {
        std::cout << " first_index=" << firstMismatch << " expected=" << std::pow(values[firstMismatch], exponent);
    }
    std::cout << '\n';
    return mismatches == 0;
}
} // namespace

int main()
{
    Check(aclInit(nullptr), "Initialize ACL");
    Check(aclrtSetDevice(DEVICE_ID), "Set device");
    aclrtStream stream = nullptr;
    Check(aclrtCreateStream(&stream), "Create stream");
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> values{0.125f, 4.0f, 10.0f, 1.0f, -2.0f, 3.25f, 0.25f};
    bool passed = true;
    for (const float exact : {-2.0f, -1.0f, -0.5f, 0.5f, 1.0f, 2.0f, 3.0f}) {
        passed &= Run(stream, values, exact, false);
        passed &= Run(stream, values, std::nextafter(exact, -inf), false);
        passed &= Run(stream, values, std::nextafter(exact, inf), false);
    }
    for (float exponent : {0.0f, 1.25f, nan, inf, -inf}) {
        passed &= Run(stream, values, exponent, false);
    }
    std::vector<float> larger(10003);
    for (size_t i = 0; i < larger.size(); ++i) {
        larger[i] = values[i % values.size()];
    }
    passed &= Run(stream, larger, std::nextafter(2.0f, inf), false);
    passed &= Run(stream, larger, std::nextafter(2.0f, inf), true);
    passed &= Run(stream, larger, 2.0f, true);
    Check(aclrtDestroyStream(stream), "Destroy stream");
    Check(aclrtResetDevice(DEVICE_ID), "Reset device");
    Check(aclFinalize(), "Finalize ACL");
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
