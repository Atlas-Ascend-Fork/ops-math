/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Run ReduceAny on Ascend 950PR or 950DT.
#include <cstdio>
#include <vector>
#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_any.h"

namespace {
struct Resources {
    int32_t deviceId = 0;
    bool initialized = false;
    bool deviceSet = false;
    bool pending = false;
    aclrtStream stream = nullptr;
    aclTensor* self = nullptr;
    aclTensor* out = nullptr;
    aclIntArray* dim = nullptr;
    aclOpExecutor* executor = nullptr;
    void* selfData = nullptr;
    void* outData = nullptr;
    void* workspace = nullptr;

    Resources() = default;
    Resources(const Resources&) = delete;
    Resources& operator=(const Resources&) = delete;

    ~Resources()
    {
        if (pending) {
            aclrtSynchronizeStream(stream);
        }
        if (executor != nullptr) {
            aclDestroyAclOpExecutor(executor);
        }
        if (out != nullptr) {
            aclDestroyTensor(out);
        }
        if (dim != nullptr) {
            aclDestroyIntArray(dim);
        }
        if (self != nullptr) {
            aclDestroyTensor(self);
        }
        for (auto address : {workspace, outData, selfData}) {
            if (address != nullptr) {
                aclrtFree(address);
            }
        }
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
        }
        if (deviceSet) {
            aclrtResetDevice(deviceId);
        }
        if (initialized) {
            aclFinalize();
        }
    }
};

bool Check(int status, const char* operation)
{
    if (status != ACL_SUCCESS) {
        printf("%s failed with error %d.\n", operation, status);
        return false;
    }
    return true;
}

template <typename T>
bool CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, aclDataType dataType,
                     void*& deviceAddr, aclTensor*& tensor)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (size_t i = shape.size(); i > 1; --i) {
        strides[i - 2] = shape[i - 1] * strides[i - 1];
    }
    const auto size = hostData.size() * sizeof(T);
    // Resources owns the allocation immediately, including on copy or descriptor failure.
    if (!Check(aclrtMalloc(&deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc") ||
        !Check(aclrtMemcpy(deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy")) {
        return false;
    }
    tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                             shape.data(), shape.size(), deviceAddr);
    if (tensor == nullptr) {
        printf("aclCreateTensor failed.\n");
        return false;
    }
    return true;
}
} // namespace

int main()
{
    Resources resources;
    resources.initialized = Check(aclInit(nullptr), "aclInit");
    if (!resources.initialized) {
        return 1;
    }
    resources.deviceSet = Check(aclrtSetDevice(resources.deviceId), "aclrtSetDevice");
    if (!resources.deviceSet || !Check(aclrtCreateStream(&resources.stream), "aclrtCreateStream")) {
        return 1;
    }

    const std::vector<int32_t> input = {0, 1, 0, 3, 0, 5, 0, 7};
    std::vector<uint8_t> result = {0, 0};
    const std::vector<int64_t> axes = {0};
    if (!CreateAclTensor(input, {4, 2}, aclDataType::ACL_INT32, resources.selfData, resources.self) ||
        !CreateAclTensor(result, {1, 2}, aclDataType::ACL_BOOL, resources.outData, resources.out)) {
        return 1;
    }
    resources.dim = aclCreateIntArray(axes.data(), axes.size());
    if (resources.dim == nullptr) {
        printf("aclCreateIntArray failed.\n");
        return 1;
    }

    uint64_t workspaceSize = 0;
    constexpr bool keepDim = true;
    if (!Check(aclnnAnyGetWorkspaceSize(resources.self, resources.dim, keepDim, resources.out, &workspaceSize,
                                        &resources.executor),
               "aclnnAnyGetWorkspaceSize")) {
        return 1;
    }
    // Keep ownership of the executor across workspace allocation and submission.
    if (!Check(aclSetAclOpExecutorRepeatable(resources.executor), "aclSetAclOpExecutorRepeatable")) {
        return 1;
    }
    if (workspaceSize > 0 &&
        !Check(aclrtMalloc(&resources.workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "workspace allocation")) {
        return 1;
    }
    resources.pending = true;
    if (!Check(aclnnAny(resources.workspace, workspaceSize, resources.executor, resources.stream), "aclnnAny") ||
        !Check(aclrtSynchronizeStream(resources.stream), "aclrtSynchronizeStream")) {
        return 1;
    }
    resources.pending = false;
    if (!Check(aclrtMemcpy(result.data(), result.size(), resources.outData, result.size(), ACL_MEMCPY_DEVICE_TO_HOST),
               "result copy")) {
        return 1;
    }
    for (size_t i = 0; i < result.size(); ++i) {
        printf("result[%zu] is %hhu\n", i, result[i]);
    }
    return 0;
}
