<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# aclnnAny

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->

## Function

For each dimension in the given `dim`, if any element corresponding to that dimension in the input tensor evaluates to True, returns True; otherwise, returns False. If `keepdim` is True, the output tensor has the same number of dimensions as the input; otherwise, the `dim` dimensions are squeezed, resulting in the output tensor having `len(dim)` fewer dimensions.

For example: if the input tensor has a shape of $(A\times B \times C \times D)$ and `dim` is [0, 2], the output tensor has a shape of $(B \times D)$, with two fewer dimensions than the input.

Truthiness is evaluated as non-zero: non-zero integers are True; for floating-point values, NaN, Inf, subnormal and other non-zero values are True, while +0.0 and -0.0 are False.

## Function Prototype

Each operator uses a [two-phase API](../../../../docs/en/context/two_phase_api.md). You must call the "aclnnAnyGetWorkspaceSize" API first to obtain the input parameters and calculate the required workspace size based on the process, and then call the "aclnnAny" API to perform the computation.

```Cpp
aclnnStatus aclnnAnyGetWorkspaceSize(
  const aclTensor   *self,
  const aclIntArray *dim,
  bool               keepdim,
  aclTensor         *out,
  uint64_t          *workspaceSize,
  aclOpExecutor    **executor)
```

```Cpp
aclnnStatus aclnnAny(
  void             *workspace,
  uint64_t          workspaceSize,
  aclOpExecutor    *executor,
  const aclrtStream stream)
```

## aclnnAnyGetWorkspaceSize

- **Parameters:**

    <table style="table-layout: fixed; width: 1494px"><colgroup>
    <col style="width: 154px">
    <col style="width: 125px">
    <col style="width: 259px">
    <col style="width: 209px">
    <col style="width: 334px">
    <col style="width: 124px">
    <col style="width: 138px">
    <col style="width: 151px">
    </colgroup>
    <thead>
      <tr>
        <th>Parameter</th>
        <th>Input/Output</th>
        <th>Description</th>
        <th>Instruction</th>
        <th>Data Type</th>
        <th>Data Format</th>
        <th>Dimension (shape)</th>
        <th>Non-contiguous Tensor</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>self</td>
        <td>Input</td>
        <td>Input tensor.</td>
        <td>Empty tensors are supported. When self is an empty tensor, all elements of out are False.</td>
        <td>BOOL, INT8, UINT8, INT16, INT32, INT64, BFLOAT16, FLOAT16, FLOAT, DOUBLE</td>
        <td>ND</td>
        <td>0-8</td>
        <td>√</td>
      </tr>
      <tr>
        <td>dim</td>
        <td>Input</td>
        <td>Dimension to reduce.</td>
        <td>The value must be within the range of the input tensor dimensions. Negative values are supported. Range: [-self.dim(), self.dim() - 1]. If the length of dim is 0, reduce over all axes. Duplicate values in dim (including duplicates after negative-index normalization) are deduplicated.</td>
        <td>INT64</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>keepdim</td>
        <td>Input</td>
        <td>Whether the dimension of the reduced axis is kept.</td>
        <td>-</td>
        <td>BOOL</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>out</td>
        <td>Output</td>
        <td>Output tensor.</td>
        <td>Empty tensors are supported. The shape must be the same as the shape derived from self, dim, and keepdim.</td>
        <td>BOOL, UINT8</td>
        <td>ND</td>
        <td>0-8</td>
        <td>√</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>Output</td>
        <td>Returns the size of the Device-side-requested workspace.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>Output</td>
        <td>Returns the op executor, which contains the operator computation flow.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
    </tbody>
    </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

    <table style="table-layout: fixed; width: 1149px"><colgroup>
    <col style="width: 288px">
    <col style="width: 114px">
    <col style="width: 747px">
    </colgroup>
    <thead>
      <tr>
        <th>Error Code</th>
        <th>Error code</th>
        <th>Description</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>ACLNN_ERR_PARAM_NULLPTR</td>
        <td>161001</td>
        <td>self, out, dim, workspaceSize, or executor is a null pointer.</td>
      </tr>
      <tr>
        <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
        <td rowspan="4">161002</td>
        <td>The data type of self or out is not in the supported range.</td>
      </tr>
      <tr>
        <td>The dimension specified by dim is out of the valid range.</td>
      </tr>
      <tr>
        <td>The number of dimensions of self or out is greater than 8.</td>
      </tr>
      <tr>
        <td>The shape of out is inconsistent with the shape derived from self, dim, and keepdim.</td>
      </tr>
    </tbody>
    </table>

## aclnnAny

- **Parameters:**

    <table style="table-layout: fixed; width: 1149px"><colgroup>
    <col style="width: 153px">
    <col style="width: 124px">
    <col style="width: 872px">
    </colgroup>
    <thead>
      <tr>
        <th>Parameter</th>
        <th>Input/Output</th>
        <th>Description</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>workspace</td>
        <td>Input</td>
        <td>Device side-requested workspace memory address.</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>Input</td>
        <td>Device side-requested workspace size, obtained by the first-phase API aclnnAnyGetWorkspaceSize.</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>Input</td>
        <td>Executor of the op. It contains the operator computation flow.</td>
      </tr>
      <tr>
        <td>stream</td>
        <td>Input</td>
        <td>Specifies the Stream for executing tasks.</td>
      </tr>
    </tbody>
    </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation:
  - aclnnAny defaults to a deterministic implementation.

## Example

The following sample code is for reference only. For details about compilation and execution, see [Compile and Run Samples](../../../../docs/en/context/compile_and_run_sample.md).

```Cpp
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
```
