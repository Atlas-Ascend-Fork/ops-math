<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# aclnnTriangularSolve

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->

## Function

- Description: Solves a system of equations with a square upper or lower triangular invertible matrix A and multiple right-hand sides b.
- Formula:

  $$
  AX = b
  $$

  Where $A$ is an upper triangular square matrix (or a lower triangular square matrix when upper is false), with no zero elements on its main diagonal. $b$ and $A$ are two-dimensional matrices or batches of two-dimensional matrices. When the input is a batch, the returned output $X$ is also the corresponding batch. When the main diagonal of $A$ contains zeros, or elements very close to zero, and unitriangular is false, the output may contain $NaN$.

## Function Prototype

Each operator uses a [two-phase API](../../../../docs/en/context/two_phase_api.md). Call the `aclnnTriangularSolveGetWorkspaceSize` API first to obtain the workspace size required for the computation and the executor that contains the operator computation process. Then, call the `aclnnTriangularSolve` API to perform the computation.

```Cpp
aclnnStatus aclnnTriangularSolveGetWorkspaceSize(
  const aclTensor* self,
  const aclTensor* A,
  bool             upper,
  bool             transpose,
  bool             unitriangular,
  aclTensor*       xOut,
  aclTensor*       mOut,
  uint64_t*        workspaceSize,
  aclOpExecutor**  executor)
```

```Cpp
aclnnStatus aclnnTriangularSolve(
  void*             workspace,
  uint64_t          workspaceSize,
  aclOpExecutor*    executor,
  const aclrtStream stream)
```

## aclnnTriangularSolveGetWorkspaceSize

- **Parameters**

  <table style="table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 280px">
  <col style="width: 320px">
  <col style="width: 250px">
  <col style="width: 120px">
  <col style="width: 140px">
  <col style="width: 140px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Instruction</th>
      <th>Data Type</th>
      <th>Data Format</th>
      <th>Dimensions (shape)</th>
      <th>Non-contiguous Tensor</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>self (aclTensor*)</td>
      <td>Input</td>
      <td>b in the formula, the right-hand side of the equation.</td>
      <td><ul><li>The data type is consistent with A.</li><li>self[-2]=A[-2].</li><li>Except for the last two dimensions, the remaining dimensions of A and self satisfy the <a href="../../../../docs/en/context/broadcast_relationship.md" target="_blank">broadcast</a> relationship.</li></ul></td>
      <td>FLOAT, DOUBLE, COMPLEX64, COMPLEX128, BF16 (see Constraints)</td>
      <td>ND</td>
      <td>2-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>A (aclTensor*)</td>
      <td>Input</td>
      <td>A in the formula, the coefficient matrix.</td>
      <td><ul><li>The data type is consistent with that of self.</li><li>The last two axes are equal.</li><li>Except for the last two dimensions, the remaining dimensions of A and self satisfy the <a href="../../../../docs/en/context/broadcast_relationship.md" target="_blank">broadcast</a> relationship.</li></ul></td>
      <td>FLOAT, DOUBLE, COMPLEX64, COMPLEX128, BF16 (see Constraints)</td>
      <td>ND</td>
      <td>2-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>upper (bool)</td>
      <td>Input</td>
      <td>Computation attribute that controls whether A in the formula participates in the computation as an upper triangular or lower triangular matrix.</td>
      <td>The default is true, indicating that A is an upper triangular square matrix. If upper is false, A is a lower triangular square matrix.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>transpose (bool)</td>
      <td>Input</td>
      <td>Computation attribute that controls whether A or A<sup>T</sup> in the formula participates in the calculation.</td>
      <td>Default is false. When transpose is true, A<sup>T</sup>X=b is computed.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>unitriangular (bool)</td>
      <td>Input</td>
      <td>Computation attribute that controls whether A in the formula is treated as a unit triangular matrix.</td>
      <td><ul><li>Default is false.</li><li>When unitriangular is true, the elements on the main diagonal of A are treated as 1 during equation solving, instead of being referenced from A.</li><li>When unitriangular is true, self, A, xOut, and mOut support FLOAT and BF16 subject to the constraints below.</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>xOut (aclTensor*)</td>
      <td>Output</td>
      <td>X in the formula, the solution of the equation.</td>
      <td><ul><li>The data type is consistent with self.</li><li>The shape must satisfy the AX=b constraint with A and b after <a href="../../../../docs/en/context/broadcast_relationship.md" target="_blank">broadcast</a>.</li><li>After A and self satisfy the <a href="../../../../docs/en/context/broadcast_relationship.md" target="_blank">broadcast</a> relationship, the last axis is dim=self[-1].</li></ul></td>
      <td>FLOAT, DOUBLE, COMPLEX64, COMPLEX128, BF16 (see Constraints)</td>
      <td>ND</td>
      <td>-</td>
      <td>√</td>
    </tr>
    <tr>
      <td>mOut (aclTensor*)</td>
      <td>Output</td>
      <td>A complete copy of A after broadcast. Pass nullptr to omit this output.</td>
      <td><ul><li>The data type is consistent with self.</li><li>Dimensions of A and self after satisfying the <a href="../../../../docs/en/context/broadcast_relationship.md" target="_blank">broadcast</a> relationship. The last axis is dim=A[-1].</li><li>Elements outside the selected triangle retain their original values from A.</li><li>When unitriangular is true, the main diagonal retains its original values from A and is not set to 1.</li></ul></td>
      <td>FLOAT, DOUBLE, COMPLEX64, COMPLEX128, BF16 (see Constraints)</td>
      <td>ND</td>
      <td>-</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be requested on the Device.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the op executor containing the operator calculation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>Return Value</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>A null pointer was passed for self, A, or xOut.</td>
    </tr>
    <tr>
      <td rowspan="2">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="2">161002</td>
      <td>The data types and data formats of self, A, xOut, and mOut are not within the supported range.</td>
    </tr>
    <tr>
      <td>The shapes of self, A, xOut, and mOut do not satisfy the constraints.</td>
    </tr>
  </tbody></table>

## aclnnTriangularSolve

- **Parameters**

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 700px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>Input</td>
      <td>Address of the workspace memory requested on the device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size obtained by the first-phase API <code>aclnnTriangularSolveGetWorkspaceSize</code>.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor that contains the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream for task execution.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../../docs/en/context/aclnn_return_code.md).

## Constraints

<!-- npu="950" id7 -->
- Only <term>Ascend 950PR&950DT products</term> support BF16. For BF16, the order of A must be at most 512 and self must have at most 536870911 columns. Computation uses FLOAT precision. All inputs and outputs must have the same data type.
<!-- end id7 -->
- Deterministic computation description: `aclnnTriangularSolve` defaults to a deterministic implementation.

## Example

The following sample code is for reference only. For details about compilation and execution, see [Compile and Run Samples](../../../../docs/en/context/compile_and_run_sample.md).

```cpp
#include <cstdio>
#include <memory>
#include <type_traits>
#include <vector>
#include "acl/acl.h"
#include "aclnn_triangular_solve.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

using StreamPtr = std::unique_ptr<std::remove_pointer<aclrtStream>::type, decltype(&aclrtDestroyStream)>;
using DeviceMemPtr = std::unique_ptr<void, decltype(&aclrtFree)>;
using TensorPtr = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;

int Init(int32_t deviceId, StreamPtr& stream, bool& initialized, bool& deviceSet)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    initialized = true;
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    deviceSet = true;
    aclrtStream rawStream = nullptr;
    ret = aclrtCreateStream(&rawStream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    stream.reset(rawStream);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, aclDataType dataType,
                    DeviceMemPtr& deviceAddr, TensorPtr& tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    void* rawDeviceAddr = nullptr;
    auto ret = aclrtMalloc(&rawDeviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    deviceAddr.reset(rawDeviceAddr);
    ret = aclrtMemcpy(deviceAddr.get(), size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    aclTensor* rawTensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                                           aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), deviceAddr.get());
    CHECK_RET(rawTensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return ACL_ERROR_FAILURE);
    tensor.reset(rawTensor);
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    bool initialized = false;
    bool deviceSet = false;
    std::shared_ptr<void> aclGuard(nullptr, [&](void*) {
        if (deviceSet) {
            aclrtResetDevice(deviceId);
        }
        if (initialized) {
            aclFinalize();
        }
    });
    StreamPtr stream(nullptr, &aclrtDestroyStream);
    auto ret = Init(deviceId, stream, initialized, deviceSet);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> selfShape = {3, 1};
    std::vector<int64_t> aShape = {3, 3};
    std::vector<int64_t> xOutShape = {3, 1};
    std::vector<int64_t> mOutShape = {3, 3};
    DeviceMemPtr selfDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr aDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr xOutDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr mOutDeviceAddr(nullptr, &aclrtFree);
    TensorPtr self(nullptr, &aclDestroyTensor);
    TensorPtr aTensor(nullptr, &aclDestroyTensor);
    TensorPtr xOut(nullptr, &aclDestroyTensor);
    TensorPtr mOut(nullptr, &aclDestroyTensor);
    bool upper = true;
    bool transpose = false;
    bool unitriangular = false;
    std::vector<float> selfHostData = {1, 2, 3};
    std::vector<float> aHostData = {1, 2, 3, 0, 4, 5, 0, 0, 6};
    std::vector<float> xOutHostData(GetShapeSize(xOutShape), 0.0f);
    std::vector<float> mOutHostData(GetShapeSize(mOutShape), 0.0f);
    ret = CreateAclTensor(selfHostData, selfShape, aclDataType::ACL_FLOAT, selfDeviceAddr, self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(aHostData, aShape, aclDataType::ACL_FLOAT, aDeviceAddr, aTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(xOutHostData, xOutShape, aclDataType::ACL_FLOAT, xOutDeviceAddr, xOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(mOutHostData, mOutShape, aclDataType::ACL_FLOAT, mOutDeviceAddr, mOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnTriangularSolveGetWorkspaceSize(self.get(), aTensor.get(), upper, transpose, unitriangular, xOut.get(),
                                               mOut.get(), &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTriangularSolveGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    DeviceMemPtr workspaceAddr(nullptr, &aclrtFree);
    if (workspaceSize > static_cast<uint64_t>(0)) {
        void* rawWorkspaceAddr = nullptr;
        ret = aclrtMalloc(&rawWorkspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddr.reset(rawWorkspaceAddr);
    }
    ret = aclnnTriangularSolve(workspaceAddr.get(), workspaceSize, executor, stream.get());
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTriangularSolve failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream.get());
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    auto xSize = GetShapeSize(xOutShape);
    std::vector<float> resultData(xSize, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), xOutDeviceAddr.get(),
                      xSize * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < xSize; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }

    auto mSize = GetShapeSize(mOutShape);
    std::vector<float> mResultData(mSize, 0);
    ret = aclrtMemcpy(mResultData.data(), mResultData.size() * sizeof(mResultData[0]), mOutDeviceAddr.get(),
                      mSize * sizeof(mResultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < mSize; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, mResultData[i]);
    }

    return 0;
}
```
