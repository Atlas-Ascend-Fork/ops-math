# aclnnRemainderTensorTensor&aclnnInplaceRemainderTensorTensor

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-16T13:22:13.125Z pushedAt=2026-12-17T06:38:03.917Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Supported
<!-- end id6 -->

## Function

- Description:
  After tensor self and tensor other are broadcast to a consistent shape, each element is converted to the remainder obtained by dividing it by the corresponding element of other. The result has the same sign as the divisor other, and the absolute value of the result is less than the absolute value of other.
  The actual computation of remainder(self, other) is equivalent to the following formula:

  $$
  out_i = self_i - floor(self_i / other_i) * other_i
  $$

- Example:

  ```text
  self = tensor([[-1, -2],
                 [-3, -4]]).type(int64)
  other = tensor([-3, -3]).type(float16)

  result = remainder(self, other)

  # The value of result
  # tensor([[-1., -2.],
  #         [-0., -1.]], dtype=float16)

  # First broadcast other to the same shape as self, becoming [[-3, -3], [-3, -3]], and then perform computation.
  # For the element -3 in self, the computation result is (-3) % (-3) = 0
  # As shown, the absolute value of the final result 0 is less than the absolute value of the original -3.
  ```

## Prototype

- aclnnRemainderTensorTensor and aclnnInplaceRemainderTensorTensor implement the same function. The usage differences are as follows. Select an appropriate operator based on the actual use case.

  - aclnnRemainderTensorTensor: requires creating a new output tensor object to store the computation result.
  - aclnnInplaceRemainderTensorTensor: does not require creating a new output tensor object; the computation result is directly stored in the memory of the input tensor.

- Each operator is divided into a [two-phase API](../../../docs/en/context/two_phase_api.md). First call "aclnnRemainderTensorTensorGetWorkspaceSize" or "aclnnInplaceRemainderTensorTensorGetWorkspaceSize" to obtain the workspace size required for computation and the executor that contains the operator computation process. Then call "aclnnRemainderTensorTensor" or "aclnnInplaceRemainderTensorTensor" to execute the computation.

  - `aclnnStatus aclnnRemainderTensorTensorGetWorkspaceSize(const aclTensor *self, const aclTensor *other, aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor)`
  - `aclnnStatus aclnnRemainderTensorTensor(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)`
  - `aclnnStatus aclnnInplaceRemainderTensorTensorGetWorkspaceSize(aclTensor* selfRef, const aclTensor *other, uint64_t *workspaceSize, aclOpExecutor **executor)`
  - `aclnnStatus aclnnInplaceRemainderTensorTensor(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)`

## aclnnRemainderTensorTensorGetWorkspaceSize

- **Parameters:**

  - self(aclTensor*, computation input): `self` in the formula. Its data type and other must satisfy the [deduction relationship](../../../docs/en/context/deduction_relationship.md), and the mutually deduced data type must be within the following range. Its shape must satisfy the [broadcast relationship](../../../docs/en/context/broadcast_relationship.md) with other. [Non-contiguous tensor](../../../docs/en/context/non_contiguous_tensor.md) is supported. The [data format](../../../docs/en/context/data_format.md) supports ND. Data dimension of 8 or more dimensions is not supported.

    <!-- npu="950,A3,910b" id7 -->
    - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>, <term>Ascend 950PR&950DT products</term>: The data type after deduction is INT32, INT64, FLOAT16, FLOAT, DOUBLE, BFLOAT16.
    <!-- end id7 -->
    <!-- npu="910,310p" id8 -->
    - <term>Atlas inference products</term>, <term>Atlas training products</term>: The data type after deduction is INT32, INT64, FLOAT16, FLOAT, DOUBLE.
    <!-- end id8 -->

  - other(aclTensor*, computation input): `other` in the formula. Its data type and self must satisfy the [deduction relationship](../../../docs/en/context/deduction_relationship.md), and the mutually deduced data type must be within the following range. Its shape must satisfy the [broadcast relationship](../../../docs/en/context/broadcast_relationship.md) with self. [Non-contiguous tensor](../../../docs/en/context/non_contiguous_tensor.md) is supported. The [data format](../../../docs/en/context/data_format.md) supports ND. Data dimension of 8 or more dimensions is not supported.

    <!-- npu="950,A3,910b" id9 -->
    - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>, <term>Ascend 950PR&950DT products</term>: The data type after deduction is INT32, INT64, FLOAT16, FLOAT, DOUBLE, BFLOAT16.
    <!-- end id9 -->
    <!-- npu="910,310p" id10 -->
    - <term>Atlas inference products</term>, <term>Atlas training products</term>: The data type after deduction is INT32, INT64, FLOAT16, FLOAT, DOUBLE.
    <!-- end id10 -->

  - out(aclTensor*, computation output): the output `out` in the formula. Its data type must be a data type that can be converted from the deduced data type of self and other. Its shape must be the shape after broadcasting self and other. [Non-contiguous tensor](../../../docs/en/context/non_contiguous_tensor.md) is supported. The [data format](../../../docs/en/context/data_format.md) supports ND. Data dimension of 8 or more dimensions is not supported.

    <!-- npu="950,A3,910b" id11 -->
    - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>, <term>Ascend 950PR&950DT products</term>: The supported data types are UINT8, INT8, INT16, INT32, INT64, FLOAT16, FLOAT, DOUBLE, COMPLEX64, COMPLEX128, BFLOAT16.
    <!-- end id11 -->
    <!-- npu="910,310p" id12 -->
    - <term>Atlas inference products</term>, <term>Atlas training products</term>: The supported data types are UINT8, INT8, INT16, INT32, INT64, FLOAT16, FLOAT, DOUBLE, COMPLEX64, COMPLEX128.
    <!-- end id12 -->

  - workspaceSize(uint64_t *, output parameter): Returns the workspace size that needs to be applied by the Device side.
  - executor(aclOpExecutor **, output parameter): Returns the op executor, which includes the calculation process of the operator.

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="table-layout: fixed; width: 1149px"><colgroup>
  <col style="width: 287px">
  <col style="width: 124px">
  <col style="width: 738px">
  </colgroup>
  <thead>
    <tr>
      <th>Return Value</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>The passed-in self, other, or out is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="6">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="6">161002</td>
      <td>Data type deduction cannot be performed on self and other.</td>
    </tr>
    <tr>
      <td>The data type deduced from self and other is not a supported data type.</td>
    </tr>
    <tr>
      <td>The data type deduced from self and other cannot be converted to the specified output out type.</td>
    </tr>
    <tr>
      <td>The shapes of self and other cannot be broadcast.</td>
    </tr>
    <tr>
      <td>The shape after broadcasting self and other is inconsistent with the shape of out.</td>
    </tr>
    <tr>
      <td>The number of dimensions of self, other, or out is greater than 8.</td>
    </tr>
  </tbody>
  </table>

## aclnnRemainderTensorTensor

- **Parameters:**

  <table style="table-layout: fixed; width: 1149px"><colgroup>
  <col style="width: 167px">
  <col style="width: 134px">
  <col style="width: 848px">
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
      <td>The workspace memory address allocated on the device.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>The workspace size allocated on the device, obtained by the first-phase API aclnnRemainderTensorTensorGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which contains the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>The stream specified for executing the task.</td>
    </tr>
  </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## aclnnInplaceRemainderTensorTensorGetWorkspaceSize

- **Parameters:**

  - selfRef(aclTensor*, computation input|computation output): the input/output tensor. The data type of selfRef and the data type of other must satisfy the data type deduction rule (see [deduction relationship](../../../docs/en/context/deduction_relationship.md)), and the deduced data type must be convertible to the data type of selfRef. Its shape must satisfy the [broadcast relationship](../../../docs/en/context/broadcast_relationship.md) with other, and the shape after broadcasting must be consistent with the shape of selfRef. [Non-contiguous tensor](../../../docs/en/context/non_contiguous_tensor.md) is supported. The [data format](../../../docs/en/context/data_format.md) supports ND. Data dimension of 8 or more dimensions is not supported.

    <!-- npu="950,A3,910b" id13 -->
    - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>, <term>Ascend 950PR&950DT products</term>: The data type after deduction is INT32, INT64, FLOAT16, FLOAT, DOUBLE, BFLOAT16.
    <!-- end id13 -->
    <!-- npu="910,310p" id14 -->
    - <term>Atlas inference products</term>, <term>Atlas training products</term>: The data type after deduction is INT32, INT64, FLOAT16, FLOAT, DOUBLE.
    <!-- end id14 -->

  - other(aclTensor*, computation input): the input `other` in the formula. The data type of selfRef and the data type of other must satisfy the data type deduction rule (see [deduction relationship](../../../docs/en/context/deduction_relationship.md)). Its shape must satisfy the [broadcast relationship](../../../docs/en/context/broadcast_relationship.md) with selfRef. [Non-contiguous tensor](../../../docs/en/context/non_contiguous_tensor.md) is supported. The [data format](../../../docs/en/context/data_format.md) supports ND. Data dimension of 8 or more dimensions is not supported.

    <!-- npu="950,A3,910b" id15 -->
    - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>, <term>Ascend 950PR&950DT products</term>: The data type after deduction is INT32, INT64, FLOAT16, FLOAT, DOUBLE, BFLOAT16.
    <!-- end id15 -->
    <!-- npu="910,310p" id16 -->
    - <term>Atlas inference products</term>, <term>Atlas training products</term>: The data type after deduction is INT32, INT64, FLOAT16, FLOAT, DOUBLE.
    <!-- end id16 -->

  - workspaceSize(uint64_t *, output parameter): Returns the workspace size that needs to be applied by the Device side.

  - executor(aclOpExecutor **, output parameter): Returns the op executor, which includes the calculation process of the operator.

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="table-layout: fixed; width: 1149px"><colgroup>
  <col style="width: 287px">
  <col style="width: 124px">
  <col style="width: 738px">
  </colgroup>
  <thead>
    <tr>
      <th>Return Value</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>The passed-in selfRef or other is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="6">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="6">161002</td>
      <td>Data type deduction cannot be performed on selfRef and other.</td>
    </tr>
    <tr>
      <td>The data type deduced from selfRef and other is not a supported data type.</td>
    </tr>
    <tr>
      <td>The data type deduced from selfRef and other cannot be converted to the type of selfRef.</td>
    </tr>
    <tr>
      <td>The shapes of selfRef and other cannot be broadcast.</td>
    </tr>
    <tr>
      <td>The shape after broadcasting selfRef and other is inconsistent with the shape of selfRef.</td>
    </tr>
    <tr>
      <td>The number of dimensions of selfRef or other is greater than 8.</td>
    </tr>
  </tbody>
  </table>

## aclnnInplaceRemainderTensorTensor

- **Parameters:**

  <table style="table-layout: fixed; width: 1149px"><colgroup>
  <col style="width: 167px">
  <col style="width: 134px">
  <col style="width: 848px">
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
      <td>The workspace memory address allocated on the device.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>The workspace size allocated on the device, obtained by the first-phase API aclnnInplaceRemainderTensorTensorGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which contains the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>The stream specified for executing the task.</td>
    </tr>
  </tbody>
  </table>

- **Return value**
  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation:
  - aclnnRemainderTensorTensor&aclnnInplaceRemainderTensorTensor defaults to a deterministic implementation.

- When the data type of self (aclnnRemainderTensorTensor) / selfRef (aclnnInplaceRemainderTensorTensor) is INT32, the function and precision within the range [-2^24, 2^24] are guaranteed with priority.
- When other is 0 and the data type of self (aclnnRemainderTensorTensor) / selfRef (aclnnInplaceRemainderTensorTensor) is an integer type, the out result of aclnnRemainderTensorTensor equals self, and the result of aclnnInplaceRemainderTensorTensor is written back to selfRef.

<!-- npu="A3,910b,910,310p" id17 -->
- Precision constraint: On <term>Atlas A3 products</term>, <term>Atlas A2 products</term>, <term>Atlas inference products</term>, and <term>Atlas training products</term>, when the data type of self and other is FLOAT32 or FLOAT16, the remainder is approximately computed through "floating-point division - floor - multiply-subtract" (the intermediate computation type is FLOAT32). The low-order precision of the result is limited by the floating-point representation capability, and the condition "the absolute value of the result is less than the absolute value of other" may not be satisfied:
  - The rounding error of the quotient is amplified onto the remainder, with a relative error of about |self/other|×2^-24. When |self/other| reaches the order of 2^20, the relative error can exceed 1e-2.
  - When the absolute value of the remainder is less than the floating-point resolution of self (about |self|×2^-24), the corresponding bit segment is discarded during the multiply-subtract process, and out is 0 or differs from the exact value by several floating-point precisions. The larger |self/other| is, the more likely this is triggered. For example, under FLOAT32, when self=2^25 and other=3, the exact result is 2 and the actual output is 0. Under BFLOAT16, when self=1.0e8 and other=7, the exact result is 4 and the actual output is 0.
  - When self is close to the maximum value of the data type and other has the opposite sign of self, the intermediate product floor(self/other)*other may exceed the representable range of the data type, and out is ±INF. For example, under FLOAT32, when self=3.4e38 and other=-1.2e38, the exact result is -2.0e37 and the actual output is -INF.
<!-- end id17 -->
- If an exact remainder result is required, convert self and other to the DOUBLE data type (DOUBLE is handled by the exact implementation).

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

**aclnnRemainderTensorTensor example code:**

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_remainder.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream) {
  // Boilerplate, resource initialization
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); aclFinalize(); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
            aclrtResetDevice(deviceId); aclFinalize(); return ret);
  return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // Call aclrtMalloc to allocate device memory
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // Call aclrtMemcpy to copy data from the host to the device memory
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // Compute the strides of the contiguous tensor
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // Call aclCreateTensor to create aclTensor
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  // 1. (Boilerplate) Initialize device/stream. See the acl API manual.
  // Fill in deviceId based on your actual device
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. Construct the input and output. Customize the construction based on the API.
  std::vector<int64_t> selfShape = {3, 3};
  std::vector<int64_t> otherShape = {3, 3};
  std::vector<int64_t> outShape = {3, 3};
  void* selfDeviceAddr = nullptr;
  void* otherDeviceAddr = nullptr;
  void* outDeviceAddr = nullptr;
  aclTensor* self = nullptr;
  aclTensor* other = nullptr;
  aclTensor* out = nullptr;
  std::vector<int64_t> selfHostData = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  std::vector<int64_t> otherHostData = {0, 1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<int64_t> outHostData = {0, 0, 0, 0, 0, 0, 0, 0, 0};

  // Create self aclTensor
  ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_INT64, &self);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create other aclTensor
  ret = CreateAclTensor(otherHostData, otherShape, &otherDeviceAddr, aclDataType::ACL_INT64, &other);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create out aclTensor
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_INT64, &out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. Call the CANN operator library API. Change to the specific API name.
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // Call the first-phase API of aclnnRemainderTensorTensor
  ret = aclnnRemainderTensorTensorGetWorkspaceSize(self, other, out, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRemainderTensorTensorGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // Allocate device memory based on the workspaceSize calculated by the first-phase API
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // Call the second-phase API of aclnnRemainderTensorTensor
  ret = aclnnRemainderTensorTensor(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRemainderTensorTensor failed. ERROR: %d\n", ret); return ret);

  // 4. (Boilerplate) Synchronously wait for the task to complete
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. Obtain the output value. Copy the result from device memory to the host. Modify based on the specific API definition.
  auto size = GetShapeSize(outShape);
  std::vector<int64_t> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %ld\n", i, resultData[i]);
  }

  // 6. Release aclTensor and aclScalar. Modify based on the specific API definition.
  aclDestroyTensor(self);
  aclDestroyTensor(other);
  aclDestroyTensor(out);

  // 7. Release device resources
  aclrtFree(selfDeviceAddr);
  aclrtFree(otherDeviceAddr);
  aclrtFree(outDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();

  return 0;
}
```

**aclnnInplaceRemainderTensorTensor example code:**

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_remainder.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream) {
  // Boilerplate, resource initialization
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); aclFinalize(); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
            aclrtResetDevice(deviceId); aclFinalize(); return ret);
  return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // Call aclrtMalloc to allocate device memory
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // Call aclrtMemcpy to copy data from the host to the device memory
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // Compute the strides of the contiguous tensor
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // Call aclCreateTensor to create aclTensor
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  // 1. (Boilerplate) Initialize device/stream. See the acl API manual.
  // Fill in deviceId based on your actual device
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. Construct the input and output. Customize the construction based on the API.
  std::vector<int64_t> selfRefShape = {3, 3};
  std::vector<int64_t> otherShape = {3, 3};
  void* selfRefDeviceAddr = nullptr;
  void* otherDeviceAddr = nullptr;
  aclTensor* selfRef = nullptr;
  aclTensor* other = nullptr;
  std::vector<int64_t> selfRefHostData = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  std::vector<int64_t> otherHostData = {0, 1, 2, 3, 4, 5, 6, 7, 8};

  // Create selfRef aclTensor
  ret = CreateAclTensor(selfRefHostData, selfRefShape, &selfRefDeviceAddr, aclDataType::ACL_INT64, &selfRef);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create other aclTensor
  ret = CreateAclTensor(otherHostData, otherShape, &otherDeviceAddr, aclDataType::ACL_INT64, &other);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. Call the CANN operator library API. Change to the specific API name.
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // Call the first-phase API of aclnnInplaceRemainderTensorTensor
  ret = aclnnInplaceRemainderTensorTensorGetWorkspaceSize(selfRef, other, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnInplaceRemainderTensorTensorGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // Allocate device memory based on the workspaceSize calculated by the first-phase API
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // Call the second-phase API of aclnnInplaceRemainderTensorTensor
  ret = aclnnInplaceRemainderTensorTensor(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnInplaceRemainderTensorTensor failed. ERROR: %d\n", ret); return ret);

  // 4. (Boilerplate) Synchronously wait for the task to complete
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. Obtain the output value. Copy the result from device memory to the host. Modify based on the specific API definition.
  auto size = GetShapeSize(selfRefShape);
  std::vector<int64_t> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), selfRefDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %ld\n", i, resultData[i]);
  }

  // 6. Release aclTensor and aclScalar. Modify based on the specific API definition.
  aclDestroyTensor(selfRef);
  aclDestroyTensor(other);

  // 7. Release device resources
  aclrtFree(selfRefDeviceAddr);
  aclrtFree(otherDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
