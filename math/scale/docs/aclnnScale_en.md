# aclnnScale

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-16T13:52:58.959Z pushedAt=2026-12-17T06:38:04.254Z nl=2 -->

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
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

- Description: Computes the result of scale and bias on the input.

- Formula:

  If bias is not provided, then

  $$
  y=x*scale
  $$

  If bias is input, then

  $$
  y=x*scale + bias
  $$

  Note: scale/bias supports broadcasting with x. The shape rules of scale/bias are as follows:

  - When scaleFromBlob is True (axis is converted to a positive number, and numAxes being -1 indicates up to the last axis):

    When numAxes=0, scale must contain exactly one element, with rank 0-8. Single-element shapes such as `()`, `[1]`, and `[1,1]` are allowed to broadcast as a scalar. The rank of x is 1-8, and general constraints such as axis still must be satisfied.

    When numAxes=-1, scaleShape is xShape[axis:]. When numAxes>0, axis + numAxes ≤ rank(xShape) must be satisfied, and scaleShape is xShape[axis:axis + numAxes].

    When bias is present, its shape and dtype must be consistent with scale.

  - When scaleFromBlob is False (axis is converted to a positive number, and numAxes is not involved in shape inference but still must satisfy numAxes>=-1):

    scaleShape is xShape[axis:axis + rank(scaleShape)]

    biasShape is xShape[axis:axis + rank(scaleShape)]

    This branch must satisfy axis + rank(scaleShape) ≤ rank(xShape). When scale is `()` or `[1]`, it broadcasts as a scalar. Otherwise, scaleShape must be equal to the above x window dimension by dimension, and a size-1 dimension cannot replace a non-1 dimension in the window. When bias is present, its shape must be the same as scale. For example, xShape=[2,4], scaleShape=[4], axis=1 is valid; scaleShape=[1,4], axis=0 returns ACLNN_ERR_PARAM_INVALID (161002) in the first phase.
  - Example:

    - scaleFromBlob = True:

      xShape = [a, b, c, d, e, f] axis = 3 numAxes = 2 --> scaleShape = [d, e]

      xShape = [a, b, c, d, e, f] axis = 3 numAxes = 3 --> scaleShape = [d, e, f]

      xShape = [a, b, c, d, e, f] axis = 3 numAxes = -1 --> scaleShape = [d, e, f]

    - scaleFromBlob = False:

      xShape = [a, b, c, d, e, f] axis = 3 rank(scaleShape) = 2 --> scaleShape = [d, e]

      xShape = [a, b, c, d, e, f] axis = 3 rank(scaleShape) = 3 --> scaleShape = [d, e, f]

      xShape = [a, b, c, d, e, f] axis = 3 rank(scaleShape) = 1 --> scaleShape = [d]

## Prototype

Each operator is divided into a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnScaleGetWorkspaceSize" API to obtain the workspace size required for computation and the executor that contains the operator computation flow, and then call the "aclnnScale" API to execute the computation.

```cpp
aclnnStatus aclnnScaleGetWorkspaceSize(
  const aclTensor* x,
  const aclTensor* scale,
  const aclTensor* bias,
  int64_t          axis,
  int64_t          numAxes,
  bool             scaleFromBlob,
  aclTensor*       y,
  uint64_t*        workspaceSize,
  aclOpExecutor**  executor)
```

```cpp
aclnnStatus aclnnScale(
  void*          workspace,
  uint64_t       workspaceSize,
  aclOpExecutor* executor,
  aclrtStream    stream)
```

## aclnnScaleGetWorkspaceSize

- **Parameters:**

  <table style="table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 190px">
  <col style="width: 120px">
  <col style="width: 250px">
  <col style="width: 320px">
  <col style="width: 250px">
  <col style="width: 120px">
  <col style="width: 140px">
  <col style="width: 160px">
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
      <td>x (const aclTensor*)</td>
      <td>Input</td>
      <td>Operator input tensor.</td>
      <td>Must not be a null pointer. The length of each shape dimension must be a non-negative number. Zero-element tensors are supported (at least one dimension in the shape is 0), but the shape, dtype, axis, and other parameter constraints still must be satisfied. After parameter validation passes, a null output with the same shape is returned. An x with rank 0 has no valid axis and is invalid input.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scale (const aclTensor*)</td>
      <td>Input</td>
      <td>Operator input tensor.</td>
      <td>Must not be a null pointer. The data type must be the same as that of x. The length of each shape dimension must be a non-negative number and must satisfy the broadcast requirement (see <a href="#function">Function</a>). Zero-element tensors are supported only when the valid shape itself contains a 0-length dimension. A zero-element scale cannot be passed in when x is non-null.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>bias (const aclTensor*)</td>
      <td>Optional Input</td>
      <td>Operator input tensor.</td>
      <td>nullptr can be passed in to indicate that no bias is provided. When the pointer is non-null, the data type and shape must be consistent with scale, even if bias is a zero-element tensor. A zero-element bias is not equivalent to nullptr.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>axis (int64_t)</td>
      <td>Input</td>
      <td>Specifies the start axis for scaling.</td>
      <td>Value range [-x_rank, x_rank) (x_rank indicates the shape dimension of x).</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>numAxes (int64_t)</td>
      <td>Input</td>
      <td>Specifies the axis length for scaling.</td>
      <td>Both the True and False branches require the value to be >=-1. Only when scaleFromBlob is True, numAxes=-1 indicates scaling from the axis to the last axis. When False, it is not involved in shape inference.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleFromBlob (bool)</td>
      <td>Input</td>
      <td>Specifies the scaleFromBlob type.</td>
      <td><ul><li>True: scale from blob, using numAxes + axis for scaling.</li><li>False: scale from input scale, inferring the shape from axis according to the rank of scale. numAxes is not involved in shape inference but still must be >=-1.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y (aclTensor*)</td>
      <td>Output</td>
      <td>Output tensor.</td>
      <td>Must not be a null pointer. Null tensors are supported. The data type must be the same as x, and the shape must be exactly consistent with x (the number of dimensions and the length of each dimension are the same).</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be allocated on the Device side.</td>
      <td>Must be a valid non-null output address. The actual workspace size is subject to the return value of this API, and may include temporary space required for non-contiguous input conversion, intermediate results, and output copy-back.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the op executor, which contains the operator computation flow.</td>
      <td>Must be a valid non-null output address.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

  <!-- npu="310p" id7 -->
  - <term>Atlas inference products</term>: BFLOAT16 is not supported.
  <!-- end id7 -->

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 300px">
  <col style="width: 134px">
  <col style="width: 716px">
  </colgroup>
  <thead>
    <tr>
      <th>Return Code</th>
      <th>Code Value</th>
      <th>Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>The passed-in x, scale, y, workspaceSize, or executor is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="12">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="12">161002</td>
      <td>The data type of x is not within the supported range.</td>
    </tr>
    <tr>
      <td>When the bias pointer is non-null, the data type of bias is inconsistent with that of scale.</td>
    </tr>
    <tr>
      <td>The data type of scale is inconsistent with that of x.</td>
    </tr>
    <tr>
      <td>The data type of y is inconsistent with that of x.</td>
    </tr>
    <tr>
      <td>The shape of x and y is inconsistent.</td>
    </tr>
    <tr>
      <td>When the bias pointer is non-null, the shape of bias is inconsistent with that of scale.</td>
    </tr>
    <tr>
      <td>The rank of x is not within the range 1-8, the rank of scale or bias is greater than 8, or the shape of x, scale, bias, or y contains a negative dimension length.</td>
    </tr>
    <tr>
      <td>The value of axis is not within the range [-x_rank, x_rank).</td>
    </tr>
    <tr>
      <td>The value of numAxes is less than -1.</td>
    </tr>
    <tr>
      <td>scaleFromBlob is True, numAxes is 0, and the total number of elements in scale is not equal to 1.</td>
    </tr>
    <tr>
      <td>When scaleFromBlob is True and numAxes>0, the sum of axis (converted to a positive number) and numAxes is greater than x_rank.</td>
    </tr>
    <tr>
      <td>The shape of scale does not match the expectation (refer to Function for the expected shape inference).</td>
    </tr>
  </tbody>
  </table>

## aclnnScale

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
      <td>Workspace memory address allocated on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size allocated on the Device side, obtained by the first-phase API aclnnScaleGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor, which contains the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Specifies the stream for executing the task.</td>
    </tr>
  </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- aclnnScale defaults to a deterministic implementation.
- The data type of x, scale, bias, and y must be consistent. bias is not involved in validation when it is nullptr.
- The shape of y must be exactly consistent with x, including the number of dimensions and the length of each dimension.
- When bias is not nullptr, its shape must be exactly consistent with scale.
- The shape of scale must satisfy the broadcast window rule in [Function](#function).
- [Non-contiguous tensors](../../../docs/en/context/non_contiguous_tensor.md) are supported, with no more than 8 dimensions.
- ND in the parameter table is the publicly guaranteed data format. The API does not uniformly report errors for all non-ND formats. Non-ND descriptions may be converted by the framework before execution, which does not mean that any combination of non-ND formats is supported.
- The executable tensor scale is limited by the available device memory and framework resources. This API does not specify a unified 2³¹-element or 4GiB upper limit.

<!-- npu="950" id8 -->
- <term>Ascend 950PR&950DT products</term>: FLOAT16 and BFLOAT16 inputs are computed using FLOAT, and the result is converted back to the input data type. FLOAT inputs are computed directly.
<!-- end id8 -->

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
#include <iostream>
#include <memory>
#include <type_traits>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_scale.h"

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

using StreamPtr = std::unique_ptr<std::remove_pointer<aclrtStream>::type, decltype(&aclrtDestroyStream)>;
using DeviceMemPtr = std::unique_ptr<void, decltype(&aclrtFree)>;
using TensorPtr = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;

int Init(int32_t deviceId, StreamPtr& stream, bool& initialized, bool& deviceSet) {
  // Boilerplate: resource initialization.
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
                    DeviceMemPtr& deviceAddr, TensorPtr& tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // Call aclrtMalloc to allocate device-side memory.
  void* rawDeviceAddr = nullptr;
  auto ret = aclrtMalloc(&rawDeviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  deviceAddr.reset(rawDeviceAddr);
  // Call aclrtMemcpy to copy host-side data to device-side memory.
  ret = aclrtMemcpy(deviceAddr.get(), size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // Compute the strides of the contiguous tensor.
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // Call aclCreateTensor to create an aclTensor.
  aclTensor* rawTensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                                       aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), deviceAddr.get());
  CHECK_RET(rawTensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return ACL_ERROR_FAILURE);
  tensor.reset(rawTensor);
  return 0;
}

int main() {
  // 1. (Boilerplate) Initialize the device/stream. Refer to the acl API manual.
  // Fill in deviceId according to your actual device.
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

  // 2. Construct the input and output. Customize the construction according to the API.
  std::vector<int64_t> selfShape = {4, 2};
  std::vector<int64_t> tensor1Shape = {4};
  std::vector<int64_t> tensor2Shape = {4};
  std::vector<int64_t> outShape = {4, 2};
  DeviceMemPtr selfDeviceAddr(nullptr, &aclrtFree);
  DeviceMemPtr tensor1DeviceAddr(nullptr, &aclrtFree);
  DeviceMemPtr tensor2DeviceAddr(nullptr, &aclrtFree);
  DeviceMemPtr outDeviceAddr(nullptr, &aclrtFree);
  TensorPtr self(nullptr, &aclDestroyTensor);
  TensorPtr tensor1(nullptr, &aclDestroyTensor);
  TensorPtr tensor2(nullptr, &aclDestroyTensor);
  TensorPtr out(nullptr, &aclDestroyTensor);

  std::vector<float> selfHostData = {0, 1, 2, 3, 4, 5, 6, 7};
  std::vector<float> tensor1HostData = {2, 2, 2, 2};
  std::vector<float> tensor2HostData = {2, 2, 2, 2};
  std::vector<float> outHostData = {0, 0, 0, 0, 0, 0, 0, 0};
  int64_t axis = 0;
  int64_t numAxes = 1;
  bool fromBlob = true;

  // Create the self aclTensor.
  ret = CreateAclTensor(selfHostData, selfShape, aclDataType::ACL_FLOAT, selfDeviceAddr, self);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create the tensor1 aclTensor.
  ret = CreateAclTensor(tensor1HostData, tensor1Shape, aclDataType::ACL_FLOAT, tensor1DeviceAddr, tensor1);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create the tensor2 aclTensor.
  ret = CreateAclTensor(tensor2HostData, tensor2Shape, aclDataType::ACL_FLOAT, tensor2DeviceAddr, tensor2);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create the out aclTensor.
  ret = CreateAclTensor(outHostData, outShape, aclDataType::ACL_FLOAT, outDeviceAddr, out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. Call the CANN operator library API. Change it to the specific API name.
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // Call the first-phase API of aclnnScale.
  ret = aclnnScaleGetWorkspaceSize(self.get(), tensor1.get(), tensor2.get(), axis, numAxes, fromBlob, out.get(),
                                   &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnScaleGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // Allocate device memory according to the workspaceSize computed by the first-phase API.
  DeviceMemPtr workspaceAddr(nullptr, &aclrtFree);
  if (workspaceSize > 0) {
    void* rawWorkspaceAddr = nullptr;
    ret = aclrtMalloc(&rawWorkspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    workspaceAddr.reset(rawWorkspaceAddr);
  }
  // Call the second-phase API of aclnnScale.
  ret = aclnnScale(workspaceAddr.get(), workspaceSize, executor, stream.get());
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnScale failed. ERROR: %d\n", ret); return ret);

  // 4. (Boilerplate) Synchronously wait for the task to finish.
  ret = aclrtSynchronizeStream(stream.get());
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. Obtain the output value and copy the result from device-side memory to the host side. Modify it according to the specific API definition.
  auto size = GetShapeSize(outShape);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]),
                    outDeviceAddr.get(), size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy resultData from device to host failed. ERROR: %d\n", ret);
            return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("resultData[%ld] is: %f\n", i, resultData[i]);
  }

  return 0;
}
```
