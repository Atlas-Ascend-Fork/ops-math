# aclnnHistc

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-16T13:26:10.458Z pushedAt=2026-12-17T06:38:03.965Z nl=2 -->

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

Computes the histogram of a tensor.
Uses min and max as the statistical bounds, divides the range between min and max into bins of equal width, and counts the number of elements in the tensor self that fall into each bin. If min and max are equal, the minimum and maximum values of all elements in the tensor are used as the statistical bounds. Elements smaller than min or greater than max are not counted.

## Prototype

Each operator is divided into a [two-phase API](../../../docs/en/context/two_phase_api.md). First call the "aclnnHistcGetWorkspaceSize" API to obtain the workspace size required for computation and the executor that includes the operator computation process. Then call the "aclnnHistc" API to execute the computation.

```Cpp
aclnnStatus aclnnHistcGetWorkspaceSize(
  const aclTensor* self,
  int64_t          bins,
  const aclScalar* min,
  const aclScalar* max,
  aclTensor*       out,
  uint64_t*        workspaceSize,
  aclOpExecutor**  executor)
```

```Cpp
aclnnStatus aclnnHistc(
  void*          workspace,
  uint64_t       workspaceSize,
  aclOpExecutor* executor,
  aclrtStream    stream)
```

## aclnnHistcGetWorkspaceSize

- **Parameters:**

  <table style="table-layout: fixed; width: 1549px"><colgroup>
  <col style="width: 170px">
  <col style="width: 138px">
  <col style="width: 261px">
  <col style="width: 329px">
  <col style="width: 240px">
  <col style="width: 118px">
  <col style="width: 144px">
  <col style="width: 149px">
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
      <td>self (aclTensor*)</td>
      <td>Input</td>
      <td>Tensor whose elements are to be counted in each bin.</td>
      <td>-</td>
      <td>FLOAT16, FLOAT32, BFLOAT16, INT32, INT64, INT16, INT8, UINT8</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>bins (int64_t)</td>
      <td>Input</td>
      <td>Number of bins in the histogram.</td>
      <td>The value range must be greater than 0 and does not exceed 2147483647.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>min (aclScalar*)</td>
      <td>Input</td>
      <td>Lower limit of the histogram statistics (inclusive).</td>
      <td>The value range cannot be greater than the value of max. Other products retain the existing semantics.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>max (aclScalar*)</td>
      <td>Input</td>
      <td>Upper limit of the histogram statistics (inclusive).</td>
      <td>The value range cannot be less than the value of min. Other products retain the existing semantics.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out (aclTensor*)</td>
      <td>Output</td>
      <td>Result of the histogram statistics.</td>
      <td><ul><li>The data type of out must be able to be converted to the data type of self. The validation direction is out→self.</li><li>When self is a floating-point type (FLOAT16, FLOAT32, BFLOAT16), out can be FLOAT16, FLOAT32, BFLOAT16, INT32, INT64, INT16, INT8, or UINT8. When self is an integer type (INT8, UINT8, INT16, INT32, INT64), out supports only integer types (INT8, UINT8, INT16, INT32, INT64). Passing FLOAT16, FLOAT32, or BFLOAT16 returns 161002.</li><li>This conversion validation is stricter than the general conversion relationship: floating-point types are not allowed to be converted to integer types.</li><li>When out is INT8 or UINT8, if the count of a bucket exceeds the representable range of the type (INT8 is [-128, 127], UINT8 is [0, 255]), the output result is truncated to the target type bit width and wraps around (for example, a count of 300 under UINT8 outputs 44, and a count of 515 under INT8 outputs 3). No saturation handling is performed and no error is returned. In this case, the sum of the counts of all buckets can be less than the number of elements in self that fall within the [min, max] interval. Use INT32 as out when full counting is required.</li><li>The number of elements is equal to bins.</li></ul></td>
      <td>FLOAT16, FLOAT32, BFLOAT16, INT32, INT64, INT16, INT8, UINT8</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be allocated on the Device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the op executor, which includes the operator computation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

  <!-- npu="950" id10 -->
  Note: The BFLOAT16 data type is supported only on <term>Ascend 950PR&950DT products</term>.
  <!-- end id10 -->

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 281px">
  <col style="width: 119px">
  <col style="width: 750px">
  </colgroup>
  <thead>
    <tr>
      <th>Return Code</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>The passed-in self, out, min, and max are null pointers.</td>
    </tr>
    <tr>
      <td rowspan="8">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="8">161002</td>
      <td>The data type and data format of self and out are not within the supported range.</td>
    </tr>
    <tr>
      <td>The data type of out cannot be converted to the data type of self (for example, when self is an integer type and out is FLOAT16 or FLOAT32).</td>
    </tr>
    <tr>
      <td>The passed-in bins is less than or equal to 0.</td>
    </tr>
    <tr>
      <td>The passed-in min is greater than max.</td>
    </tr>
    <tr>
      <td>min or max is NaN, or any boundary is infinite and both are not equal. For floating-point self, equal infinities with the same sign indicate automatic statistics range.</td>
    </tr>
    <tr>
      <td>The shape dimension of out is not 1.</td>
    </tr>
    <tr>
      <td>The shape dimension of self is greater than 8.</td>
    </tr>
    <tr>
      <td>The size of out is not equal to bins.</td>
    </tr>
  </tbody>
  </table>

## aclnnHistc

- **Parameters:**

  <table style="table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 168px">
  <col style="width: 128px">
  <col style="width: 854px">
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
      <td>Workspace size allocated on the Device side, obtained by the first-phase API aclnnHistcGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor, which includes the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream that specifies the task to be executed.</td>
    </tr>
  </tbody>
  </table>

  <!-- npu="950" id9 -->
  - <term>Ascend 950PR&950DT products</term>: The `min`/`max` scalars are interpreted as int64 when self is an integer type, and as float when self is a floating-point type (including BFLOAT16). The scalars must be able to be losslessly converted to the corresponding type. When a scalar exceeds the value range of the self data type, self and the scalar are promoted together before computation.
  <!-- end id9 -->

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- When the length of any dimension of `self` is 0 and other parameters are valid, the output is `bins` zeros.
- Value range: `bins` must be greater than 0 and does not exceed 2147483647. `min` must not be greater than `max`. `min`/`max` must be finite values (only both being +inf or both being -inf is allowed).
- When `min == max`, the statistics upper and lower limits are first recalculated based on the minimum value and maximum value of the self elements. If they are still equal after recalculation, they are expanded to both sides based on adjacent representable values before statistics.
- The number of elements of `out` must be equal to `bins`, and the data type must be able to be converted to the data type of self.
- Counting range: When out is INT8 or UINT8, if the count of a bucket exceeds the representable range of the type (INT8 is [-128, 127], UINT8 is [0, 255]), the output is truncated to the target type bit width and wraps around. No saturation handling is performed and no error is returned. For example, a count of 300 under UINT8 outputs 44, and a count of 515 under INT8 outputs 3. Use INT32 as out when full counting is required.
- Deterministic computation:

  <!-- npu="A3,910b,910,310p" id7 -->
  - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>, <term>Atlas inference products</term>, <term>Atlas training products</term>: default to a deterministic implementation.
  <!-- end id7 -->
  <!-- npu="950" id8 -->
  - <term>Ascend 950PR&950DT products</term>: default to a non-deterministic implementation. Deterministic computation can be enabled through aclrtSetSysParamOpt.
  <!-- end id8 -->

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_histc.h"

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
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
  return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // Call aclrtMalloc to allocate device-side memory
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // Call aclrtMemcpy to copy host-side data to the device-side memory
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // Compute the strides of the contiguous tensor
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // Call the aclCreateTensor API to create aclTensor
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
  std::vector<int64_t> outShape = {3};
  void* selfDeviceAddr = nullptr;
  void* outDeviceAddr = nullptr;
  aclTensor* self = nullptr;
  aclScalar* min = nullptr;
  aclScalar* max = nullptr;
  aclTensor* out = nullptr;
  std::vector<float> selfHostData = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  std::vector<float> outHostData = {0, 0, 0};
  int64_t bins = 3;
  float minValue = 1.0f;
  float maxValue = 9.0f;
  // Create self aclTensor
  ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create min aclScalar
  min = aclCreateScalar(&minValue, aclDataType::ACL_FLOAT);
  CHECK_RET(min != nullptr, return ret);
  // Create max aclScalar
  max = aclCreateScalar(&maxValue, aclDataType::ACL_FLOAT);
  CHECK_RET(max != nullptr, return ret);
  // Create out aclTensor
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. Call the CANN operator library API. Modify it to the specific API name.
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // Call the first-phase API of aclnnHistc
  ret = aclnnHistcGetWorkspaceSize(self, bins, min, max, out, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnHistcGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // Allocate device memory based on the workspaceSize computed by the first-phase API
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // Call the second-phase API of aclnnHistc
  ret = aclnnHistc(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnHistc failed. ERROR: %d\n", ret); return ret);

  // 4. (Boilerplate) Synchronously wait for the task to finish
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. Obtain the output value. Copy the result on the device-side memory to the host side. Modify it based on the specific API definition.
  auto size = GetShapeSize(outShape);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }

  // 6. Release aclTensor and aclScalar. Modify it based on the specific API definition.
  aclDestroyTensor(self);
  aclDestroyScalar(min);
  aclDestroyScalar(max);
  aclDestroyTensor(out);

  // 7. Release Device resources. Modify it based on the specific API definition.
  aclrtFree(selfDeviceAddr);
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
