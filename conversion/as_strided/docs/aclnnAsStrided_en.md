# aclnnAsStrided

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:38:20.058Z pushedAt=2026-11-25T07:56:49.754Z nl=2 -->

## Applicable Products

<!-- npu="960" id7 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id7 -->
<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Not supported
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

- Description: Reads elements from the input tensor x according to the output shape size, read stride stride, and storage offset storageOffset,
  and materializes and generates the output tensor y with shape size.
- Formula:

  $$
  y_i = x_{\text{storageOffset}+\sum_{d=0}^{D-1}(i_d \cdot \text{stride}[d])}
  $$

  Where $i_d$ is the subscript of the output in dimension $d$, and storageOffset is the storage offset relative to the view start point of x.

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnAsStridedGetWorkspaceSize" API to obtain the workspace size required for computation and the executor that includes the operator computation flow, and then call the "aclnnAsStrided" API to perform the computation.

```cpp
aclnnStatus aclnnAsStridedGetWorkspaceSize(
    const aclTensor*   x,
    const aclIntArray* size,
    const aclIntArray* stride,
    int64_t            storageOffset,
    aclTensor*         y,
    uint64_t*          workspaceSize,
    aclOpExecutor**    executor)
```

```cpp
aclnnStatus aclnnAsStrided(
    void*             workspace,
    uint64_t          workspaceSize,
    aclOpExecutor*    executor,
    const aclrtStream stream)
```

## aclnnAsStridedGetWorkspaceSize

- **Parameters**

  <table style="table-layout: fixed; width: 1500px">
  <colgroup>
    <col style="width: 180px">
    <col style="width: 120px">
    <col style="width: 300px">
    <col style="width: 350px">
    <col style="width: 250px">
    <col style="width: 100px">
    <col style="width: 100px">
    <col style="width: 100px">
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
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x (const aclTensor*)</td>
      <td>Input</td>
      <td>Source data tensor, corresponding to x in the Formula.</td>
      <td><ul>
        <li>Supports empty tensor, which is meaningful only when the output is also empty.</li>
      </ul></td>
      <td>INT64, UINT64, INT32, UINT32, FLOAT, FLOAT16, INT8, UINT8, BFLOAT16, INT16, UINT16, BOOL, COMPLEX32, COMPLEX64, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN</td>
      <td>ND</td>
      <td>1-8 (only the storage size participates in boundary validation; the view shape does not participate in the gather computation)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>size (const aclIntArray*)</td>
      <td>Input</td>
      <td>Shape of the output tensor, corresponding to D and the length of each dimension in the Formula.</td>
      <td><ul>
        <li>Length is 1-8.</li>
        <li>Elements are non-negative. A value of 0 indicates that the output is an empty tensor.</li>
      </ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>stride (const aclIntArray*)</td>
      <td>Input</td>
      <td>Stride of each dimension when reading x, corresponding to stride[d] in the Formula.</td>
      <td><ul>
        <li>Length must be consistent with size.</li>
        <li>Elements are non-negative. A value of 0 indicates broadcast copy.</li>
      </ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>storageOffset (int64_t)</td>
      <td>Input</td>
      <td>Starting storage offset for reading x, corresponding to storageOffset in the Formula.</td>
      <td><ul>
        <li>Non-negative, relative to the view start point of x.</li>
      </ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y (aclTensor*)</td>
      <td>Output</td>
      <td>Output tensor, corresponding to y in the Formula.</td>
      <td><ul>
        <li>Supports empty tensor (when size contains 0).</li>
        <li>shape must be equal to size.</li>
      </ul></td>
      <td>Consistent with x.</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be applied for on the Device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the op executor, which includes the operator computation flow.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **Return Value**

    aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

    The first-phase API performs input parameter validation and returns an error in the following scenarios:

    <table style="table-layout: fixed; width: 1000px">
    <colgroup>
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
      <td>A null pointer exists in x, y, size, stride, workspaceSize, or executor.</td>
    </tr>
    <tr>
      <td rowspan="7">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="7">161002</td>
      <td>The current chip architecture does not support this API.</td>
    </tr>
    <tr>
      <td>The data type of x or y is not within the supported range.</td>
    </tr>
    <tr>
      <td>The data type of y is inconsistent with that of x.</td>
    </tr>
    <tr>
      <td>The lengths of size and stride are inconsistent, or the length exceeds the range [1, 8].</td>
    </tr>
    <tr>
      <td>size or stride contains a negative value, or storageOffset is negative.</td>
    </tr>
    <tr>
      <td>The shape of y is inconsistent with size.</td>
    </tr>
    <tr>
      <td>The read range determined by storageOffset, size, and stride exceeds the readable storage of x.</td>
    </tr>
    </tbody>
    </table>

## aclnnAsStrided

- **Parameters**

    <table style="table-layout: fixed; width: 1000px">
    <colgroup>
    <col style="width: 180px">
    <col style="width: 120px">
    <col style="width: 700px">
    </colgroup>
    <thead>
            <tr>
              <th>Parameter</th>
              <th>Input/Output</th>
              <th>Description</th></tr>
        </thead>
        <tbody>
            <tr>
              <td>workspace</td>
              <td>Input</td>
              <td>Workspace memory address applied for on the Device side.</td></tr>
            <tr>
              <td>workspaceSize</td>
              <td>Input</td>
              <td>Workspace size applied for on the Device side, obtained by the first-phase API aclnnAsStridedGetWorkspaceSize.</td>
          </tr>
            <tr>
              <td>executor</td>
              <td>Input</td>
              <td>Op executor, which includes the operator computation flow.</td>
          </tr>
            <tr>
              <td>stream</td>
              <td>Input</td>
              <td>Stream that specifies the execution task.</td>
          </tr>
        </tbody>
    </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation: aclnnAsStrided defaults to a deterministic implementation.

- All read positions determined by storageOffset, size, and stride must fall within the valid storage range of x. Out-of-bounds reads are not allowed.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp

#include <iostream>
#include <memory>
#include <type_traits>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_as_strided.h"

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
using IntArrayPtr = std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)>;

void PrintOutResult(std::vector<int64_t>& shape, DeviceMemPtr& deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<float> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), deviceAddr.get(),
                           size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }
}

int Init(int32_t deviceId, StreamPtr& stream, bool& initialized, bool& deviceSet)
{
    // Boilerplate, initialization.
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
    // Call aclrtMalloc to allocate device-side memory.
    void* rawDeviceAddr = nullptr;
    auto ret = aclrtMalloc(&rawDeviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    deviceAddr.reset(rawDeviceAddr);
    // Call aclrtMemcpy to copy host-side data to the device-side memory.
    ret = aclrtMemcpy(deviceAddr.get(), size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // Compute the strides of the contiguous tensor.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call the aclCreateTensor API to create aclTensor.
    aclTensor* rawTensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                                           aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), deviceAddr.get());
    CHECK_RET(rawTensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return ACL_ERROR_FAILURE);
    tensor.reset(rawTensor);
    return 0;
}

int main()
{
    // 1. (Boilerplate) Initialize device/stream. See the acl API documentation.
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

    // 2. Construct the input and output. Custom construction is required based on the API definition.
    // x is the source data tensor. Materialize and generate the output with size={2,3}, stride={4,2}, storageOffset=1,
    // that is, y[i0,i1] = x[1 + i0 * 4 + i1 * 2]
    std::vector<int64_t> xShape = {16};
    std::vector<int64_t> yShape = {2, 3};
    std::vector<int64_t> sizeValue = {2, 3};
    std::vector<int64_t> strideValue = {4, 2};
    int64_t storageOffset = 1;

    DeviceMemPtr xDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr yDeviceAddr(nullptr, &aclrtFree);

    TensorPtr x(nullptr, &aclDestroyTensor);
    TensorPtr y(nullptr, &aclDestroyTensor);

    IntArrayPtr size(nullptr, &aclDestroyIntArray);
    IntArrayPtr stride(nullptr, &aclDestroyIntArray);

    std::vector<float> xHostData = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    std::vector<float> yHostData(GetShapeSize(yShape), 0);

    ret = CreateAclTensor(xHostData, xShape, aclDataType::ACL_FLOAT, xDeviceAddr, x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(yHostData, yShape, aclDataType::ACL_FLOAT, yDeviceAddr, y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the size/stride aclIntArray.
    size.reset(aclCreateIntArray(sizeValue.data(), sizeValue.size()));
    CHECK_RET(size != nullptr, LOG_PRINT("aclCreateIntArray failed.\n"); return ACL_ERROR_FAILURE);
    stride.reset(aclCreateIntArray(strideValue.data(), strideValue.size()));
    CHECK_RET(stride != nullptr, LOG_PRINT("aclCreateIntArray failed.\n"); return ACL_ERROR_FAILURE);

    // 3. Call the CANN operator library API. Modify it to the specific API name.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    // Call the first-phase API of aclnnAsStrided.
    ret = aclnnAsStridedGetWorkspaceSize(x.get(), size.get(), stride.get(), storageOffset, y.get(), &workspaceSize,
                                         &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnAsStridedGetWorkspaceSize failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg());
              return ret);

    // Allocate device memory based on the workspaceSize computed by the first-phase API.
    DeviceMemPtr workspaceAddr(nullptr, &aclrtFree);
    if (workspaceSize > static_cast<uint64_t>(0)) {
        void* rawWorkspaceAddr = nullptr;
        ret = aclrtMalloc(&rawWorkspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("allocate workspace failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg());
                  return ret);
        workspaceAddr.reset(rawWorkspaceAddr);
    }

    // Call the second-phase API of aclnnAsStrided.
    ret = aclnnAsStrided(workspaceAddr.get(), workspaceSize, executor, stream.get());
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnAsStrided failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg()); return ret);

    // 4. (Boilerplate) Synchronously wait for the task execution to finish.
    ret = aclrtSynchronizeStream(stream.get());
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg());
              return ret);

    // 5. Obtain the output value and copy the result on the device-side memory to the host side. Modify it based on the specific API definition.
    PrintOutResult(yShape, yDeviceAddr);

    return 0;
}
```
