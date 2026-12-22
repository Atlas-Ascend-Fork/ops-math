# aclnnTransformBiasRescaleQkv

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:48:25.769Z pushedAt=2026-11-25T07:56:49.874Z nl=2 -->

## Applicable Products

<!-- npu="960" id7 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id7 -->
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
- <term>Atlas inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

- Description:
  The TransformBiasRescaleQkv operator is an API for processing query, key, and value vectors in the multi-head attention mechanism. It adjusts the bias and rescaling factor of these vectors to optimize the attention computation process.

- Formula:
  The element-wise computation process is shown in the formula:

  $$

  q_o=(q_i+q_{bias})/\sqrt{dim\_per\_head}\\

  $$

  $$

  k_o=k_i+k_{bias}\\

  $$

  $$

    v_o=v_i+v_{bias}

  $$

  Where:

  - dim_per_head is the dimension of each attention head.
  - q<sub>o</sub>, k<sub>o</sub>, and v<sub>o</sub> are the output elements of the query, key, and value vectors, respectively.
  - q<sub>i</sub>, k<sub>i</sub>, and v<sub>i</sub> are the input elements of the query, key, and value vectors, respectively.
  - q<sub>bias</sub>, k<sub>bias</sub>, and v<sub>bias</sub> are the bias elements of the query, key, and value vectors, respectively.

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnTransformBiasRescaleQkvGetWorkspaceSize" API to obtain the input parameters and compute the required workspace size according to the computation flow. Then call the "aclnnTransformBiasRescaleQkv" API to execute the computation.

```Cpp
aclnnStatus aclnnTransformBiasRescaleQkvGetWorkspaceSize(
    const aclTensor *qkv,
    const aclTensor *qkvBias,
    int64_t          numHeads,
    const aclTensor *qOut,
    const aclTensor *kOut,
    const aclTensor *vOut,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnTransformBiasRescaleQkv(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnTransformBiasRescaleQkvGetWorkspaceSize

- **Parameters:**

  <table style="table-layout: fixed; width: 1370px"><colgroup>
  <col style="width: 171px">
  <col style="width: 115px">
  <col style="width: 220px">
  <col style="width: 200px">
  <col style="width: 177px">
  <col style="width: 104px">
  <col style="width: 238px">
  <col style="width: 145px">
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
      <td>qkv (aclTensor*)</td>
      <td>Input</td>
      <td>Input tensor, which is q<sub>i</sub>, k<sub>i</sub>, and v<sub>i</sub> in the formula.</td>
      <td>A three-dimensional tensor with shape {B,T,3 * num_heads * dim_per_head}. B is the batch size, T is the sequence length, num_heads is the number of attention heads, and dim_per_head is the dimension for each attention head.</td>
      <td>BFLOAT16, FLOAT16, FLOAT</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>qkvBias (aclTensor*)</td>
      <td>Input</td>
      <td>Input tensor, which is q<sub>bias</sub>, k<sub>bias</sub>, and v<sub>bias</sub> in the formula.</td>
      <td><ul><li>A one-dimensional tensor with shape {3 * num_heads * dim_per_head}.</li><li>Empty tensors are not supported.</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>numHeads (int64_t)</td>
      <td>Input</td>
      <td>Input number of heads.</td>
      <td>The value is greater than 0, which is num_heads in the shape of qkv and qkvBias.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
     <tr>
      <td>qOut (aclTensor*)</td>
      <td>Output</td>
      <td>Output tensor, which is q<sub>o</sub> in the formula.</td>
      <td>A four-dimensional tensor with shape {B,num_heads,T,dim_per_head}.</td>
      <td>BFLOAT16, FLOAT16, FLOAT</td>
      <td>ND</td>
      <td>4</td>
      <td>×</td>
    </tr>
    <tr>
      <td>kOut (aclTensor*)</td>
      <td>Output</td>
      <td>Output tensor, which is k<sub>o</sub> in the formula.</td>
      <td>A four-dimensional tensor with shape {B,num_heads,T,dim_per_head}.</td>
      <td>BFLOAT16, FLOAT16, FLOAT</td>
      <td>ND</td>
      <td>4</td>
      <td>×</td>
    </tr>
    <tr>
      <td>vOut (aclTensor*)</td>
      <td>Output</td>
      <td>Output tensor, which is v<sub>o</sub> in the formula.</td>
      <td>A four-dimensional tensor with shape {B,num_heads,T,dim_per_head}.</td>
      <td>BFLOAT16, FLOAT16, FLOAT</td>
      <td>ND</td>
      <td>4</td>
      <td>×</td>
    </tr>
      <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be applied on the Device side.</td>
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
  </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="table-layout: fixed; width: 1145px"><colgroup>
  <col style="width: 295px">
  <col style="width: 134px">
  <col style="width: 716px">
  </colgroup>
  <thead>
    <tr>
      <th>Error Code</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>The input and output passed in are null pointers.</td>
    </tr>
    <tr>
      <td rowspan="2">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="2">161002</td>
      <td>The data type and data format of qkv and qkvBias are not in the supported range.</td>
    </tr>
    <tr>
      <td>The data types of qkv and qkvBias are inconsistent.</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_INNER_TILING_ERROR</td>
      <td rowspan="5">561002</td>
      <td>The shapes of qkv and qkvBias do not meet the requirements in Parameters (for example, the dimension of qkv is not 3, or the dimension of qkvBias is not 1).</td>
    </tr>
    <tr>
      <td>numHeads is less than or equal to 0.</td>
    </tr>
    <tr>
      <td>The size of the last dimension of qkv cannot be divided by 3.</td>
    </tr>
    <tr>
      <td>The size of the last dimension of qkv divided by 3 cannot be divided by numHeads.</td>
    </tr>
    <tr>
      <td>The number of elements in qkvBias is not equal to 3 * numHeads * dim_per_head.</td>
    </tr>
  </tbody></table>

## aclnnTransformBiasRescaleQkv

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
      <td>Workspace memory address applied on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size applied on the Device side, obtained by the first-phase API aclnnTransformBiasRescaleQkvGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor, which includes the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream that specifies the task to execute.</td>
    </tr>
  </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation:
  - aclnnTransformBiasRescaleQkv defaults to a deterministic implementation.

- The data types of the input qkv and qkvBias must be consistent with those of the output qOut, kOut, and vOut.
- If the input is NaN, the output is also NaN. If the input is Inf, the output is also Inf.
- If the input is -Inf, the output is also -Inf.
- The shape of qkv must be three-dimensional {B, T, 3 \* numHeads \* dim_per_head}. The size of the last dimension must be divisible by 3, and after division by 3 it must be divisible by numHeads. The shape of qkvBias must be one-dimensional {3 \* numHeads \* dim_per_head}.
- The value of numHeads must be greater than 0.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <memory>
#include <type_traits>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_transform_bias_rescale_qkv.h"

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

void PrintOutResult(std::vector<int64_t>& shape, DeviceMemPtr& deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<float> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), deviceAddr.get(),
                           size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("outPut result[%ld] is: %f\n", i, resultData[i]);
    }
}

void PrintInResult(std::vector<int64_t>& shape, DeviceMemPtr& deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<float> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), deviceAddr.get(),
                           size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("input[%ld] is: %f\n", i, resultData[i]);
    }
}

int Init(int32_t deviceId, StreamPtr& stream, bool& initialized, bool& deviceSet)
{
    // (Fixed writing) Initialize.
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
    // Call aclrtMalloc to allocate memory on the device.
    auto ret = aclrtMalloc(&rawDeviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    deviceAddr.reset(rawDeviceAddr);
    // Call aclrtMemcpy to copy the data on the host to the memory on the device.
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

int main()
{
    // 1. (Boilerplate) Initialize the device/stream. For details, see the acl API manual.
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
    // qkv
    int64_t B = 3;
    int64_t T = 4;
    int64_t n = 3;
    int64_t d = 16;
    std::vector<int64_t> qkvShape = {B, T, 3 * n * d};
    int qkvCount = B * T * 3 * n * d;
    std::vector<float> qkvHostData(qkvCount, 1);

    for (int i = 0; i < qkvCount; ++i) {
        qkvHostData[i] = i * 1.0;
    }

    DeviceMemPtr qkvDeviceAddr(nullptr, &aclrtFree);
    TensorPtr qkv(nullptr, &aclDestroyTensor);
    // Create the input aclTensor.
    ret = CreateAclTensor(qkvHostData, qkvShape, aclDataType::ACL_FLOAT, qkvDeviceAddr, qkv);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // qkvBias
    std::vector<int64_t> qkvBiasShape = {3 * n * d};
    std::vector<float> qkvBiasHostData(3 * n * d, 0.5);

    DeviceMemPtr qkvBiasDeviceAddr(nullptr, &aclrtFree);
    TensorPtr qkvBias(nullptr, &aclDestroyTensor);
    // Create the input aclTensor.
    ret = CreateAclTensor(qkvBiasHostData, qkvBiasShape, aclDataType::ACL_FLOAT, qkvBiasDeviceAddr, qkvBias);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<int64_t> outShape = {B, n, T, d};
    std::vector<float> outHostData(qkvCount / 3, 1);
    TensorPtr outQ(nullptr, &aclDestroyTensor);
    TensorPtr outK(nullptr, &aclDestroyTensor);
    TensorPtr outV(nullptr, &aclDestroyTensor);
    DeviceMemPtr outQDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr outKDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr outVDeviceAddr(nullptr, &aclrtFree);

    // Create the output aclTensor.
    ret = CreateAclTensor(outHostData, outShape, aclDataType::ACL_FLOAT, outQDeviceAddr, outQ);
    ret = CreateAclTensor(outHostData, outShape, aclDataType::ACL_FLOAT, outKDeviceAddr, outK);
    ret = CreateAclTensor(outHostData, outShape, aclDataType::ACL_FLOAT, outVDeviceAddr, outV);

    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. Call the CANN operator library API. Modify it to the specific API name.
    uint64_t workspaceSize = 16 * 1024 * 1024;
    aclOpExecutor* executor;

    // LOG_PRINT("qkv input=====");
    // PrintInResult(qkvShape, &qkvDeviceAddr);

    // LOG_PRINT("qkvBias input=====");
    // PrintInResult(qkvBiasShape, &qkvBiasDeviceAddr);

    // Call the first-phase API of aclnnTransformBiasRescaleQkv.
    ret = aclnnTransformBiasRescaleQkvGetWorkspaceSize(qkv.get(), qkvBias.get(), n, outQ.get(), outK.get(), outV.get(),
                                                       &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTransformBiasRescaleQkvGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    // Allocate device memory according to the workspaceSize computed by the first-phase API.
    DeviceMemPtr workspaceAddr(nullptr, &aclrtFree);
    if (workspaceSize > static_cast<uint64_t>(0)) {
        void* rawWorkspaceAddr = nullptr;
        ret = aclrtMalloc(&rawWorkspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddr.reset(rawWorkspaceAddr);
    }

    // Call the second-phase API of aclnnTransformBiasRescaleQkv.
    ret = aclnnTransformBiasRescaleQkv(workspaceAddr.get(), workspaceSize, executor, stream.get());
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTransformBiasRescaleQkv failed. ERROR: %d\n", ret); return ret);

    // 4. (Boilerplate) Synchronize and wait for the task execution to finish.
    ret = aclrtSynchronizeStream(stream.get());
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. Obtain the output value and copy the result from the device memory to the host side. Modify it according to the API definition.
    LOG_PRINT("q output=====");
    PrintOutResult(outShape, outQDeviceAddr);

    LOG_PRINT("k output=====");
    PrintOutResult(outShape, outKDeviceAddr);

    LOG_PRINT("v output=====");
    PrintOutResult(outShape, outVDeviceAddr);

    return 0;
}
```
