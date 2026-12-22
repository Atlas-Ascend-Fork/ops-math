# aclnnAddLora

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:42:37.601Z pushedAt=2026-11-25T07:56:49.794Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Not supported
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

- Description:

  Multiplies the input x with the corresponding weightA and weightB based on the input indices, and then accumulates the result onto the input y and outputs it.

- Formula:

  Given an input tensor x, the AddLora function performs the following computation:

  1. Rearrange x according to the indices in indices, so that x corresponding to the same group of weights are placed together.

  2. Iterate over each LoRA group, and perform matrix multiplication on the corresponding x and weightA respectively:

     $$
     Z1 = x_{i} \cdot weightA[i, layerIdx, :, :]
     $$
  3. The resulting `Z1` then undergoes matrix multiplication with weightB:

     $$
     Z2 = Z1 \cdot weightB[i, layerIdx, :, :] \times scale
     $$
  4. Finally accumulate `Z2` onto y:

     $$
     \text{out} = y[:, yOffset: yOffset+ySliceSize] + Z2
     $$

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). First call the "aclnnAddLoraGetWorkspaceSize" API to obtain the input parameters and compute the required workspace size according to the computation flow. Then call the "aclnnAddLora" API to execute the computation.

```Cpp
aclnnStatus aclnnAddLoraGetWorkspaceSize(
    const aclTensor *y,
    const aclTensor *x,
    const aclTensor *weightB,
    const aclTensor *indices,
    const aclTensor *weightAOptional,
    int64_t          layerIdx,
    double           scale,
    int64_t          yOffset,
    int64_t          ySliceSize,
    const aclTensor *out,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnAddLora(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnAddLoraGetWorkspaceSize

- **Parameters:**

  <table style="table-layout: fixed; width: 1420px"><colgroup>
  <col style="width: 271px">
  <col style="width: 115px">
  <col style="width: 220px">
  <col style="width: 250px">
  <col style="width: 177px">
  <col style="width: 104px">
  <col style="width: 138px">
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
      <td>y (aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the tensor to be accumulated and updated, which is y in the formula.</td>
      <td><ul><li>shape dimension is 2D: [B, H3], where H3 is an integer multiple of 16, and the range of H3 must support 1-131072.</li><li>The first dimension must be consistent with the first dimension of x, both denoted by `B`.</li><li>Empty tensor is not supported.</li></ul></td>
      <td>FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x (aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the input tensor before grouping, which is x in the formula.</td>
      <td><ul><li>shape dimension is 2D: [B, H1], H1 is an integer multiple of 16, and the range of H1 must support 1-131072.</li><li>Empty tensor is not supported.</li></ul></td>
      <td>FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>weightB (aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the second weight matrix for matrix multiplication, which is weightB in the formula.</td>
      <td><ul><li>shape dimension is 4D: [W, L, H2, R]. The third dimension must be less than or equal to the second dimension of y (H2 ≤ H3), and H2 is an integer multiple of 16. The range of H2 must support 1-131072. The range of R must support 1-256, and R is an integer multiple of 16.</li><li>Empty tensor is not supported.</li></ul></td>
      <td>FLOAT16</td>
      <td>ND</td>
      <td>4</td>
      <td>√</td>
    </tr>
     <tr>
      <td>indices (aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the grouping index of the input x, which is the input indices in the formula.</td>
      <td><ul><li>shape dimension is 1D: [B].</li><li>The first dimension must be consistent with the first dimension of x and y, all denoted by `B`.</li><li>Empty tensor is not supported.</li></ul></td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>weightAOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the first weight matrix for matrix multiplication. When it is null, the first matrix multiplication is skipped. It is weightA in the formula.</td>
      <td><ul><li>shape dimension is 4D: [W, L, R, H1]. The first two dimensions must be consistent with the first two dimensions of `weightB`, denoted by `W` and `L`, where the range of W supports 1-32 and the range of L supports 1-32. The third dimension must be consistent with the fourth dimension of `weightB`, both denoted by `R`. The fourth dimension must be consistent with the second dimension of `x`, both denoted by `H1`, and must be an integer multiple of 16.</li><li>Empty tensor is not supported.</li></ul></td>
      <td>FLOAT16</td>
      <td>ND</td>
      <td>4</td>
      <td>√</td>
    </tr>
    <tr>
      <td>layerIdx (int64_t)</td>
      <td>Input</td>
      <td>Indicates the layer index, which is layerIdx in the formula.</td>
      <td>The value must be less than the second dimension L of weightB.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scale (double)</td>
      <td>Input</td>
      <td>Indicates the scaling factor, which is scale in the formula.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>yOffset (int64_t)</td>
      <td>Input</td>
      <td>Indicates the offset when y is updated, which is yOffset in the formula.</td>
      <td>The value must be less than the second dimension H3 of y.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>ySliceSize (int64_t)</td>
      <td>Input</td>
      <td>Indicates the range when y is updated, which is ySliceSize in the formula.</td>
      <td>The value must be less than or equal to the third dimension H2 of weightB.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out (aclTensor*)</td>
      <td>Output</td>
      <td>Output tensor, which is the output out in the formula.</td>
      <td><ul><li>The data type of the output remains consistent with the input.</li><li>The output shape dimension is consistent with the shape dimension of the input y.</li></ul></td>
      <td>FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>×</td>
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
      <td>Returns the op executor, which contains the operator computation flow.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

  <!-- npu="910b" id7 -->
  - <term>Atlas A2 products</term>: The data formats of weightB and weightAOptional support ND.
  <!-- end id7 -->

  <!-- npu="310p" id8 -->
  - <term>Atlas inference products</term>: The data formats of weightB and weightAOptional support ND.
  <!-- end id8 -->

  <!-- npu="950" id9 -->
  - <term>Ascend 950PR&950DT products</term>: The data formats of weightB and weightAOptional support ND.
  <!-- end id9 -->

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="table-layout: fixed; width: 1048px"><colgroup>
  <col style="width: 319px">
  <col style="width: 108px">
  <col style="width: 621px">
  </colgroup>
  <thead>
    <tr>
      <th>Error Code</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>The input parameters (x, y, weightB, indices) or the output parameter out is a null pointer.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>The data type of the input parameters (x, y, weightB, indices) or the output parameter is not within the supported range.</td>
    </tr>
    <tr>
      <td rowspan="2">ACLNN_ERR_INNER_TILING_ERROR</td>
      <td rowspan="2">561002</td>
      <td>The shape information of multiple input tensors does not match (see Parameters for details).</td>
    </tr>
    <tr>
      <td>The shape information of the input tensor is not supported (see Parameters for details).</td>
    </tr>
  </tbody>
  </table>

## aclnnAddLora

- **Parameters:**

  <table style="table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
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
      <td>Workspace memory address applied for on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size applied for on the Device side, obtained by the first-phase API aclnnAddLoraGetWorkspaceSize.</td>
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

- Deterministic computation:
  - aclnnAddLora defaults to a deterministic implementation.
- Range of R:
  <!-- npu="950,910b" id10 -->
  - <term>Ascend 950PR&950DT products</term>, <term>Atlas A2 products</term>: When weightA is not passed, R supports 1-256 and H1 must be greater than or equal to R; when weightA is passed, R supports 1-128.
  <!-- end id10 -->
  <!-- npu="310p" id11 -->
  - <term>Atlas inference products</term>: When weightA is passed, R supports 1-128; when weightA is not passed, the fourth dimension of weightB must be equal to the second dimension of x (H1) and is not limited by the range of R.
  <!-- end id11 -->

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <memory>
#include <type_traits>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_add_lora.h"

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
        LOG_PRINT("mean result[%ld] is: %f\n", i, resultData[i]);
    }
}

int Init(int32_t deviceId, StreamPtr& stream, bool& initialized, bool& deviceSet)
{
    // Boilerplate. Initialize.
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
    // Fill in deviceId according to the actual device.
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
    int32_t batchSize = 1;
    int32_t H1 = 16;
    int32_t H2 = 16;
    int32_t R = 16;
    int32_t loraNum = 1;
    int32_t layerNum = 1;

    std::vector<int64_t> xShape = {batchSize, H1};
    std::vector<int64_t> yShape = {batchSize, H2};
    std::vector<int64_t> weightBShape = {loraNum, layerNum, H2, R};
    std::vector<int64_t> indicesShape = {batchSize};
    std::vector<int64_t> weightAShape = {loraNum, layerNum, R, H1};
    std::vector<int64_t> outShape = {batchSize, H2};

    std::vector<float> xHostData(batchSize * H1, 1);
    std::vector<float> yHostData(batchSize * H2, 1);
    std::vector<float> weightBHostData(loraNum * layerNum * H2 * R, 1);
    std::vector<float> indicesHostData(batchSize, 0);
    std::vector<float> weightAHostData(loraNum * layerNum * R * H1, 1);
    std::vector<float> outHostData(batchSize * H2, 1);

    DeviceMemPtr xInputDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr yInputDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr weightBInputDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr indicesInputDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr weightAInputDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr outDeviceAddr(nullptr, &aclrtFree);

    TensorPtr xInput(nullptr, &aclDestroyTensor);
    TensorPtr yInput(nullptr, &aclDestroyTensor);
    TensorPtr weightBInput(nullptr, &aclDestroyTensor);
    TensorPtr indicesInput(nullptr, &aclDestroyTensor);
    TensorPtr weightAInput(nullptr, &aclDestroyTensor);
    TensorPtr out(nullptr, &aclDestroyTensor);

    // Create input x.
    ret = CreateAclTensor(xHostData, xShape, aclDataType::ACL_FLOAT16, xInputDeviceAddr, xInput);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create input y.
    ret = CreateAclTensor(yHostData, yShape, aclDataType::ACL_FLOAT16, yInputDeviceAddr, yInput);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create input weightB.
    ret = CreateAclTensor(weightBHostData, weightBShape, aclDataType::ACL_FLOAT16, weightBInputDeviceAddr,
                          weightBInput);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create input indices.
    ret = CreateAclTensor(indicesHostData, indicesShape, aclDataType::ACL_INT32, indicesInputDeviceAddr, indicesInput);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create input weightA.
    ret = CreateAclTensor(weightAHostData, weightAShape, aclDataType::ACL_FLOAT16, weightAInputDeviceAddr,
                          weightAInput);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create out aclTensor.
    ret = CreateAclTensor(outHostData, outShape, aclDataType::ACL_FLOAT16, outDeviceAddr, out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    int64_t layer_idx = 0;
    double scale = 1.0;
    int64_t y_offset = 0;
    int64_t y_slice_size = H2;

    // 3. Call the CANN operator library API. Modify it to the specific API name.
    uint64_t workspaceSize = 16 * 1024 * 1024;
    aclOpExecutor* executor;

    // Call the first-phase API of aclnnAddLora.
    ret = aclnnAddLoraGetWorkspaceSize(yInput.get(), xInput.get(), weightBInput.get(), indicesInput.get(),
                                       weightAInput.get(), layer_idx, scale, y_offset, y_slice_size, out.get(),
                                       &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAddLoraGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    // Allocate device memory according to the workspaceSize computed by the first-phase API.
    DeviceMemPtr workspaceAddr(nullptr, &aclrtFree);
    if (workspaceSize > static_cast<uint64_t>(0)) {
        void* rawWorkspaceAddr = nullptr;
        ret = aclrtMalloc(&rawWorkspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddr.reset(rawWorkspaceAddr);
    }

    // Call the second-phase API of aclnnAddLora.
    ret = aclnnAddLora(workspaceAddr.get(), workspaceSize, executor, stream.get());
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAddLora failed. ERROR: %d\n", ret); return ret);

    // 4. (Boilerplate) Synchronously wait for the task execution to finish.
    ret = aclrtSynchronizeStream(stream.get());
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. Obtain the output value. Copy the result on the device-side memory to the host side. Modify it according to the specific API definition.
    PrintOutResult(outShape, outDeviceAddr);

    return 0;
}
```
