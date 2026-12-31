# aclnnLinalgCholesky

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-16T13:12:10.818Z pushedAt=2026-12-17T06:38:03.809Z nl=2 -->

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
- <term>Atlas inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

- Description: Computes the Cholesky decomposition of one or more real symmetric positive definite matrices.
- When upper is false, out is a lower triangular matrix that satisfies:

  $$
  self = out \times out^{H}
  $$

- When upper is true, out is an upper triangular matrix that satisfies:

  $$
  self = out^{H} \times out
  $$

## Prototype

Each operator is divided into a [two-phase API](../../../docs/en/context/two_phase_api.md). First call the "aclnnLinalgCholeskyGetWorkspaceSize" API to obtain the workspace size required for the computation and the executor that includes the operator computation flow. Then call the "aclnnLinalgCholesky" API to execute the computation.

```Cpp
aclnnStatus aclnnLinalgCholeskyGetWorkspaceSize(
  const aclTensor   *self,
  bool              upper,
  aclTensor         *out,
  uint64_t          *workspaceSize,
  aclOpExecutor     **executor)
```

```Cpp
aclnnStatus aclnnLinalgCholesky(
  void               *workspace,
  uint64_t           workspaceSize,
  aclOpExecutor      *executor,
  const aclrtStream  stream)
```

## aclnnLinalgCholeskyGetWorkspaceSize

- **Parameters:**

  <table style="table-layout: fixed; width: 1537px"><colgroup>
  <col style="width: 200px">
  <col style="width: 120px">
  <col style="width: 300px">
  <col style="width: 330px">
  <col style="width: 212px">
  <col style="width: 100px">
  <col style="width: 130px">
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
      <td>self (aclTensor*)</td>
      <td>Input</td>
      <td>Input self in the formula.</td>
      <td>The last two dimensions of shape must be equal. self must be a real symmetric positive definite matrix.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>2-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>upper (bool)</td>
      <td>Input</td>
      <td>Selects upper triangular or lower triangular Cholesky decomposition.</td>
      <td><ul><li>True: Performs upper triangular Cholesky decomposition.</li><li>False: Performs lower triangular Cholesky decomposition.</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out (aclTensor*)</td>
      <td>Output</td>
      <td>Output out in the formula.</td>
      <td><ul><li>Data type is the same as self.</li><li>Shape is the same as self.</li></ul></td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>2-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to allocate on the Device side.</td>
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

  This API does not validate the symmetry and positive definiteness of the self data.

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="table-layout: fixed; width: 1149px"><colgroup>
  <col style="width: 291px">
  <col style="width: 135px">
  <col style="width: 723px">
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
      <td>self, out, workspaceSize, or executor is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="9">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="9">161002</td>
      <td>The data types of self and out are inconsistent.</td>
    </tr>
    <tr>
      <td>The storage formats of self and out are inconsistent, or a private format is used.</td>
    </tr>
    <tr>
      <td>The data type of self is not within the supported range.</td>
    </tr>
    <tr>
      <td>The data type of out is not within the supported range.</td>
    </tr>
    <tr>
      <td>The dimension of self is greater than 8.</td>
    </tr>
    <tr>
      <td>The shapes of self and out are inconsistent.</td>
    </tr>
    <tr>
      <td>The dimension of self is less than 2.</td>
    </tr>
    <tr>
      <td>The last two dimensions of self are not equal.</td>
    </tr>
    <tr>
      <td>The size of the last dimension of self exceeds 8192.</td>
    </tr>
  </tbody>
  </table>

## aclnnLinalgCholesky

- **Parameters:**

  <table style="table-layout: fixed; width: 1151px"><colgroup>
  <col style="width: 184px">
  <col style="width: 134px">
  <col style="width: 833px">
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
      <td>Workspace size allocated on the Device side, obtained by the first-phase API aclnnLinalgCholeskyGetWorkspaceSize.</td>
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

  For non-positive-definite input, the computation may fail. The error may be reported when synchronizing the stream.

## Constraints

- Dimension constraint: The dimension (rank) of self must be within the range [2, 8]. The last two dimensions must be equal to form a square matrix. The last dimension M must be within the range [0, 8192]. Otherwise, 161002 (ACLNN_ERR_PARAM_INVALID) is returned.
- Data type: FLOAT, FLOAT16, and BFLOAT16 are supported.
- Empty tensor: An empty tensor that satisfies the parameter constraints is a valid input. The first-phase API returns success, and workspaceSize is 0.
- Determinism: The computation result is deterministic.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <new>
#include <memory>
#include <type_traits>
#include <vector>
#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_linalg_cholesky.h"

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

// The guard attempts to reclaim resources on the normal exit path before submission or after stream synchronization succeeds.
using StreamPtr = std::unique_ptr<std::remove_pointer<aclrtStream>::type, decltype(&aclrtDestroyStream)>;
using DeviceMemPtr = std::unique_ptr<void, decltype(&aclrtFree)>;
using TensorPtr = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
void DestroyUnusedExecutor(aclOpExecutor* executor)
{
    if (executor == nullptr) {
        return;
    }
    auto ret = aclSetAclOpExecutorRepeatable(executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclSetAclOpExecutorRepeatable failed. ERROR: %d\n", ret);
        return;
    }
    ret = aclDestroyAclOpExecutor(executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclDestroyAclOpExecutor failed. ERROR: %d\n", ret);
    }
}

using ExecutorPtr = std::unique_ptr<aclOpExecutor, decltype(&DestroyUnusedExecutor)>;

// Standalone failure boundary: never release submitted buffers before a successful wait.
class PendingStreamGuard {
public:
    explicit PendingStreamGuard(aclrtStream stream) noexcept : stream_(stream) {}
    PendingStreamGuard(const PendingStreamGuard&) = delete;
    PendingStreamGuard& operator=(const PendingStreamGuard&) = delete;

    void MarkSubmitted() noexcept { pending_ = true; }
    void RecordApiStatus(int status) noexcept
    {
        apiStatus_ = status;
        apiStatusKnown_ = true;
    }

    aclError Synchronize(bool fromCleanup = false) noexcept
    {
        const auto syncStatus = aclrtSynchronizeStream(stream_);
        if (syncStatus != ACL_SUCCESS) {
            // A failed wait does not establish completion. This standalone process stops
            // without normal destruction; it does not claim graceful resource recovery.
            std::fprintf(stderr,
                         "Pending stream failed: api2_status_known=%d api2_status=%d "
                         "sync_status=%d cleanup=%d; exiting without normal cleanup\n",
                         static_cast<int>(apiStatusKnown_), apiStatus_, static_cast<int>(syncStatus),
                         static_cast<int>(fromCleanup));
            std::fflush(stderr);
            std::_Exit(EXIT_FAILURE);
        }
        pending_ = false;
        return syncStatus;
    }

    ~PendingStreamGuard() noexcept
    {
        if (pending_) {
            (void)Synchronize(true);
        }
    }

private:
    aclrtStream stream_;
    bool pending_ = false;
    bool apiStatusKnown_ = false;
    int apiStatus_ = 0;
};

int Init(int32_t deviceId, StreamPtr& stream, bool& initialized, bool& deviceSet)
{
    // Boilerplate, resource initialization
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
    // Call aclrtMalloc to allocate device-side memory. Hand it over to the deviceAddr guard immediately after success.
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

    // Call aclCreateTensor to create an aclTensor. Hand it over to the tensor guard immediately after success.
    aclTensor* rawTensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                                           aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), deviceAddr.get());
    CHECK_RET(rawTensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return ACL_ERROR_FAILURE);
    tensor.reset(rawTensor);
    return 0;
}

int RunExample()
{
    // 1. (Boilerplate) Initialize device/stream. See the acl API manual.
    // Fill in deviceId according to your actual device.
    int32_t deviceId = 0;
    bool initialized = false;
    bool deviceSet = false;
    // After the submitted task completes, the Device and ACL context are reclaimed according to the set state only when the normal scope exits.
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

    // 2. Construct input and output. Custom construction is needed based on the API.
    std::vector<int64_t> selfShape = {3, 3};
    std::vector<int64_t> outShape = {3, 3};
    DeviceMemPtr selfDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr outDeviceAddr(nullptr, &aclrtFree);
    TensorPtr self(nullptr, &aclDestroyTensor);
    TensorPtr out(nullptr, &aclDestroyTensor);
    std::vector<float> selfHostData = {6, -3, 1, -3, 2, 0, 1, 0, 4};
    std::vector<float> outHostData(9, 0);
    // Create the self aclTensor.
    ret = CreateAclTensor(selfHostData, selfShape, aclDataType::ACL_FLOAT, selfDeviceAddr, self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the out aclTensor.
    ret = CreateAclTensor(outHostData, outShape, aclDataType::ACL_FLOAT, outDeviceAddr, out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. Call the CANN operator library API. Modify it to the specific API name.
    uint64_t workspaceSize = 0;
    DeviceMemPtr workspaceAddr(nullptr, &aclrtFree);
    aclOpExecutor* executor = nullptr;
    // Call the first-phase API of aclnnLinalgCholesky.
    ret = aclnnLinalgCholeskyGetWorkspaceSize(self.get(), false, out.get(), &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLinalgCholeskyGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    ExecutorPtr executorGuard(executor, &DestroyUnusedExecutor);
    // Allocate device memory according to the workspaceSize computed by the first-phase API. Hand it over to the workspaceAddr guard after success.
    if (workspaceSize > static_cast<uint64_t>(0)) {
        void* rawWorkspaceAddr = nullptr;
        ret = aclrtMalloc(&rawWorkspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddr.reset(rawWorkspaceAddr);
    }
    // Call the second-phase API of aclnnLinalgCholesky.
    PendingStreamGuard pendingStream(stream.get());
    pendingStream.MarkSubmitted();
    ret = aclnnLinalgCholesky(workspaceAddr.get(), workspaceSize, executorGuard.release(), stream.get());
    pendingStream.RecordApiStatus(ret);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLinalgCholesky failed. ERROR: %d\n", ret); return ret);

    // 4. (Boilerplate) Synchronize and wait for the task to complete.
    ret = pendingStream.Synchronize();

    // 5. Obtain the output value. Copy the result on the device-side memory to the host side. Modify it according to the API definition of the specific API.
    auto size = GetShapeSize(outShape);
    std::vector<float> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr.get(),
                      size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }

    // 6. The submitted task performs normal resource destruction only after stream synchronization succeeds.
    // This standalone example terminates directly when synchronization reports an error, without claiming that resource cleanup succeeds.
    // A failure of the pending executor cleanup API records an error and does not guarantee successful reclamation.
    return 0;
}

int main()
{
    try {
        return RunExample();
    } catch (const std::bad_alloc& error) {
        std::fprintf(stderr, "Host allocation failed: %s\n", error.what());
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Host exception: %s\n", error.what());
    }
    return EXIT_FAILURE;
}
```
