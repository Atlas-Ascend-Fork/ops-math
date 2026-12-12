# aclnnSignBitsPack

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-23T02:03:48.016Z -->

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

Packs the non-negative flags of FLOAT16 or FLOAT32 inputs into UINT8.

- The flags of every eight input elements are packed into one `UINT8` byte, least significant bit first (LSB-first). The first element in each group maps to `bit0` and the eighth to `bit7`.
- The flag is `1` when `x >= 0` and `0` when `x < 0`.
- If the final group contains fewer than eight elements, the unused high bits of the last byte are set to `0`.
- Positive infinity (`+Inf`) is encoded as `1`, and negative infinity (`-Inf`) as `0`.

## Function Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). First call "aclnnSignBitsPackGetWorkspaceSize" to obtain the workspace size required for computation and the executor containing the operator computation flow, and then call "aclnnSignBitsPack" to perform the computation.

```cpp
aclnnStatus aclnnSignBitsPackGetWorkspaceSize(
  const aclTensor  *self,
  int64_t           size,
  aclTensor        *out,
  uint64_t         *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnSignBitsPack(
  void             *workspace,
  uint64_t          workspaceSize,
  aclOpExecutor    *executor,
  aclrtStream       stream)
```

## aclnnSignBitsPackGetWorkspaceSize

- **Parameters**

  <table style="table-layout: fixed; width: 1500px"><colgroup>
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
      <th>Dimensions (shape)</th>
      <th>Non-contiguous Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>self (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the floating-point tensor to be packed, from which the non-negative flag of each element is extracted.</td>
      <td><li>Empty tensors are supported.</li><li>NaN values are not supported.</li><li>Both +0 and -0 are treated as non-negative (the flag is 1).</li></td>
      <td>FLOAT16, FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>size (int64_t)</td>
      <td>Input</td>
      <td>Indicates the first dimension of the output tensor during reshape.</td>
      <td>The value must be a positive integer (size &ge; 1), and ceil(N/8) must be divisible by size.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the non-negative flag packing result. Every eight input elements are packed into one UINT8 byte, with the first input element mapped to bit0 and the eighth to bit7.</td>
      <td><li>Empty tensor is supported.</li><li>The first dimension of the output must be equal to size.</li><li>When the number of elements in self is not divisible by 8, the total output length is (number of elements in self // 8) + 1; when the number of elements in self is divisible by 8, the total output length is (number of elements in self / 8). The unused high bits of the last byte are set to 0.</li></td>
      <td>UINT8</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be requested on the Device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the op executor, which contains the computation flow of the operator.</td>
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

    <table style="table-layout: fixed; width: 1000px"><colgroup>
    <col style="width: 300px">
    <col style="width: 150px">
    <col style="width: 550px">
    </colgroup>
    <thead>
      <tr>
      <th>Return value</th>
      <th>Error code</th>
      <th>Description</th>
    </tr>
    </thead>
    <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>self, out, workspaceSize, or executor is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>The data type of self or out is out of the supported range.</td>
    </tr>
    <tr>
      <td>The dimension of self is not 1, or the dimension of out is not 2.</td>
    </tr>
    <tr>
      <td>size is less than or equal to 0, or ceil(N/8) is not divisible by size.</td>
    </tr>
    <tr>
      <td>The size of the first dimension of out is not equal to size.</td>
    </tr>
    <tr>
      <td>The size of the second dimension of out is not equal to ceil(N/8)/size.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_CREATE_EXECUTOR</td>
      <td>561101</td>
      <td>Failed to create the internal operator executor.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_NULLPTR</td>
      <td>561103</td>
      <td>Internal tensor creation, operator registration, input contiguous conversion, or output ViewCopy failed.</td>
    </tr>
    </tbody></table>

## aclnnSignBitsPack

- **Parameters**

    <table style="table-layout: fixed; width: 1000px"><colgroup>
    <col style="width: 180px">
    <col style="width: 120px">
    <col style="width: 700px">
    </colgroup>
    <thead>
            <tr><th>Parameter</th><th>Input/Output</th><th>Description</th></tr>
        </thead>
        <tbody>
            <tr><td>workspace</td><td>Input</td><td>Workspace memory address allocated on the Device.</td></tr>
            <tr><td>workspaceSize</td><td>Input</td><td>Size of the workspace allocated on the Device, obtained by the first-phase API aclnnSignBitsPackGetWorkspaceSize.</td></tr>
            <tr><td>executor</td><td>Input</td><td>Executor of the op, containing the operator computation flow.</td></tr>
            <tr><td>stream</td><td>Input</td><td>Stream for executing tasks.</td></tr>
        </tbody>
    </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation: aclnnSignBitsPack defaults to a deterministic implementation.
- The input self must be 1D (rank=1), and the output out must be 2D (rank=2).
- The type combination is fixed to FLOAT16→UINT8 or FLOAT→UINT8. Other dtype combinations are not supported.
- The attribute size must be a positive integer (size >= 1), and ceil(N/8) must be divisible by size.
- The first dimension size of output out must be equal to size.
- Both +0 and -0 are treated as non-negative (the flag is 1). NaN is not supported, and the behavior is undefined.

## Example

The following sample code is for reference only. For details about compilation and execution, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_sign_bits_pack.h"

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
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); aclFinalize(); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); aclrtResetDevice(deviceId);
              aclFinalize(); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); aclrtFree(*deviceAddr);
              *deviceAddr = nullptr; return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); aclrtFree(*deviceAddr);
              *deviceAddr = nullptr; return ACL_ERROR_FAILURE);
    return 0;
}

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
            // A failed wait does not establish completion; normal destruction is unsafe.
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

int main() {
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    void* workspaceAddr = nullptr;
    std::vector<uint8_t> resultData;
    int64_t outSize = 0;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    int64_t size = 2;
    std::vector<int64_t> selfShape = {16};
    std::vector<int64_t> outShape = {2, 1};
    void* selfDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    aclTensor* self = nullptr;
    aclTensor* out = nullptr;
    std::vector<float> selfHostData = {-1.0, 2.0, -3.0, 4.0, -5.0, 6.0, -7.0, 8.0,
                                       -9.0, 10.0, -11.0, 12.0, -13.0, 14.0, -15.0, 16.0};
    std::vector<uint8_t> outHostData = {0, 0};

    ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_UINT8, &out);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);

    ret = aclnnSignBitsPackGetWorkspaceSize(self, size, out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSignBitsPackGetWorkspaceSize failed. ERROR: %d\n", ret);
              goto cleanup);

    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); goto cleanup);
    }
    {
        PendingStreamGuard pendingStream(stream);
        pendingStream.MarkSubmitted();
        ret = aclnnSignBitsPack(workspaceAddr, workspaceSize, executor, stream);
        executor = nullptr;
        pendingStream.RecordApiStatus(ret);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSignBitsPack failed. ERROR: %d\n", ret); goto cleanup);

        ret = pendingStream.Synchronize();
    }

    outSize = GetShapeSize(outShape);
    resultData.assign(outSize, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(uint8_t), outDeviceAddr,
                      outSize * sizeof(uint8_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); goto cleanup);
    // Alternating negative/positive inputs produce two output bytes of 170 (0xAA).
    for (int64_t i = 0; i < outSize; i++) {
        LOG_PRINT("result[%ld] is: %u\n", i, (unsigned int)resultData[i]);
    }

cleanup:
    if (executor != nullptr) {
        auto executorRet = aclSetAclOpExecutorRepeatable(executor);
        if (executorRet == ACL_SUCCESS) {
            executorRet = aclDestroyAclOpExecutor(executor);
        }
        if (executorRet != ACL_SUCCESS) {
            LOG_PRINT("destroy executor failed. ERROR: %d\n", executorRet);
        }
    }
    if (self != nullptr) {
        aclDestroyTensor(self);
    }
    if (out != nullptr) {
        aclDestroyTensor(out);
    }
    if (selfDeviceAddr != nullptr) {
        aclrtFree(selfDeviceAddr);
    }
    if (outDeviceAddr != nullptr) {
        aclrtFree(outDeviceAddr);
    }
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    if (stream != nullptr) {
        aclrtDestroyStream(stream);
    }
    aclrtResetDevice(deviceId);
    aclFinalize();
    return ret;
}
```
