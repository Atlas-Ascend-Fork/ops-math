# aclnnSelectTopK

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:48:37.666Z pushedAt=2026-11-25T07:56:49.877Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Not supported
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

- Description: Selects the largest or smallest k elements within a given range per row along a specified dimension. It supports outputting values only, indices only, or both simultaneously.
- Extended capabilities: Supports per-row ranges, index offset, INT32/INT64 indices, and tail filling. k can be greater than the sort axis or range length. Input and output support non-contiguous tensors.
- Computation rules:

  Let the input number of dimensions be rank, the normalized sort axis be d, and the axis length be N. After removing dimension d, the remaining dimensions are expanded into rows rows in their original order. The number of valid elements in row r is:

  $$
  valid_r = \min(k, \max(e_r - b_r, 0))
  $$

  Here, $b_r$ and $e_r$ are the start and end positions specified by beginOptional and endOptional, defaulting to 0 and N respectively, and truncated to [0, N]. Each row selects elements from the left-closed right-open range $[b_r, e_r)$, writes the results into the first $valid_r$ entries, and fills the remaining positions with valueFill and indexFill.

  A valid index is the original sort axis coordinate plus indicesOffset. Fill indices use indexFill directly without adding the offset. The output shape is the shape of self with dimension d replaced with k.

- Example:

  Input `self = [9, 2, 7, 1, 5]`, `beginOptional=1`, `endOptional=4`, `k=4`, `largest=true`, `order=ACLNN_SELECT_TOP_K_ORDER_VALUE`, `indicesOffset=10`, `valueFill=-99`, `indexFill=-1`:

  - values: `[7, 2, 1, -99]`
  - indices: `[12, 11, 13, -1]`

## Prototype

This operator uses the [two-phase API](../../../docs/en/context/two_phase_api.md). First call `aclnnSelectTopKGetWorkspaceSize` to obtain the workspace size required for computation and the executor containing the operator computation flow. Then call `aclnnSelectTopK` to perform the computation.

```cpp
aclnnStatus aclnnSelectTopKGetWorkspaceSize(
    const aclTensor* self,
    int64_t k,
    int64_t dim,
    bool largest,
    aclDataType indicesType,
    int64_t order,
    int64_t indicesOffset,
    int64_t outputMode,
    const aclTensor* beginOptional,
    const aclTensor* endOptional,
    const aclScalar* valueFill,
    int64_t indexFill,
    aclTensor* valuesOutOptional,
    aclTensor* indicesOutOptional,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);
```

```cpp
aclnnStatus aclnnSelectTopK(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

### Enumerations

| Enumeration                          | Value | Meaning                                              |
| ------------------------------------- | -- | ------------------------------------------------- |
| `ACLNN_SELECT_TOP_K_ORDER_NONE`     | 0  | No sorting. The order of valid results is not guaranteed.                        |
| `ACLNN_SELECT_TOP_K_ORDER_VALUE`    | 1  | Valid results sorted by value: descending when `largest=true`, ascending otherwise. |
| `ACLNN_SELECT_TOP_K_ORDER_INDEX`    | 2  | Reserved value for sorting by index. Passing it currently reports an error.                |
| `ACLNN_SELECT_TOP_K_OUTPUT_VALUES`  | 0  | Output values only.                                          |
| `ACLNN_SELECT_TOP_K_OUTPUT_INDICES` | 1  | Output indices only.                                        |
| `ACLNN_SELECT_TOP_K_OUTPUT_BOTH`    | 2  | Output both values and indices.                                  |

## aclnnSelectTopKGetWorkspaceSize

- **Parameters**

  <table style="table-layout: fixed; width: 1500px"><colgroup>
  <col style="width: 220px">
  <col style="width: 100px">
  <col style="width: 240px">
  <col style="width: 440px">
  <col style="width: 170px">
  <col style="width: 130px">
  <col style="width: 100px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th><th>Input/Output</th><th>Description</th><th>Instruction</th>
      <th>Data Type</th><th>Data Format</th><th>Dimension (shape)</th><th>Non-contiguous Tensor</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>self (const aclTensor*)</td><td>Input</td><td>Input tensor.</td>
      <td><ul><li>Must not be nullptr. Empty tensors are supported.</li><li>The sort axis length N must not exceed INT32_MAX.</li></ul></td>
      <td>FLOAT, FLOAT16, BFLOAT16</td><td>ND and other public formats</td><td>1-8</td><td>√</td>
    </tr>
    <tr>
      <td>k (int64_t)</td><td>Input</td><td>Number of elements output per row.</td>
      <td>Range is [0, INT32_MAX]. It may be greater than N or the range length, with the insufficient part filled. When k=0, the output is empty.</td>
      <td>-</td><td>-</td><td>-</td><td>-</td>
    </tr>
    <tr>
      <td>dim (int64_t)</td><td>Input</td><td>Sort dimension.</td>
      <td>Range is [-rank, rank-1]. Negative values are normalized by adding rank.</td>
      <td>-</td><td>-</td><td>-</td><td>-</td>
    </tr>
    <tr>
      <td>largest (bool)</td><td>Input</td><td>true takes the maximum values, false takes the minimum values.</td>
      <td>-</td><td>-</td><td>-</td><td>-</td><td>-</td>
    </tr>
    <tr>
      <td>indicesType (aclDataType)</td><td>Input</td><td>Data type of the output indices.</td>
      <td>Only ACL_INT32 or ACL_INT64 is accepted. A valid type must also be passed when outputting values only.</td>
      <td>-</td><td>-</td><td>-</td><td>-</td>
    </tr>
    <tr>
      <td>order (int64_t)</td><td>Input</td><td>Arrangement of valid results.</td>
      <td>Supports ACLNN_SELECT_TOP_K_ORDER_VALUE and ACLNN_SELECT_TOP_K_ORDER_NONE. See the enumeration description. When order=0, the output is not guaranteed to be ordered or unordered.</td>
      <td>-</td><td>-</td><td>-</td><td>-</td>
    </tr>
    <tr>
      <td>indicesOffset (int64_t)</td><td>Input</td><td>Scalar offset of the valid original axis index.</td>
      <td>The complete original axis index range after the offset must be representable by indicesType. It is not added to indexFill.</td>
      <td>-</td><td>-</td><td>-</td><td>-</td>
    </tr>
    <tr>
      <td>outputMode (int64_t)</td><td>Input</td><td>Selects outputting values, indices, or both.</td>
      <td>See the enumeration description for values. The output pointer of a disabled output must be nullptr.</td>
      <td>-</td><td>-</td><td>-</td><td>-</td>
    </tr>
    <tr>
      <td>beginOptional (const aclTensor*)</td><td>Input</td><td>Start of each row range, including this position.</td>
      <td><ul><li>Can be nullptr, indicating it starts from 0.</li><li>The number of elements is rows or 1. A single element is broadcast to all rows.</li><li>Endpoints are truncated to [0, N].</li></ul></td>
      <td>INT32</td><td>ND and other public formats</td><td>Number of elements is rows or 1</td><td>√</td>
    </tr>
    <tr>
      <td>endOptional (const aclTensor*)</td><td>Input</td><td>End of each row range, excluding this position.</td>
      <td><ul><li>Can be nullptr, indicating it ends at N.</li><li>Other requirements are the same as beginOptional.</li><li>After truncation, endOptional≤beginOptional indicates an empty range.</li></ul></td>
      <td>INT32</td><td>ND and other public formats</td><td>Number of elements is rows or 1</td><td>√</td>
    </tr>
    <tr>
      <td>valueFill (const aclScalar*)</td><td>Input</td><td>Scalar for filling tail values.</td>
      <td>nullptr indicates filling with 0. When non-null, it must be convertible to ACL_FLOAT. It is first converted to float, then to the self type. The conversion follows the standard conversion rules from FLOAT to the self data type without additional saturation: finite values outside the representable range of self are converted to ±Inf, and NaN remains NaN.</td>
      <td>Scalar type convertible to FLOAT</td><td>-</td><td>-</td><td>-</td>
    </tr>
    <tr>
      <td>indexFill (int64_t)</td><td>Input</td><td>Fill value for tail indices.</td>
      <td>Must be representable by indicesType. It is written as-is without adding indicesOffset.</td>
      <td>-</td><td>-</td><td>-</td><td>-</td>
    </tr>
    <tr>
      <td>valuesOutOptional (aclTensor*)</td><td>Output</td><td>TopK values.</td>
      <td><ul><li>Pre-allocated by the caller. The shape is the shape of self with dimension dim replaced with k.</li><li>Must not be nullptr when outputting values. Must be nullptr when outputting indices only.</li></ul></td>
      <td>Consistent with self</td><td>ND and other public formats</td><td>Consistent dimensions with self</td><td>√</td>
    </tr>
    <tr>
      <td>indicesOutOptional (aclTensor*)</td><td>Output</td><td>TopK indices.</td>
      <td><ul><li>Pre-allocated by the caller. The shape is the same as the value output.</li><li>Must not be nullptr when outputting indices. Must be nullptr when outputting values only.</li></ul></td>
      <td>Specified by indicesType</td><td>ND and other public formats</td><td>Consistent dimensions with self</td><td>√</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td><td>Output</td><td>Returns the workspace size required on the Device side. The unit is byte.</td>
      <td>Must not be nullptr.</td><td>-</td><td>-</td><td>-</td><td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td><td>Output</td><td>Returns the executor containing the complete computation flow.</td>
      <td>Must not be nullptr. Used for the second-phase API.</td><td>-</td><td>-</td><td>-</td><td>-</td>
    </tr>
  </tbody></table>

  Public formats include ND, NC, NCL, NCHW, and other ordinary stride formats. Private storage formats are not supported. Range tensors correspond row by row in the original order of all dimensions except dim. The shape does not need to match the row shape. Negative endpoints are truncated to 0 and are not interpreted as negative subscripts.
- **Return Value**

  aclnnStatus: Returns `ACLNN_SUCCESS` on success. For other status codes, see [aclnn return code](../../../docs/en/context/aclnn_return_code.md). The main exceptions are as follows:

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px"><col style="width: 150px"><col style="width: 550px">
  </colgroup>
  <thead>
    <tr><th>Return Value</th><th>Error Code</th><th>Description</th></tr>
  </thead>
  <tbody>
    <tr><td>ACLNN_ERR_PARAM_NULLPTR</td><td>161001</td><td>self, workspaceSize, or executor is a null pointer.</td></tr>
    <tr><td>ACLNN_ERR_PARAM_INVALID</td><td>161002</td><td>The parameter range, data type, shape, format, output pointer combination, or product architecture does not meet the requirements, including an enabled output being null or a disabled output being non-null.</td></tr>
    <tr><td>ACLNN_ERR_INNER_NULLPTR</td><td>561103</td><td>The supporting ops-math implementation is missing, or building the internal tensor or operator fails.</td></tr>
  </tbody></table>

  When executor creation or framework resource allocation fails, other framework error codes may also be returned.

## aclnnSelectTopK

- **Parameters**

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 220px"><col style="width: 100px"><col style="width: 680px">
  </colgroup>
  <thead>
    <tr><th>Parameter</th><th>Input/Output</th><th>Description</th></tr>
  </thead>
  <tbody>
    <tr><td>workspace (void*)</td><td>Input</td><td>Device-side memory allocated according to the query result of the first-phase API. When the size is 0, it can be nullptr. It must remain valid until the stream execution completes.</td></tr>
    <tr><td>workspaceSize (uint64_t)</td><td>Input</td><td>Workspace size returned by the first-phase API. The unit is byte.</td></tr>
    <tr><td>executor (aclOpExecutor*)</td><td>Input</td><td>Executor returned by the first-phase API, containing the current input, output, and computation flow.</td></tr>
    <tr><td>stream (aclrtStream)</td><td>Input</td><td>Stream for performing the computation. Wait for the stream execution to complete before reading the output or releasing related memory.</td></tr>
  </tbody></table>
- **Return Value**

  aclnnStatus: Returns `ACLNN_SUCCESS` on success. For other status codes, see [aclnn return code](../../../docs/en/context/aclnn_return_code.md). The API executes asynchronously. The device computation result also requires checking the stream synchronization status.

## Constraints

- Deterministic computation:
  - aclnnSelectTopK defaults to a deterministic implementation.
- `ORDER_VALUE` only guarantees that valid results are sorted by value. The filled part does not participate in sorting. `ORDER_NONE` does not guarantee order. Stable sorting is not guaranteed for equal values. When outputting both values and indices, the two correspond item by item.
- indicesOffset must satisfy `type_min ≤ indicesOffset ≤ type_max - max(N-1, 0)`, and indexFill must be within the same type range, where type_min and type_max are the value boundaries of indicesType. These two parameters are also checked when outputting values only. indexFill can be identical to a valid index, so its value cannot be used to determine the number of valid entries.
- The product of dimensions must not overflow INT64. Both `rows×N` and `rows×k` must not exceed `INT64_MAX/sizeof(int64_t)`.
- When `rows=0` or `k=0`, an empty executor with workspaceSize 0 is returned after the parameter and product checks pass.
- When `N=0, rows>0, k>0`, filling is still performed. All outputs use valueFill and indexFill.
- Sorting by index is not supported. Semantics for aborting on NaN or outputting sentinel values per row are not provided.

## RadixTopK Call Path

Within the currently supported axis length range `N≤INT32_MAX`, full-axis (both beginOptional and endOptional null), values-and-indices output, `indicesOffset=0`, and `0<k≤N` FP16/BF16 requests adopt the following gating:

- `8≤k`
- When `12000000≤N<100000000`, `N>100*k` is required; when `N≥100000000`, `N>50*k` is required.

Here `k` is the API parameter value, and `100*k` means 100 multiplied by `k`: for example, when N=12000000 and k=200000, `100*k` is 20000000, which is greater than N, so the gating is not satisfied. The gating affects only the implementation path and performance, and does not change the selection of valid values and indices; however, when this branch is hit, NaN output is normalized to 0x7fff, so the bit pattern may differ from that of the SelectTopK path. Range, offset, single-output, fill-required, and gating-unsatisfied requests continue through SelectTopK.

### After Gating: RadixTopK and SortWithIndex

```mermaid
flowchart LR
    X[Input] --> P[Contiguous / non-last axis swap sort axis with last axis]
    P --> T[l0op::Topk:sorted corresponding order]
    T --> R[supporting math gating selects RadixTopK]
    R --> D{order=1?}
    D -->|Yes| S[SortWithIndex: sort values and original axis indices simultaneously]
    S --> U[non-last axis reverse Transpose / index Cast as needed / ViewCopy]
    D -->|No: use values and indices directly| U
```

This branch maintains the original number of dimensions of the input. It does not perform additional Reshape, nor does it read values back from the original input. When sorting by value, it calls `SortWithIndex(values, indices, lastDim, largest, true)`, rearranging both values and original axis indices. Only order=1 performs this sorting. order=0 uses the Radix values and original axis indices directly, without guaranteeing output order. The index selection for equal values is not guaranteed to be stable. INT64 intermediate indices are passed through directly. Within the current API axis length limit, INT32 intermediate indices are actually used.

This path requires the supporting Topk/RadixTopK implementation to support the above K≥8 gating. The ordered branch also requires SortWithIndex to support synchronous sorting of FP16/BF16 values and original axis indices on A2/A3. NaN output follows the normalized behavior of aclnnTopk (0x7fff for FP16/BF16), without preserving its original payload and sign. Non-NaN values and the SelectTopK path that does not hit this branch maintain the original value bit pattern. All preparation, selection, SortWithIndex, Cast, and output restoration are counted in the complete L2 cost.

## Examples

The following sample code is for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <cstdio>
#include <memory>
#include <type_traits>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_select_top_k.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)              \
    do {                                     \
        std::printf(message, ##__VA_ARGS__); \
    } while (0)

using DeviceMemPtr = std::unique_ptr<void, decltype(&aclrtFree)>;
using TensorPtr = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // Fixed code for resource initialization
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

// Device memory and tensors are managed by smart pointers, so any error return releases them automatically.
template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, aclDataType dataType,
                    DeviceMemPtr& deviceAddr, TensorPtr& tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // Allocate device memory and copy host data to the device
    void* address = nullptr;
    auto ret = aclrtMalloc(&address, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    deviceAddr.reset(address);
    ret = aclrtMemcpy(deviceAddr.get(), size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // Calculate the strides of a contiguous tensor
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    tensor.reset(aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                                 shape.data(), shape.size(), deviceAddr.get()));
    CHECK_RET(tensor.get() != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return ACL_ERROR_FAILURE);
    return 0;
}

int main()
{
    // 1. (Fixed code) Initialize the device and stream. For details, see the ACL API reference
    int32_t deviceId = 0;
    aclrtStream rawStream = nullptr;
    auto ret = Init(deviceId, &rawStream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // The stream and the ACL runtime are guarded: on return, the stream is destroyed, the device is reset,
    // and aclFinalize is called in reverse order
    std::shared_ptr<void> aclGuard(nullptr, [&](void*) {
        aclrtResetDevice(deviceId);
        aclFinalize();
    });
    std::unique_ptr<std::remove_pointer<aclrtStream>::type, decltype(&aclrtDestroyStream)> stream(rawStream,
                                                                                                 &aclrtDestroyStream);

    // 2. Construct inputs and outputs
    std::vector<int64_t> selfShape = {2, 5};
    std::vector<int64_t> outShape = {2, 3};
    std::vector<float> selfHostData = {4, 1, 7, 2, 5, 0, 8, 3, 6, 9};
    std::vector<float> valuesHostData(6, 0.0f);
    std::vector<int64_t> indicesHostData(6, 0);

    // Device memory is declared before the tensors so that tensors are destroyed before their memory is freed
    DeviceMemPtr selfDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr valuesDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr indicesDeviceAddr(nullptr, &aclrtFree);
    TensorPtr self(nullptr, &aclDestroyTensor);
    TensorPtr values(nullptr, &aclDestroyTensor);
    TensorPtr indices(nullptr, &aclDestroyTensor);
    ret = CreateAclTensor(selfHostData, selfShape, aclDataType::ACL_FLOAT, selfDeviceAddr, self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(valuesHostData, outShape, aclDataType::ACL_FLOAT, valuesDeviceAddr, values);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(indicesHostData, outShape, aclDataType::ACL_INT64, indicesDeviceAddr, indices);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. Two-phase call: k=3, take the largest values along the last axis, and output both values and indices
    constexpr int64_t K = 3;
    constexpr int64_t DIM = -1;
    constexpr int64_t INDICES_OFFSET = 0;
    constexpr int64_t INDEX_FILL = -1;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnSelectTopKGetWorkspaceSize(self.get(), K, DIM, true, aclDataType::ACL_INT64,
                                          ACLNN_SELECT_TOP_K_ORDER_VALUE, INDICES_OFFSET,
                                          ACLNN_SELECT_TOP_K_OUTPUT_BOTH, nullptr, nullptr, nullptr, INDEX_FILL,
                                          values.get(), indices.get(), &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnSelectTopKGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    DeviceMemPtr workspaceAddr(nullptr, &aclrtFree);
    if (workspaceSize > 0) {
        void* address = nullptr;
        ret = aclrtMalloc(&address, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddr.reset(address);
    }
    ret = aclnnSelectTopK(workspaceAddr.get(), workspaceSize, executor, stream.get());
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSelectTopK failed. ERROR: %d\n", ret); return ret);

    // 4. (Fixed code) Synchronize and wait for the task to complete
    ret = aclrtSynchronizeStream(stream.get());
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. Obtain the output and copy the device results to the host
    auto size = GetShapeSize(outShape);
    std::vector<float> valuesResult(size, 0.0f);
    std::vector<int64_t> indicesResult(size, 0);
    ret = aclrtMemcpy(valuesResult.data(), valuesResult.size() * sizeof(float), valuesDeviceAddr.get(),
                      size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy values to host failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(indicesResult.data(), indicesResult.size() * sizeof(int64_t), indicesDeviceAddr.get(),
                      size * sizeof(int64_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy indices to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("values[%ld] is: %f, indices[%ld] is: %ld\n", i, valuesResult[i], i, indicesResult[i]);
    }

    // 6. No explicit release is needed: the workspace, aclTensor objects, device memory, stream, and the ACL
    // runtime are released automatically in reverse order by smart pointers on return
    return 0;
}
```

When the input is `self = [[4,1,7,2,5],[0,8,3,6,9]]`, the output values are `[[7,5,4],[9,8,6]]`, and the indices are `[[2,4,0],[4,1,3]]`.
