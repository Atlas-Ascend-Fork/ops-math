# aclnnSetPytorchRandom

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-16T14:10:15.144Z pushedAt=2026-12-17T06:38:04.448Z nl=2 -->

## Applicable Products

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

- Description: Sets the random number precision benchmarking mode for upper-layer frameworks such as PyTorch Ascend to call.
- Mode description:
  - 0: compatibility mode (default).
  - 1: benchmark PyTorch (aligned with H20).

## Prototype

```cpp
aclnnStatus aclnnSetPytorchRandom(int32_t pytorchRandom)
```

## Parameters

<div style="overflow-x: auto;">
  <table style="table-layout: fixed; width: 800px"><colgroup>
   <col style="width: 150px">
   <col style="width: 120px">
   <col style="width: 300px">
   <col style="width: 130px">
   </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Data Type</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>pytorchRandom</td>
      <td>Input</td>
      <td>Precision benchmarking mode. The value is 0 or 1. 0 indicates compatibility mode, and 1 indicates the PyTorch benchmarking mode.</td>
      <td>INT32</td>
    </tr>
  </tbody>
  </table>
</div>

## Return Value

- aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).
- Success: returns `ACLNN_SUCCESS`.
- Failure: returns the corresponding error code.
  - `ACLNN_ERR_PARAM_INVALID`: the platform does not support the API, or the `pytorchRandom` parameter is not 0 or 1.

## Constraints

- Deterministic computation:
  - aclnnSetPytorchRandom defaults to a deterministic implementation.
- This API is a global configuration API. After it is set, it takes effect on all random number operators in the current process.
- The default mode is 0 (compatibility mode). To benchmark PyTorch precision, explicitly call this API to set the mode to 1.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
#include "aclnn/aclnn_base.h"
#include "aclnn_set_pytorch_random.h"
#include <iostream>

int main() {
    // 1. Initialize the device. For details, see the ACL API manual.
    int32_t deviceId = 0;
    auto ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclInit failed, ret = " << ret << std::endl;
        return ret;
    }
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclrtSetDevice failed, ret = " << ret << std::endl;
        aclFinalize();
        return ret;
    }

    // 2. Call aclnnSetPytorchRandom to set the PyTorch benchmarking mode.
    ret = aclnnSetPytorchRandom(1);
    if (ret != ACLNN_SUCCESS) {
        std::cout << "aclnnSetPytorchRandom failed, ret = " << ret << std::endl;
        aclrtResetDevice(deviceId);
        aclFinalize();
        return ret;
    }
    std::cout << "aclnnSetPytorchRandom succeeded, pytorch random mode set to 1." << std::endl;

    // 3. Release resources.
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```
