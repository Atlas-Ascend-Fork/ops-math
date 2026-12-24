# aclnnCalculateMatmulWeightSizeV2

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

接口通过输出参数`weightTensorSize`返回ND权重转换为NZ格式所需的元素个数，输入`tensorShape`保持不变。

与[aclnnCalculateMatmulWeightSize](./aclnnCalculateMatmulWeightSize.md)相比，本接口新增`dataType`参数，支持计算INT8权重的存储容量。对于FLOAT16、BFLOAT16和INT8权重，本接口均支持2～6维输入，且各维度大小必须大于0。

对于形状`tensorShape = [..., n, k]`，仅对齐最后两维。B为所有批次维度的乘积，无批次维度时B为1。Align(x, a)表示将x向上对齐到a的整数倍。FLOAT16和BFLOAT16的C为16，INT8的C为32。

$$
result = B \times \mathrm{Align}(n, 16) \times \mathrm{Align}(k, C)
$$

例如，FLOAT16或BFLOAT16权重的形状为`[510, 510]`时，对齐后为`[512, 512]`，`weightTensorSize`为262144。INT8权重的形状为`[510, 270]`时，对齐后为`[512, 288]`，`weightTensorSize`为147456。若形状为`[2, 510, 270]`，则结果为294912。

## 函数原型

```cpp
aclnnStatus aclnnCalculateMatmulWeightSizeV2(
    const aclIntArray *tensorShape,
    aclDataType        dataType,
    uint64_t          *weightTensorSize)
```

## 参数说明与返回值

- **参数说明：**

  <table style="table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 211px">
  <col style="width: 120px">
  <col style="width: 266px">
  <col style="width: 308px">
  <col style="width: 240px">
  <col style="width: 110px">
  <col style="width: 150px">
  <col style="width: 145px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度(shape)</th>
      <th>非连续Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>tensorShape（const aclIntArray *）</td>
      <td>输入</td>
      <td>ND格式的权重形状，最后两维分别为公式中的n和k。</td>
      <td>输入shape支持2-6维，即（batch、n、k），其中batch表示权重矩阵的批次大小，支持0-4维，n表示单个batch权重矩阵第1维的大小，k表示单个batch权重矩阵第2维的大小，不支持空Array。</td>
      <td>INT64</td>
      <td>-</td>
      <td>2-6</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dataType（aclDataType）</td>
      <td>输入</td>
      <td>权重矩阵（weight）的数据类型。</td>
      <td>-</td>
      <td>FLOAT16、BFLOAT16、INT8</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>weightTensorSize（uint64_t *）</td>
      <td>输出</td>
      <td>转换为NZ格式所占用的空间大小（单位为元素个数），公式中的result。</td>
      <td>-</td>
      <td>UINT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  aclnnCalculateMatmulWeightSizeV2完成入参校验，出现以下场景时报错：
  <table style="table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 291px">
  <col style="width: 135px">
  <col style="width: 724px">
  </colgroup>
  <thead>
    <tr>
      <th>返回值</th>
      <th>错误码</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>输入是空指针。</td>
    </tr>
    <tr>
      <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="3">161002</td>
      <td>tensorShape中存在非正维度或元素个数超过INT64范围。</td>
    </tr>
    <tr>
      <td>输入shape的维度不满足要求。</td>
    </tr>
    <tr>
      <td>输入的数据类型不满足要求。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_RUNTIME_ERROR</td>
      <td>361001</td>
      <td>产品型号不支持。</td>
    </tr>
  </tbody>
  </table>

## 约束说明

- 本接口支持2～6维权重。后续调用[aclnnTransMatmulWeight](./aclnnTransMatmulWeight.md)时，还需满足对应产品和数据类型的转换限制。

<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT系列产品</term>：例如，形状为`[2, 16, 16]`的FLOAT16权重可计算出512个元素的容量，但非空FLOAT16权重仅支持二维转换。
<!-- end id7 -->

- 确定性计算：
  - aclnnCalculateMatmulWeightSizeV2默认确定性实现。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

示例的INT8权重形状为`[32, 16]`。设备缓冲区按NZ格式分配1024字节，从主机仅拷贝原始权重的512字节。转换后每行只拷回前16列进行校验，跳过补齐区域。

```cpp
#include <cinttypes>
#include <limits>
#include <cstdio>
#include <memory>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_trans_matmul_weight.h"

#define CHECK(call) do {                                              \
    const auto macroCheckStatus = (call);                             \
    if (macroCheckStatus != ACL_SUCCESS) {                            \
        std::printf("%s failed: %d\n", #call, macroCheckStatus);      \
        return macroCheckStatus;                                      \
    }                                                                 \
} while (0)

using DevicePtr = std::unique_ptr<void, decltype(&aclrtFree)>;
using ArrayPtr = std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)>;
using TensorPtr = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;

int Run(aclrtStream stream)
{
    constexpr int64_t rows = 32;
    constexpr int64_t cols = 16;
    constexpr int64_t blockWidth = 32;
    const std::vector<int64_t> shape = {rows, cols};
    const int64_t strides[] = {cols, 1};
    ArrayPtr shapeArray(aclCreateIntArray(shape.data(), shape.size()), aclDestroyIntArray);
    if (!shapeArray) {
        return ACL_ERROR_BAD_ALLOC;
    }
    uint64_t capacityElements = 0;
    CHECK(aclnnCalculateMatmulWeightSizeV2(shapeArray.get(), ACL_INT8, &capacityElements));
    if (capacityElements != rows * blockWidth) {
        std::printf("Unexpected NZ capacity: %" PRIu64 " elements\n", capacityElements);
        return ACL_ERROR_INVALID_PARAM;
    }

    // 使用非恒定数据，使未转换的ND布局无法通过NZ校验。
    constexpr int dataModulus = std::numeric_limits<int8_t>::max();
    std::vector<int8_t> hostWeight(rows * cols);
    for (size_t i = 0; i < hostWeight.size(); ++i) {
        hostWeight[i] = static_cast<int8_t>(i % dataModulus);
    }
    const uint64_t capacityBytes = capacityElements * sizeof(int8_t);
    void* addr = nullptr;
    CHECK(aclrtMalloc(&addr, capacityBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    DevicePtr weightData(addr, aclrtFree);
    CHECK(aclrtMemcpy(weightData.get(), capacityBytes, hostWeight.data(),
                      hostWeight.size() * sizeof(int8_t), ACL_MEMCPY_HOST_TO_DEVICE));

    const std::vector<int64_t> storageShape = {static_cast<int64_t>(capacityElements)};
    TensorPtr weight(aclCreateTensor(shape.data(), shape.size(), ACL_INT8, strides, 0, ACL_FORMAT_ND,
                                     storageShape.data(), storageShape.size(), weightData.get()), aclDestroyTensor);
    if (!weight) {
        return ACL_ERROR_BAD_ALLOC;
    }
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    CHECK(aclnnTransMatmulWeightGetWorkspaceSize(weight.get(), &workspaceSize, &executor));
    DevicePtr workspace(nullptr, aclrtFree);
    if (workspaceSize > 0) {
        void* workspaceAddr = nullptr;
        auto ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            // 尚未调用第二段接口，需手动释放执行器。
            aclDestroyAclOpExecutor(executor);
            return ret;
        }
        workspace.reset(workspaceAddr);
    }
    // 本例未启用执行器复用，框架在第二段调用时自动释放执行器。
    CHECK(aclnnTransMatmulWeight(workspace.get(), workspaceSize, executor, stream));
    CHECK(aclrtSynchronizeStream(stream));

    // 本例仅有一个NZ列块，每行跨32个元素，只拷回前16个有效元素。
    const auto* nz = static_cast<const int8_t*>(weightData.get());
    int8_t rowData[cols] = {};
    for (int64_t row = 0; row < rows; ++row) {
        CHECK(aclrtMemcpy(rowData, sizeof(rowData), nz + row * blockWidth,
                          sizeof(rowData), ACL_MEMCPY_DEVICE_TO_HOST));
        for (int64_t col = 0; col < cols; ++col) {
            const auto expected = hostWeight[row * cols + col];
            if (rowData[col] != expected) {
                std::printf("Mismatch at (%" PRId64 ", %" PRId64 "): got %d, expected %d\n",
                            row, col, rowData[col], expected);
                return ACL_ERROR_INVALID_PARAM;
            }
        }
    }
    std::printf("capacity: %" PRIu64 " bytes\nPASS\n", capacityBytes);
    return ACL_SUCCESS;
}

int main()
{
    const int32_t deviceId = 0;
    CHECK(aclInit(nullptr));
    auto ret = aclrtSetDevice(deviceId);
    if (ret == ACL_SUCCESS) {
        aclrtStream stream = nullptr;
        ret = aclrtCreateStream(&stream);
        if (ret == ACL_SUCCESS) {
            std::unique_ptr<void, decltype(&aclrtDestroyStream)> streamGuard(stream, aclrtDestroyStream);
            ret = Run(stream);
        }
        aclrtResetDevice(deviceId);
    }
    aclFinalize();
    return ret;
}
```
