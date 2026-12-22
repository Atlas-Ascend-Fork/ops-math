# aclnnTransformBiasRescaleQkv

## 产品支持情况

<!-- npu="960" id7 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id7 -->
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
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：
  TransformBiasRescaleQkv算子是一个用于处理多头注意力机制中查询（Query）、键（Key）、值（Value）向量的接口。它用于调整这些向量的偏置（Bias）和缩放（Rescale）因子，以优化注意力计算过程。

- 计算公式：
  逐个元素计算过程见公式：

  $$

  q_o=(q_i+q_{bias})/\sqrt{dim\_per\_head}\\

  $$

  $$

  k_o=k_i+k_{bias}\\

  $$

  $$

    v_o=v_i+v_{bias}

  $$

  公式中：

  - dim_per_head为每个注意力头的维度。
  - q<sub>o</sub>、k<sub>o</sub>、v<sub>o</sub>分别为查询（Query）、键（Key）、值（Value）向量的输出元素。
  - q<sub>i</sub>、k<sub>i</sub>、v<sub>i</sub>分别为查询（Query）、键（Key）、值（Value）向量的输入元素。
  - q<sub>bias</sub>、k<sub>bias</sub>、v<sub>bias</sub>分别为查询（Query）、键（Key）、值（Value）向量的偏置元素。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnTransformBiasRescaleQkvGetWorkspaceSize”接口获取入参并根据计算流程计算所需workspace大小，再调用“aclnnTransformBiasRescaleQkv”接口执行计算。

```cpp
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

```cpp
aclnnStatus aclnnTransformBiasRescaleQkv(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnTransformBiasRescaleQkvGetWorkspaceSize

- **参数说明：**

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
      <td>qkv（aclTensor*）</td>
      <td>输入</td>
      <td>输入的张量，公式中的q<sub>i</sub>、k<sub>i</sub>、v<sub>i</sub>。</td>
      <td>shape为{B,T,3 * num_heads * dim_per_head}三维张量。B为批量大小，T为序列长度，numHeads为注意力头数，dim_per_head为每个注意力头的维度。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>qkvBias（aclTensor*）</td>
      <td>输入</td>
      <td>输入的张量，公式中的q<sub>bias</sub>、k<sub>bias</sub>、v<sub>bias</sub>。</td>
      <td><ul><li>shape为{3 * num_heads * dim_per_head}一维张量。</li><li>不支持空Tensor。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>numHeads（int64_t）</td>
      <td>输入</td>
      <td>输入的头数。</td>
      <td>取值大于0，即qkv和qkvBias的shape中的num_heads。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
     <tr>
      <td>qOut（aclTensor*）</td>
      <td>输出</td>
      <td>输出张量，公式中的q<sub>o</sub>。</td>
      <td>shape为{B,num_heads,T,dim_per_head}四维张量。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>4</td>
      <td>×</td>
    </tr>
    <tr>
      <td>kOut（aclTensor*）</td>
      <td>输出</td>
      <td>输出张量，公式中的k<sub>o</sub>。</td>
      <td>shape为{B,num_heads,T,dim_per_head}四维张量。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>4</td>
      <td>×</td>
    </tr>
    <tr>
      <td>vOut（aclTensor*）</td>
      <td>输出</td>
      <td>输出张量，公式中的v<sub>o</sub>。</td>
      <td>shape为{B,num_heads,T,dim_per_head}四维张量。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>4</td>
      <td>×</td>
    </tr>
      <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口会完成入参校验，出现以下场景时报错：

  <table style="table-layout: fixed; width: 1145px"><colgroup>
  <col style="width: 295px">
  <col style="width: 134px">
  <col style="width: 716px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>传入的输入和输出是空指针。</td>
    </tr>
    <tr>
      <td rowspan="2">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="2">161002</td>
      <td>qkv和qkvBias的数据类型和数据格式不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>qkv和qkvBias的数据类型不一致。</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_INNER_TILING_ERROR</td>
      <td rowspan="5">561002</td>
      <td>qkv和qkvBias的shape不满足参数说明的要求（如qkv的维度不为3、qkvBias的维度不为1）。</td>
    </tr>
    <tr>
      <td>numHeads小于或等于0。</td>
    </tr>
    <tr>
      <td>qkv最后一维的大小不能被3整除。</td>
    </tr>
    <tr>
      <td>qkv最后一维的大小除以3之后不能被numHeads整除。</td>
    </tr>
    <tr>
      <td>qkvBias的元素个数不等于3 * numHeads * dim_per_head。</td>
    </tr>
  </tbody></table>

## aclnnTransformBiasRescaleQkv

- **参数说明：**

  <table style="table-layout: fixed; width: 1149px"><colgroup>
  <col style="width: 167px">
  <col style="width: 134px">
  <col style="width: 848px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnTransformBiasRescaleQkvGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody>
  </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性计算：
  - aclnnTransformBiasRescaleQkv默认确定性实现。

- 输入qkv、qkvBias和输出qOut、kOut、vOut的数据类型需要保持一致。
- 输入值为NaN，输出也为NaN。
- 输入值为Inf，输出也为Inf。
- 输入值为-Inf，输出也为-Inf。
- qkv的shape需为三维{B, T, 3 \* numHeads \* dim_per_head}，即最后一维的大小能被3整除，且除以3之后能被numHeads整除；qkvBias的shape需为一维{3 \* numHeads \* dim_per_head}。
- numHeads取值需大于0。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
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
    // 1. （固定写法）device/stream初始化，参考acl API手册
    // 根据自己的实际device填写deviceId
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

    // 2. 构造输入与输出，需要根据API的接口自定义构造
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
    // 创建input aclTensor
    ret = CreateAclTensor(qkvHostData, qkvShape, aclDataType::ACL_FLOAT, qkvDeviceAddr, qkv);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // qkvBias
    std::vector<int64_t> qkvBiasShape = {3 * n * d};
    std::vector<float> qkvBiasHostData(3 * n * d, 0.5);

    DeviceMemPtr qkvBiasDeviceAddr(nullptr, &aclrtFree);
    TensorPtr qkvBias(nullptr, &aclDestroyTensor);
    // 创建input aclTensor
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

    // 创建out aclTensor
    ret = CreateAclTensor(outHostData, outShape, aclDataType::ACL_FLOAT, outQDeviceAddr, outQ);
    ret = CreateAclTensor(outHostData, outShape, aclDataType::ACL_FLOAT, outKDeviceAddr, outK);
    ret = CreateAclTensor(outHostData, outShape, aclDataType::ACL_FLOAT, outVDeviceAddr, outV);

    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用CANN算子库API，需要修改为具体的Api名称
    uint64_t workspaceSize = 16 * 1024 * 1024;
    aclOpExecutor* executor;

    // LOG_PRINT("qkv input=====");
    // PrintInResult(qkvShape, &qkvDeviceAddr);

    // LOG_PRINT("qkvBias input=====");
    // PrintInResult(qkvBiasShape, &qkvBiasDeviceAddr);

    // 调用aclnnTransformBiasRescaleQkv第一段接口
    ret = aclnnTransformBiasRescaleQkvGetWorkspaceSize(qkv.get(), qkvBias.get(), n, outQ.get(), outK.get(), outV.get(),
                                                       &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTransformBiasRescaleQkvGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    // 根据第一段接口计算出的workspaceSize申请device内存
    DeviceMemPtr workspaceAddr(nullptr, &aclrtFree);
    if (workspaceSize > static_cast<uint64_t>(0)) {
        void* rawWorkspaceAddr = nullptr;
        ret = aclrtMalloc(&rawWorkspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddr.reset(rawWorkspaceAddr);
    }

    // 调用aclnnTransformBiasRescaleQkv第二段接口
    ret = aclnnTransformBiasRescaleQkv(workspaceAddr.get(), workspaceSize, executor, stream.get());
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTransformBiasRescaleQkv failed. ERROR: %d\n", ret); return ret);

    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream.get());
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 获取输出的值，将device侧内存上的结果复制至host侧，需要根据具体API的接口定义修改
    LOG_PRINT("q output=====");
    PrintOutResult(outShape, outQDeviceAddr);

    LOG_PRINT("k output=====");
    PrintOutResult(outShape, outKDeviceAddr);

    LOG_PRINT("v output=====");
    PrintOutResult(outShape, outVDeviceAddr);

    return 0;
}
```
