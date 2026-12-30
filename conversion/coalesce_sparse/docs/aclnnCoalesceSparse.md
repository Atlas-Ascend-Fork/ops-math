# aclnnCoalesceSparse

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

- 接口功能：将稀疏张量中映射到同一输出组号的坐标和值进行合并。输入由组数U、映射关系`uniqueIndices`、坐标`indices`和值`values`组成；输出合并后的坐标`newIndicesOut`以及按组累加得到的值`newValuesOut`。
- 计算公式：

  设原始条目数为n，坐标维度数为m，`tail`为`values`除第0维外的其余维度。对于输出组号$g\in[0,U)$：

  $$
  \text{newValuesOut}[g] = \sum_{i:\, \text{uniqueIndices}[i]=g} \text{values}[i]
  $$

  $$
  \text{newIndicesOut}[g] = \text{indices}[i], \quad i \text{为映射到组}g\text{的任一条目}
  $$

  同一组的条目对应相同的坐标；`values`在输出张量中累加，调用前需将`newValuesOut`对应Device内存置为全零。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用`aclnnCoalesceSparseGetWorkspaceSize`接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用`aclnnCoalesceSparse`接口执行计算。

```cpp
aclnnStatus aclnnCoalesceSparseGetWorkspaceSize(
  const aclTensor*  uniqueLen,
  const aclTensor*  uniqueIndices,
  const aclTensor*  indices,
  const aclTensor*  values,
  const aclTensor*  newIndicesOut,
  const aclTensor*  newValuesOut,
  uint64_t*         workspaceSize,
  aclOpExecutor**   executor)
```

```cpp
aclnnStatus aclnnCoalesceSparse(
  void*          workspace,
  uint64_t       workspaceSize,
  aclOpExecutor* executor,
  aclrtStream    stream)
```

## aclnnCoalesceSparseGetWorkspaceSize

- **参数说明**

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
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度(shape)</th>
      <th>非连续Tensor</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>uniqueLen（const aclTensor*）</td>
      <td>输入</td>
      <td>表示合并后的组数U的一维张量，shape为[U]，对应计算公式中的U。</td>
      <td><ul>
        <li>支持空Tensor。</li>
        <li>仅支持1维，第0维长度为U。</li>
        <li>元素值不参与计算；当uniqueIndices非空时U需大于0。</li>
      </ul></td>
      <td>INT32、INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>uniqueIndices（const aclTensor*）</td>
      <td>输入</td>
      <td>表示原始条目到输出组号的映射关系，shape为[n]，第i项对应第i条原始输入，对应计算公式中的uniqueIndices。</td>
      <td><ul>
        <li>支持空Tensor。</li>
        <li>仅支持1维，长度n需与indices第0维、values第0维一致。</li>
        <li>元素取值范围为[0, U)。</li>
      </ul></td>
      <td>INT32、INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>indices（const aclTensor*）</td>
      <td>输入</td>
      <td>表示原始条目坐标，shape为[n, m]，对应计算公式中的indices。</td>
      <td><ul>
        <li>支持空Tensor。</li>
        <li>仅支持2维。</li>
        <li>第0维长度需与uniqueIndices、values的第0维一致。</li>
      </ul></td>
      <td>INT32、INT64</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>values（const aclTensor*）</td>
      <td>输入</td>
      <td>表示原始条目对应的元素值，shape为[n, *tail]，对应计算公式中的values。</td>
      <td><ul>
        <li>支持空Tensor。</li>
        <li>至少支持1维。</li>
        <li>第0维长度需与uniqueIndices、indices的第0维一致。</li>
      </ul></td>
      <td>INT32、FLOAT16、FLOAT32</td>
      <td>ND</td>
      <td>≥1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>newIndicesOut（const aclTensor*）</td>
      <td>输出</td>
      <td>表示合并后的坐标，shape为[U, m]，对应计算公式中的newIndicesOut。</td>
      <td><ul>
        <li>支持空Tensor。</li>
        <li>仅支持2维，shape需为[U, m]。</li>
        <li>数据类型需与indices一致。</li>
      </ul></td>
      <td>INT32、INT64</td>
      <td>ND</td>
      <td>2</td>
      <td>×</td>
    </tr>
    <tr>
      <td>newValuesOut（const aclTensor*）</td>
      <td>输出</td>
      <td>表示合并后的元素值，shape为[U, *tail]，对应计算公式中的newValuesOut。</td>
      <td><ul>
        <li>支持空Tensor。</li>
        <li>至少支持1维，shape需为[U, *tail]。</li>
        <li>数据类型需与values一致。</li>
        <li>调用前需将对应Device内存置为全零，算子在该结果上累加。</li>
      </ul></td>
      <td>INT32、FLOAT16、FLOAT32</td>
      <td>ND</td>
      <td>≥1</td>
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
      <td>返回算子执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="table-layout: fixed; width: 1000px">
  <colgroup>
    <col style="width: 300px">
    <col style="width: 150px">
    <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码/状态码</th>
      <th>码值</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>uniqueLen、uniqueIndices、indices、values、newIndicesOut、newValuesOut、workspaceSize或executor存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="3">161002</td>
      <td>当前芯片架构不支持本接口。</td>
    </tr>
    <tr>
      <td>输入或输出参数的数据类型不在支持范围内，或输出与对应输入的数据类型不一致。</td>
    </tr>
    <tr>
      <td>输入或输出参数的维度、shape不满足约束条件。</td>
    </tr>
  </tbody>
  </table>

## aclnnCoalesceSparse

- **参数说明**

  <table style="table-layout: fixed; width: 1000px">
  <colgroup>
    <col style="width: 180px">
    <col style="width: 120px">
    <col style="width: 700px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnCoalesceSparseGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>算子执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody>
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第二段接口传入的workspaceSize小于实际所需的最小workspace大小，返回`ACLNN_ERR_PARAM_INVALID`（161002）。

## 约束说明

- 确定性说明：aclnnCoalesceSparse默认非确定性实现，支持通过aclrtSetSysParamOpt开启确定性。
- Batch一致性说明：aclnnCoalesceSparse默认非Batch一致性实现，不支持通过aclrtSetSysParamOpt开启Batch一致性。
- 同一输出组内的重复条目需具有相同的坐标；输出条目按输入顺序写入。
- 重索引后的索引值不能超过INT32上限，需要调用方保证输出空间足够存放合并结果。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include <iostream>
#include <memory>
#include <type_traits>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_coalesce_sparse.h"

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

struct AclGuard {
    int32_t deviceId = 0;
    bool initialized = false;
    bool deviceSet = false;

    explicit AclGuard(int32_t id) : deviceId(id) {}

    ~AclGuard()
    {
        if (deviceSet) {
            aclrtResetDevice(deviceId);
        }
        if (initialized) {
            aclFinalize();
        }
    }
};

int Init(int32_t deviceId, StreamPtr& stream, AclGuard& aclGuard)
{
    // 固定写法，初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    aclGuard.initialized = true;
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    aclGuard.deviceSet = true;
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
    // 调用aclrtMalloc申请device侧内存
    void* rawDeviceAddr = nullptr;
    auto ret = aclrtMalloc(&rawDeviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    deviceAddr.reset(rawDeviceAddr);
    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(deviceAddr.get(), size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    aclTensor* rawTensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                                           aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), deviceAddr.get());
    CHECK_RET(rawTensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return ACL_ERROR_FAILURE);
    tensor.reset(rawTensor);
    return 0;
}

int main()
{
    // 1. （固定写法）device/stream初始化，参考acl API文档
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    // aclInit/aclFinalize使用RAII回收
    AclGuard aclGuard(deviceId);
    StreamPtr stream(nullptr, &aclrtDestroyStream);
    auto ret = Init(deviceId, stream, aclGuard);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出，需要根据API的接口自定义构造
    std::vector<int64_t> uniqueLenShape = {8};
    std::vector<int64_t> uniqueIndicesShape = {8};
    std::vector<int64_t> indexShape = {8, 4};
    std::vector<int64_t> valueShape = {8};
    std::vector<int64_t> newIndexShape = {8, 4};
    std::vector<int64_t> newValueShape = {8};
    DeviceMemPtr uniqueLenDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr uniqueIndicesDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr indexDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr valueDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr newIndexDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr newValueDeviceAddr(nullptr, &aclrtFree);
    TensorPtr uniqueLen(nullptr, &aclDestroyTensor);
    TensorPtr uniqueIndices(nullptr, &aclDestroyTensor);
    TensorPtr index(nullptr, &aclDestroyTensor);
    TensorPtr value(nullptr, &aclDestroyTensor);
    TensorPtr newIndex(nullptr, &aclDestroyTensor);
    TensorPtr newValue(nullptr, &aclDestroyTensor);
    std::vector<int32_t> uniqueLenData = {8, 8, 8, 8, 8, 8, 8, 8};
    std::vector<int32_t> uniqueIndicesData = {5, 1, 6, 4, 7, 0, 3, 2};
    std::vector<int32_t> indexData = {17, 17, 1, 0,  3, 17, 1,  8, 19, 10, 13, 6,  13, 16, 0, 15,
                                      19, 14, 5, 15, 2, 8,  18, 5, 5,  2,  0,  13, 4,  5,  9, 1};
    std::vector<float> valueData = {148.2500, -706.5000, 178.6250, 399.5000, -795.5000, -171.8750, 388.7500, -171.6250};
    std::vector<int32_t> newIndexData = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                         0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<float> newValueData = {0, 0, 0, 0, 0, 0, 0, 0};

    // 创建in aclTensor
    ret = CreateAclTensor(uniqueLenData, uniqueLenShape, aclDataType::ACL_INT32, uniqueLenDeviceAddr, uniqueLen);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建in aclTensor
    ret = CreateAclTensor(uniqueIndicesData, uniqueIndicesShape, aclDataType::ACL_INT32, uniqueIndicesDeviceAddr,
                          uniqueIndices);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建in aclTensor
    ret = CreateAclTensor(indexData, indexShape, aclDataType::ACL_INT32, indexDeviceAddr, index);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建in aclTensor
    ret = CreateAclTensor(valueData, valueShape, aclDataType::ACL_FLOAT, valueDeviceAddr, value);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建out aclTensor
    ret = CreateAclTensor(newIndexData, newIndexShape, aclDataType::ACL_INT32, newIndexDeviceAddr, newIndex);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建out aclTensor
    ret = CreateAclTensor(newValueData, newValueShape, aclDataType::ACL_FLOAT, newValueDeviceAddr, newValue);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用CANN算子库API，需要修改为具体的Api名称
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    // 调用aclnnCoalesceSparse第一段接口
    ret = aclnnCoalesceSparseGetWorkspaceSize(uniqueLen.get(), uniqueIndices.get(), index.get(), value.get(),
                                              newIndex.get(), newValue.get(), &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnCoalesceSparseGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    // 根据第一段接口计算出的workspaceSize申请device内存
    DeviceMemPtr workspaceAddr(nullptr, &aclrtFree);
    if (workspaceSize > static_cast<uint64_t>(0)) {
        void* rawWorkspaceAddr = nullptr;
        ret = aclrtMalloc(&rawWorkspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddr.reset(rawWorkspaceAddr);
    }
    // 调用aclnnCoalesceSparse第二段接口
    ret = aclnnCoalesceSparse(workspaceAddr.get(), workspaceSize, executor, stream.get());
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnCoalesceSparse failed. ERROR: %d\n", ret); return ret);

    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream.get());
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
    auto indexSize = GetShapeSize(newIndexShape);
    std::vector<int32_t> resultIndexData(indexSize, 0);
    ret = aclrtMemcpy(resultIndexData.data(), resultIndexData.size() * sizeof(int32_t), newIndexDeviceAddr.get(),
                      indexSize * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < indexSize; i++) {
        LOG_PRINT("result[%ld] is: %d\n", i, resultIndexData[i]);
    }

    auto valueSize = GetShapeSize(newValueShape);
    std::vector<float> resultValueData(valueSize, 0);
    ret = aclrtMemcpy(resultValueData.data(), resultValueData.size() * sizeof(resultValueData[0]),
                      newValueDeviceAddr.get(), valueSize * sizeof(resultValueData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < valueSize; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultValueData[i]);
    }

    return 0;
}
```
