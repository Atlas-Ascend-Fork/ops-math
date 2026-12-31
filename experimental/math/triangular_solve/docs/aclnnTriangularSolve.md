<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# aclnnTriangularSolve

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->

## 功能说明

- 接口功能：求解一个具有方形上或下三角形可逆矩阵A和多个右侧项b的方程组。
- 计算公式：

  $$
  AX = b
  $$

  其中$A$是一个上三角方阵（当upper为false时为下三角方阵），其主对角线不含0元素。$b$、$A$为二维矩阵或者二维矩阵的Batch，当输入为Batch时，返回的X也为对应的Batch。当$A$的主对角线含有0，或元素非常接近0，且unitriangular为false时，输出结果可能包含$NaN$。

## 函数原型

每个算子分为[两段式接口](../../../../docs/zh/context/two_phase_api.md)，必须先调用`aclnnTriangularSolveGetWorkspaceSize`接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用`aclnnTriangularSolve`接口执行计算。

```cpp
aclnnStatus aclnnTriangularSolveGetWorkspaceSize(
  const aclTensor* self,
  const aclTensor* A,
  bool             upper,
  bool             transpose,
  bool             unitriangular,
  aclTensor*       xOut,
  aclTensor*       mOut,
  uint64_t*        workspaceSize,
  aclOpExecutor**  executor)
```

```cpp
aclnnStatus aclnnTriangularSolve(
  void*             workspace,
  uint64_t          workspaceSize,
  aclOpExecutor*    executor,
  const aclrtStream stream)
```

## aclnnTriangularSolveGetWorkspaceSize

- **参数说明**

  <table style="table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 280px">
  <col style="width: 320px">
  <col style="width: 250px">
  <col style="width: 120px">
  <col style="width: 140px">
  <col style="width: 140px">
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
      <td>self（aclTensor*）</td>
      <td>输入</td>
      <td>公式中的b，方程右端项。</td>
      <td><ul><li>数据类型与A一致。</li><li>self[-2]=A[-2]。</li><li>除最后两个维度之外，A和self的其余维度满足<a href="../../../../docs/zh/context/broadcast_relationship.md" target="_blank">Broadcast</a>关系。</li></ul></td>
      <td>FLOAT、DOUBLE、COMPLEX64、COMPLEX128、BF16（见约束说明）</td>
      <td>ND</td>
      <td>2-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>A（aclTensor*）</td>
      <td>输入</td>
      <td>公式中的A，系数矩阵。</td>
      <td><ul><li>数据类型与self一致。</li><li>最后两个轴相等。</li><li>除最后两个维度之外，A和self的其余维度满足<a href="../../../../docs/zh/context/broadcast_relationship.md" target="_blank">Broadcast</a>关系。</li></ul></td>
      <td>FLOAT、DOUBLE、COMPLEX64、COMPLEX128、BF16（见约束说明）</td>
      <td>ND</td>
      <td>2-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>upper（bool）</td>
      <td>输入</td>
      <td>控制公式中的A按上三角或下三角参与计算的计算属性。</td>
      <td>默认为true，A为上三角方阵，当upper为false时，A为下三角方阵。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>transpose（bool）</td>
      <td>输入</td>
      <td>控制公式中使用A还是A<sup>T</sup>参与计算的计算属性。</td>
      <td>默认为false，当transpose为true时，计算A<sup>T</sup>X=b。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>unitriangular（bool）</td>
      <td>输入</td>
      <td>控制公式中的A是否按单位三角矩阵处理的计算属性。</td>
      <td><ul><li>默认为false。</li><li>当unitriangular为true时，在方程求解过程中A的主对角线元素视为1，而不是从A中引用。</li><li>当unitriangular为true时，输入self和A、输出xOut和mOut的数据类型支持FLOAT和符合约束说明的BF16。</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>xOut（aclTensor*）</td>
      <td>输出</td>
      <td>公式中的X，方程求解结果。</td>
      <td><ul><li>数据类型与self一致。</li><li>shape需要与<a href="../../../../docs/zh/context/broadcast_relationship.md" target="_blank">Broadcast</a>后的A、b满足AX=b约束。</li><li>A和self满足<a href="../../../../docs/zh/context/broadcast_relationship.md" target="_blank">Broadcast</a>关系之后的维度，最后一根轴dim=self[-1]。</li></ul></td>
      <td>FLOAT、DOUBLE、COMPLEX64、COMPLEX128、BF16（见约束说明）</td>
      <td>ND</td>
      <td>-</td>
      <td>√</td>
    </tr>
    <tr>
      <td>mOut（aclTensor*）</td>
      <td>输出</td>
      <td>Broadcast后A的完整拷贝。无需该输出时可传入nullptr。</td>
      <td><ul><li>数据类型与self一致。</li><li>A和self满足<a href="../../../../docs/zh/context/broadcast_relationship.md" target="_blank">Broadcast</a>关系之后的维度，最后一根轴dim=A[-1]。</li><li>非三角区域保留A中的原始值。</li><li>当unitriangular为true时，主对角线保留A中的原始值，不会置为1。</li></ul></td>
      <td>FLOAT、DOUBLE、COMPLEX64、COMPLEX128、BF16（见约束说明）</td>
      <td>ND</td>
      <td>-</td>
      <td>√</td>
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

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>返回值</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>传入的self、A、xOut中存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="2">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="2">161002</td>
      <td>self、A、xOut、mOut的数据类型和数据格式不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>self、A、xOut、mOut的shape不符合约束。</td>
    </tr>
  </tbody></table>

## aclnnTriangularSolve

- **参数说明**

  <table style="table-layout: fixed; width: 1000px"><colgroup>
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
      <td>由第一段接口<code>aclnnTriangularSolveGetWorkspaceSize</code>获取的workspace大小。</td>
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

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

<!-- npu="950" id7 -->
- 仅<term>Ascend 950PR&950DT系列产品</term>支持BF16。此时A的阶数不超过512，self的列数不超过536870911，计算过程中使用FLOAT精度。输入和输出的数据类型须一致。
<!-- end id7 -->
- 确定性说明：`aclnnTriangularSolve`默认确定性实现。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include <cstdio>
#include <memory>
#include <type_traits>
#include <vector>
#include "acl/acl.h"
#include "aclnn_triangular_solve.h"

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

int Init(int32_t deviceId, StreamPtr& stream, bool& initialized, bool& deviceSet)
{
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
    auto ret = aclrtMalloc(&rawDeviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    deviceAddr.reset(rawDeviceAddr);
    ret = aclrtMemcpy(deviceAddr.get(), size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    aclTensor* rawTensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                                           aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), deviceAddr.get());
    CHECK_RET(rawTensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return ACL_ERROR_FAILURE);
    tensor.reset(rawTensor);
    return 0;
}

int main()
{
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

    std::vector<int64_t> selfShape = {3, 1};
    std::vector<int64_t> aShape = {3, 3};
    std::vector<int64_t> xOutShape = {3, 1};
    std::vector<int64_t> mOutShape = {3, 3};
    DeviceMemPtr selfDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr aDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr xOutDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr mOutDeviceAddr(nullptr, &aclrtFree);
    TensorPtr self(nullptr, &aclDestroyTensor);
    TensorPtr aTensor(nullptr, &aclDestroyTensor);
    TensorPtr xOut(nullptr, &aclDestroyTensor);
    TensorPtr mOut(nullptr, &aclDestroyTensor);
    bool upper = true;
    bool transpose = false;
    bool unitriangular = false;
    std::vector<float> selfHostData = {1, 2, 3};
    std::vector<float> aHostData = {1, 2, 3, 0, 4, 5, 0, 0, 6};
    std::vector<float> xOutHostData(GetShapeSize(xOutShape), 0.0f);
    std::vector<float> mOutHostData(GetShapeSize(mOutShape), 0.0f);
    ret = CreateAclTensor(selfHostData, selfShape, aclDataType::ACL_FLOAT, selfDeviceAddr, self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(aHostData, aShape, aclDataType::ACL_FLOAT, aDeviceAddr, aTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(xOutHostData, xOutShape, aclDataType::ACL_FLOAT, xOutDeviceAddr, xOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(mOutHostData, mOutShape, aclDataType::ACL_FLOAT, mOutDeviceAddr, mOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnTriangularSolveGetWorkspaceSize(self.get(), aTensor.get(), upper, transpose, unitriangular, xOut.get(),
                                               mOut.get(), &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTriangularSolveGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    DeviceMemPtr workspaceAddr(nullptr, &aclrtFree);
    if (workspaceSize > static_cast<uint64_t>(0)) {
        void* rawWorkspaceAddr = nullptr;
        ret = aclrtMalloc(&rawWorkspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddr.reset(rawWorkspaceAddr);
    }
    ret = aclnnTriangularSolve(workspaceAddr.get(), workspaceSize, executor, stream.get());
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTriangularSolve failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream.get());
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    auto xSize = GetShapeSize(xOutShape);
    std::vector<float> resultData(xSize, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), xOutDeviceAddr.get(),
                      xSize * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < xSize; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }

    auto mSize = GetShapeSize(mOutShape);
    std::vector<float> mResultData(mSize, 0);
    ret = aclrtMemcpy(mResultData.data(), mResultData.size() * sizeof(mResultData[0]), mOutDeviceAddr.get(),
                      mSize * sizeof(mResultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < mSize; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, mResultData[i]);
    }

    return 0;
}
```
