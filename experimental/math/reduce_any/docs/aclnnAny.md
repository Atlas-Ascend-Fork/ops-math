<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# aclnnAny

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->

## 功能说明

对于给定维度`dim`中的每一维，如果输入Tensor中该维度对应的任意元素计算为True，则返回True，否则返回False。如果`keepdim`为True，则输出Tensor的维度与输入相同，否则，`dim`维将会被压缩，导致输出Tensor减少`len(dim)`个维度。

例如：输入Tensor的shape是$(A\times B \times C \times D)$，`dim`值为[0, 2]，则输出Tensor的shape是$(B \times D)$，输出Tensor比输入少两维。

按非零判真：整型非0视为True；浮点NaN、Inf、次正规数及非0值视为True，±0.0视为False。

## 函数原型

每个算子分为[两段式接口](../../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnAnyGetWorkspaceSize”接口获取入参并根据流程计算所需workspace大小，再调用“aclnnAny”接口执行计算。

```cpp
aclnnStatus aclnnAnyGetWorkspaceSize(
  const aclTensor   *self,
  const aclIntArray *dim,
  bool               keepdim,
  aclTensor         *out,
  uint64_t          *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnAny(
  void             *workspace,
  uint64_t          workspaceSize,
  aclOpExecutor    *executor,
  const aclrtStream stream)
```

## aclnnAnyGetWorkspaceSize

- **参数说明：**

    <table style="table-layout: fixed; width: 1494px"><colgroup>
    <col style="width: 154px">
    <col style="width: 125px">
    <col style="width: 259px">
    <col style="width: 209px">
    <col style="width: 334px">
    <col style="width: 124px">
    <col style="width: 138px">
    <col style="width: 151px">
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
        <td>self</td>
        <td>输入</td>
        <td>输入Tensor。</td>
        <td>支持空Tensor，self为空Tensor时out的元素均为False。</td>
        <td>BOOL、INT8、UINT8、INT16、INT32、INT64、BFLOAT16、FLOAT16、FLOAT、DOUBLE</td>
        <td>ND</td>
        <td>0-8</td>
        <td>√</td>
      </tr>
      <tr>
        <td>dim</td>
        <td>输入</td>
        <td>需要压缩的维度。</td>
        <td>值需要在输入Tensor范围内，支持负数，范围[-self.dim(), self.dim() - 1]。dim数组长度为0时，对所有轴做ReduceAny计算；dim中出现重复值（含负索引归一化后重复）时按去重处理。</td>
        <td>INT64</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>keepdim</td>
        <td>输入</td>
        <td>reduce轴的维度是否保留。</td>
        <td>true：保留reduce轴的维度，输出与self的维度数相同；false：不保留reduce轴的维度，输出维度数减少。</td>
        <td>BOOL</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>out</td>
        <td>输出</td>
        <td>输出Tensor。</td>
        <td>支持空Tensor。shape需要与由self、dim和keepdim推导得到的shape一致。</td>
        <td>BOOL、UINT8</td>
        <td>ND</td>
        <td>0-8</td>
        <td>√</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>输出</td>
        <td>返回需要在Device侧申请的workspace大小。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>executor</td>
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

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

    <table style="table-layout: fixed; width: 1149px"><colgroup>
    <col style="width: 288px">
    <col style="width: 114px">
    <col style="width: 747px">
    </colgroup>
    <thead>
      <tr>
        <th>返回码</th>
        <th>码值</th>
        <th>描述</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>ACLNN_ERR_PARAM_NULLPTR</td>
        <td>161001</td>
        <td>传入的self、out、dim、workspaceSize或executor是空指针。</td>
      </tr>
      <tr>
        <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
        <td rowspan="4">161002</td>
        <td>self、out的数据类型不在支持的范围之内。</td>
      </tr>
      <tr>
        <td>dim指定的维度不在合法范围内。</td>
      </tr>
      <tr>
        <td>self或out的维度大于8。</td>
      </tr>
      <tr>
        <td>out的shape与由self、dim和keepdim推导得到的shape不一致。</td>
      </tr>
    </tbody>
    </table>

## aclnnAny

- **参数说明：**

    <table style="table-layout: fixed; width: 1149px"><colgroup>
    <col style="width: 153px">
    <col style="width: 124px">
    <col style="width: 872px">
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
        <td>在Device侧申请的workspace大小，由第一段接口aclnnAnyGetWorkspaceSize获取。</td>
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

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性计算：
  - aclnnAny默认确定性实现。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include <cstdio>
#include <vector>
#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_any.h"

namespace {
struct Resources {
    int32_t deviceId = 0;
    bool initialized = false;
    bool deviceSet = false;
    bool pending = false;
    aclrtStream stream = nullptr;
    aclTensor* self = nullptr;
    aclTensor* out = nullptr;
    aclIntArray* dim = nullptr;
    aclOpExecutor* executor = nullptr;
    void* selfData = nullptr;
    void* outData = nullptr;
    void* workspace = nullptr;

    Resources() = default;
    Resources(const Resources&) = delete;
    Resources& operator=(const Resources&) = delete;

    ~Resources()
    {
        if (pending) {
            aclrtSynchronizeStream(stream);
        }
        if (executor != nullptr) {
            aclDestroyAclOpExecutor(executor);
        }
        if (out != nullptr) {
            aclDestroyTensor(out);
        }
        if (dim != nullptr) {
            aclDestroyIntArray(dim);
        }
        if (self != nullptr) {
            aclDestroyTensor(self);
        }
        for (auto address : {workspace, outData, selfData}) {
            if (address != nullptr) {
                aclrtFree(address);
            }
        }
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
        }
        if (deviceSet) {
            aclrtResetDevice(deviceId);
        }
        if (initialized) {
            aclFinalize();
        }
    }
};

bool Check(int status, const char* operation)
{
    if (status != ACL_SUCCESS) {
        printf("%s failed with error %d.\n", operation, status);
        return false;
    }
    return true;
}

template <typename T>
bool CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, aclDataType dataType,
                     void*& deviceAddr, aclTensor*& tensor)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (size_t i = shape.size(); i > 1; --i) {
        strides[i - 2] = shape[i - 1] * strides[i - 1];
    }
    const auto size = hostData.size() * sizeof(T);
    // Resources owns the allocation immediately, including on copy or descriptor failure.
    if (!Check(aclrtMalloc(&deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc") ||
        !Check(aclrtMemcpy(deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy")) {
        return false;
    }
    tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                             shape.data(), shape.size(), deviceAddr);
    if (tensor == nullptr) {
        printf("aclCreateTensor failed.\n");
        return false;
    }
    return true;
}
} // namespace

int main()
{
    Resources resources;
    resources.initialized = Check(aclInit(nullptr), "aclInit");
    if (!resources.initialized) {
        return 1;
    }
    resources.deviceSet = Check(aclrtSetDevice(resources.deviceId), "aclrtSetDevice");
    if (!resources.deviceSet || !Check(aclrtCreateStream(&resources.stream), "aclrtCreateStream")) {
        return 1;
    }

    const std::vector<int32_t> input = {0, 1, 0, 3, 0, 5, 0, 7};
    std::vector<uint8_t> result = {0, 0};
    const std::vector<int64_t> axes = {0};
    if (!CreateAclTensor(input, {4, 2}, aclDataType::ACL_INT32, resources.selfData, resources.self) ||
        !CreateAclTensor(result, {1, 2}, aclDataType::ACL_BOOL, resources.outData, resources.out)) {
        return 1;
    }
    resources.dim = aclCreateIntArray(axes.data(), axes.size());
    if (resources.dim == nullptr) {
        printf("aclCreateIntArray failed.\n");
        return 1;
    }

    uint64_t workspaceSize = 0;
    constexpr bool keepDim = true;
    if (!Check(aclnnAnyGetWorkspaceSize(resources.self, resources.dim, keepDim, resources.out, &workspaceSize,
                                        &resources.executor),
               "aclnnAnyGetWorkspaceSize")) {
        return 1;
    }
    // Keep ownership of the executor across workspace allocation and submission.
    if (!Check(aclSetAclOpExecutorRepeatable(resources.executor), "aclSetAclOpExecutorRepeatable")) {
        return 1;
    }
    if (workspaceSize > 0 &&
        !Check(aclrtMalloc(&resources.workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "workspace allocation")) {
        return 1;
    }
    resources.pending = true;
    if (!Check(aclnnAny(resources.workspace, workspaceSize, resources.executor, resources.stream), "aclnnAny") ||
        !Check(aclrtSynchronizeStream(resources.stream), "aclrtSynchronizeStream")) {
        return 1;
    }
    resources.pending = false;
    if (!Check(aclrtMemcpy(result.data(), result.size(), resources.outData, result.size(), ACL_MEMCPY_DEVICE_TO_HOST),
               "result copy")) {
        return 1;
    }
    for (size_t i = 0; i < result.size(); ++i) {
        printf("result[%zu] is %hhu\n", i, result[i]);
    }
    return 0;
}
```
