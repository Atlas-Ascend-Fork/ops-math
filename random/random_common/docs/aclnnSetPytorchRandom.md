# aclnnSetPytorchRandom

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：不支持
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

- 接口功能：设置随机数精度对标模式，供PyTorch Ascend等上层框架调用。
- 模式说明：
  - 0：兼容模式（默认）。
  - 1：对标PyTorch（对齐H20）。

## 函数原型

```cpp
aclnnStatus aclnnSetPytorchRandom(int32_t pytorchRandom)
```

## 参数说明

<div style="overflow-x: auto;">
  <table style="table-layout: fixed; width: 800px"><colgroup>
   <col style="width: 150px">
   <col style="width: 120px">
   <col style="width: 300px">
   <col style="width: 130px">
   </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>数据类型</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>pytorchRandom</td>
      <td>输入</td>
      <td>精度对标模式，取值0或1。0表示兼容模式，1表示对标PyTorch模式。</td>
      <td>INT32</td>
    </tr>
  </tbody>
  </table>
</div>

## 返回值

- aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。
- 成功：返回`ACLNN_SUCCESS`。
- 失败：返回对应错误码。
  - `ACLNN_ERR_PARAM_INVALID`：平台不支持或参数`pytorchRandom`不为0或1。

## 约束说明

- 确定性计算：
  - aclnnSetPytorchRandom默认确定性实现。
- 该接口为全局配置接口，设置后对当前进程内所有随机数算子生效。
- 默认模式为0（兼容模式），如需对标PyTorch精度，需显式调用本接口设置为1。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include "aclnn/aclnn_base.h"
#include "aclnn_set_pytorch_random.h"
#include <iostream>

int main() {
    // 1. 初始化Device，参考acl API手册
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

    // 2. 调用aclnnSetPytorchRandom设置对标PyTorch模式
    ret = aclnnSetPytorchRandom(1);
    if (ret != ACLNN_SUCCESS) {
        std::cout << "aclnnSetPytorchRandom failed, ret = " << ret << std::endl;
        aclrtResetDevice(deviceId);
        aclFinalize();
        return ret;
    }
    std::cout << "aclnnSetPytorchRandom succeeded, pytorch random mode set to 1." << std::endl;

    // 3. 释放资源
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```
