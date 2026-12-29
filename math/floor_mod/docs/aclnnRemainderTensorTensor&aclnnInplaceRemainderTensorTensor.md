# aclnnRemainderTensorTensor&aclnnInplaceRemainderTensorTensor

## 产品支持情况

<!-- npu="960" id19 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id19 -->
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
- <term>Atlas训练系列产品</term>：支持
<!-- end id6 -->

## 功能说明

- 接口功能：
  将Tensor self和Tensor other进行broadcast成一致的shape后，其中的每个元素都转换为除以other的对应元素以后得到的余数。该结果与除数other同符号，并且该结果的绝对值是小于other的绝对值。
  实际计算remainder(self, other)等效于以下公式：

  $$
  out_i = self_i - floor(self_i / other_i) * other_i
  $$

- 示例：

  ```text
  self = tensor([[-1, -2],
                 [-3, -4]]).type(int64)
  other = tensor([-3, -3]).type(float16)

  result = remainder(self, other)

  # result的值
  # tensor([[-1., -2.],
  #         [-0., -1.]], dtype=float16)

  # 首先是将other broadcast成和self一致的shape，成为 [[-3, -3], [-3, -3]]，然后再进行计算。
  # 对于元素self中的-3来说，计算结果为(-3) % (-3) = 0
  # 可以看到，最终结果0的绝对值小于原来的-3的绝对值。
  ```

## 函数原型

普通接口和原地接口均采用[两段式接口](../../../docs/zh/context/two_phase_api.md)。第一段接口返回所需的workspace大小和算子执行器。调用第二段接口时，传入第一段返回的workspaceSize和executor。

先调用`aclnnRemainderTensorTensorGetWorkspaceSize`，再调用`aclnnRemainderTensorTensor`，将余数写入独立的输出张量out。

```cpp
aclnnStatus aclnnRemainderTensorTensorGetWorkspaceSize(
  const aclTensor   *self,
  const aclTensor   *other,
  aclTensor         *out,
  uint64_t          *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnRemainderTensorTensor(
  void              *workspace,
  uint64_t           workspaceSize,
  aclOpExecutor     *executor,
  aclrtStream        stream)
```

先调用`aclnnInplaceRemainderTensorTensorGetWorkspaceSize`，再调用`aclnnInplaceRemainderTensorTensor`，将余数写回输入张量selfRef。

```cpp
aclnnStatus aclnnInplaceRemainderTensorTensorGetWorkspaceSize(
  aclTensor         *selfRef,
  const aclTensor   *other,
  uint64_t          *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnInplaceRemainderTensorTensor(
  void              *workspace,
  uint64_t           workspaceSize,
  aclOpExecutor     *executor,
  aclrtStream        stream)
```

## aclnnRemainderTensorTensorGetWorkspaceSize

- **参数说明**

  <table style="table-layout: fixed; width: 1500px">
    <colgroup>
      <col style="width: 235px">
      <col style="width: 105px">
      <col style="width: 220px">
      <col style="width: 260px">
      <col style="width: 270px">
      <col style="width: 100px">
      <col style="width: 110px">
      <col style="width: 100px">
    </colgroup>
    <thead>
      <tr>
        <th>参数名</th>
        <th>输入/输出</th>
        <th>描述</th>
        <th>使用说明</th>
        <th>数据类型</th>
        <th><a href="../../../docs/zh/context/data_format.md">数据格式</a></th>
        <th>维度(shape)</th>
        <th><a href="../../../docs/zh/context/non_contiguous_tensor.md">非连续Tensor</a></th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>self（const aclTensor*）</td>
        <td>输入</td>
        <td>被除数，对应公式中的self。</td>
        <td>支持空Tensor。与other满足<a href="../../../docs/zh/context/broadcast_relationship.md">broadcast关系</a>。</td>
        <td>与other满足<a href="../../../docs/zh/context/deduction_relationship.md">互推导关系</a>，计算类型见下文。</td>
        <td>ND</td>
        <td>0-8</td>
        <td>√</td>
      </tr>
      <tr>
        <td>other（const aclTensor*）</td>
        <td>输入</td>
        <td>除数，对应公式中的other。</td>
        <td>支持空Tensor。与self满足<a href="../../../docs/zh/context/broadcast_relationship.md">broadcast关系</a>。</td>
        <td>与self满足<a href="../../../docs/zh/context/deduction_relationship.md">互推导关系</a>，计算类型见下文。</td>
        <td>ND</td>
        <td>0-8</td>
        <td>√</td>
      </tr>
      <tr>
        <td>out（aclTensor*）</td>
        <td>输出</td>
        <td>余数，对应公式中的out。</td>
        <td>支持空Tensor。shape须与self和other的广播结果一致，例外见下文。</td>
        <td>互推导后的计算类型须能<a href="../../../docs/zh/context/conversion_relationship.md">转换</a>为out的数据类型。</td>
        <td>ND</td>
        <td>0-8</td>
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
        <td>返回算子执行器，包含了算子计算流程。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
    </tbody>
  </table>

  两个输入互推导后的计算类型支持INT32、INT64、FLOAT16、FLOAT、DOUBLE、BFLOAT16。out支持UINT8、INT8、INT16、INT32、INT64、FLOAT16、FLOAT、DOUBLE、COMPLEX64、COMPLEX128、BFLOAT16。产品差异见[约束说明](#约束说明)。

  当self与other均为UINT8、INT8或INT16时，推导后的计算类型仍为窄整型，接口返回161002。

  <!-- npu="A3,910b,910,310p" id7 -->
  - <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>、<term>Atlas训练系列产品</term>、<term>Atlas推理系列产品</term>：普通接口的广播结果为零维或一维单元素时，out的shape可以是`[]`或`[1]`。
  <!-- end id7 -->

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="table-layout: fixed; width: 1149px"><colgroup>
  <col style="width: 287px">
  <col style="width: 124px">
  <col style="width: 738px">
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
      <td>self、other、out、workspaceSize或executor为空指针。</td>
    </tr>
    <tr>
      <td rowspan="6">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="6">161002</td>
      <td>self和other无法做数据类型推导。</td>
    </tr>
    <tr>
      <td>self和other推导出的数据类型不属于支持的数据类型。</td>
    </tr>
    <tr>
      <td>self和other推导出的数据类型无法转换为指定输出out的类型。</td>
    </tr>
    <tr>
      <td>self和other的shape无法做broadcast。</td>
    </tr>
    <tr>
      <td>out的shape不满足广播结果的形状要求。</td>
    </tr>
    <tr>
      <td>self、other、out的维度数大于8维。</td>
    </tr>
  </tbody>
  </table>

## aclnnRemainderTensorTensor

- **参数说明**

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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnRemainderTensorTensorGetWorkspaceSize获取。</td>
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

## aclnnInplaceRemainderTensorTensorGetWorkspaceSize

- **参数说明**

  <table style="table-layout: fixed; width: 1500px">
    <colgroup>
      <col style="width: 235px">
      <col style="width: 105px">
      <col style="width: 220px">
      <col style="width: 260px">
      <col style="width: 270px">
      <col style="width: 100px">
      <col style="width: 110px">
      <col style="width: 100px">
    </colgroup>
    <thead>
      <tr>
        <th>参数名</th>
        <th>输入/输出</th>
        <th>描述</th>
        <th>使用说明</th>
        <th>数据类型</th>
        <th><a href="../../../docs/zh/context/data_format.md">数据格式</a></th>
        <th>维度(shape)</th>
        <th><a href="../../../docs/zh/context/non_contiguous_tensor.md">非连续Tensor</a></th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>selfRef（aclTensor*）</td>
        <td>输入/输出</td>
        <td>被除数，对应公式中的self。计算结果out写回该Tensor。</td>
        <td>支持空Tensor。与other满足<a href="../../../docs/zh/context/broadcast_relationship.md">broadcast关系</a>。广播结果的shape须与selfRef一致。</td>
        <td>与other满足<a href="../../../docs/zh/context/deduction_relationship.md">互推导关系</a>，计算类型见下文。计算类型须能<a href="../../../docs/zh/context/conversion_relationship.md">转换</a>为selfRef的数据类型。</td>
        <td>ND</td>
        <td>0-8</td>
        <td>√</td>
      </tr>
      <tr>
        <td>other（const aclTensor*）</td>
        <td>输入</td>
        <td>除数，对应公式中的other。</td>
        <td>支持空Tensor。与selfRef满足<a href="../../../docs/zh/context/broadcast_relationship.md">broadcast关系</a>。</td>
        <td>与selfRef满足<a href="../../../docs/zh/context/deduction_relationship.md">互推导关系</a>，计算类型见下文。</td>
        <td>ND</td>
        <td>0-8</td>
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
        <td>返回算子执行器，包含了算子计算流程。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
    </tbody>
  </table>

  两个输入互推导后的计算类型支持INT32、INT64、FLOAT16、FLOAT、DOUBLE、BFLOAT16。产品差异见[约束说明](#约束说明)。

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="table-layout: fixed; width: 1149px"><colgroup>
  <col style="width: 287px">
  <col style="width: 124px">
  <col style="width: 738px">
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
      <td>selfRef、other、workspaceSize或executor为空指针。</td>
    </tr>
    <tr>
      <td rowspan="6">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="6">161002</td>
      <td>selfRef和other无法做数据类型推导。</td>
    </tr>
    <tr>
      <td>selfRef和other推导出的数据类型不属于支持的数据类型。</td>
    </tr>
    <tr>
      <td>selfRef和other推导出的数据类型无法转换为selfRef的类型。</td>
    </tr>
    <tr>
      <td>selfRef和other的shape无法做broadcast。</td>
    </tr>
    <tr>
      <td>selfRef和other broadcast以后的shape与selfRef的shape不一致。</td>
    </tr>
    <tr>
      <td>selfRef、other的维度数大于8维。</td>
    </tr>
  </tbody>
  </table>

## aclnnInplaceRemainderTensorTensor

- **参数说明**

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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnInplaceRemainderTensorTensorGetWorkspaceSize获取。</td>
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

## 约束说明

- 确定性计算：
  - aclnnRemainderTensorTensor&aclnnInplaceRemainderTensorTensor默认确定性实现。

- 当self（aclnnRemainderTensorTensor）/ selfRef（aclnnInplaceRemainderTensorTensor）的数据类型为INT32时，优先保障在范围 [-2^24, 2^24] 内的功能和精度。

<!-- npu="910,310p" id18 -->
- <term>Atlas推理系列产品</term>、<term>Atlas训练系列产品</term>：暂不支持BFLOAT16数据类型。
<!-- end id18 -->

<!-- npu="A3,910b,910,310p" id17 -->
- 精度约束：在<term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>、<term>Atlas推理系列产品</term>、<term>Atlas训练系列产品</term>上，当self、other的数据类型为FLOAT32或FLOAT16时，余数通过“浮点除法-向下取整-乘减”近似计算（中间计算类型为FLOAT32），结果的低位精度受浮点表示能力限制，可能出现不满足上文“结果绝对值小于other绝对值”的情况：
  - 商的舍入误差会被放大到余数上，相对误差约为|self/other|×2^-24；当|self/other|达到2^20量级时，相对误差可超过1e-2。
  - 当余数的绝对值小于self的浮点分辨率（约为|self|×2^-24）时，相应位段在乘减过程中被舍去，out为0或与精确值相差数个浮点精度，且|self/other|越大越容易触发。例如FLOAT32下self=2^25、other=3时，精确结果为2，实际输出为0。
  - 当self接近该数据类型最大值且other与self异号时，中间乘积floor(self/other)*other可能超出该数据类型的表示范围，out为±INF。例如FLOAT32下self=3.4e38、other=-1.2e38时，精确结果为-2.0e37，实际输出为-INF。
<!-- end id17 -->
- 若需要精确的余数结果，建议将self、other转换为DOUBLE数据类型（DOUBLE由精确实现处理）。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

**aclnnRemainderTensorTensor示例代码：**

```cpp
#include <iostream>
#include <memory>
#include <type_traits>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_remainder.h"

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
                    DeviceMemPtr& deviceAddr, TensorPtr& tensor, const char* tensorName)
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
    if (rawTensor == nullptr) {
        const char* reason = aclGetRecentErrMsg();
        LOG_PRINT("aclCreateTensor failed for %s (dtype=%d, rank=%zu, bytes=%zu). %s\n", tensorName,
                  static_cast<int>(dataType), shape.size(), size,
                  reason != nullptr && reason[0] != '\0' ? reason : "Check the shape, strides and data type.");
        return ACL_ERROR_FAILURE;
    }
    tensor.reset(rawTensor);
    return 0;
}

int main()
{
    // 初始化device和stream，退出时自动释放资源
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

    // 构造输入Tensor，并按广播后的shape分配输出Tensor
    std::vector<int64_t> selfShape = {3, 3};
    std::vector<int64_t> otherShape = {3, 3};
    std::vector<int64_t> outShape = {3, 3};
    DeviceMemPtr selfDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr otherDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr outDeviceAddr(nullptr, &aclrtFree);
    TensorPtr self(nullptr, &aclDestroyTensor);
    TensorPtr other(nullptr, &aclDestroyTensor);
    TensorPtr out(nullptr, &aclDestroyTensor);
    std::vector<int64_t> selfHostData = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    std::vector<int64_t> otherHostData = {1, 1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<int64_t> outHostData = {0, 0, 0, 0, 0, 0, 0, 0, 0};

    // 创建self aclTensor
    ret = CreateAclTensor(selfHostData, selfShape, aclDataType::ACL_INT64, selfDeviceAddr, self, "self");
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建other aclTensor
    ret = CreateAclTensor(otherHostData, otherShape, aclDataType::ACL_INT64, otherDeviceAddr, other, "other");
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建out aclTensor
    ret = CreateAclTensor(outHostData, outShape, aclDataType::ACL_INT64, outDeviceAddr, out, "out");
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // 调用aclnnRemainderTensorTensor第一段接口
    ret = aclnnRemainderTensorTensorGetWorkspaceSize(self.get(), other.get(), out.get(), &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRemainderTensorTensorGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    // 根据第一段接口计算出的workspaceSize申请device内存
    DeviceMemPtr workspaceAddr(nullptr, &aclrtFree);
    if (workspaceSize > static_cast<uint64_t>(0)) {
        void* rawWorkspaceAddr = nullptr;
        ret = aclrtMalloc(&rawWorkspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddr.reset(rawWorkspaceAddr);
    }
    // 调用aclnnRemainderTensorTensor第二段接口
    ret = aclnnRemainderTensorTensor(workspaceAddr.get(), workspaceSize, executor, stream.get());
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRemainderTensorTensor failed. ERROR: %d\n", ret); return ret);

    // 等待stream上的计算完成后再读取结果
    ret = aclrtSynchronizeStream(stream.get());
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 将out中的余数从device拷贝到host
    auto size = GetShapeSize(outShape);
    std::vector<int64_t> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr.get(),
                      size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %ld\n", i, resultData[i]);
    }

    return 0;
}
```

**aclnnInplaceRemainderTensorTensor示例代码：**

```cpp
#include <iostream>
#include <memory>
#include <type_traits>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_remainder.h"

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
                    DeviceMemPtr& deviceAddr, TensorPtr& tensor, const char* tensorName)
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
    if (rawTensor == nullptr) {
        const char* reason = aclGetRecentErrMsg();
        LOG_PRINT("aclCreateTensor failed for %s (dtype=%d, rank=%zu, bytes=%zu). %s\n", tensorName,
                  static_cast<int>(dataType), shape.size(), size,
                  reason != nullptr && reason[0] != '\0' ? reason : "Check the shape, strides and data type.");
        return ACL_ERROR_FAILURE;
    }
    tensor.reset(rawTensor);
    return 0;
}

int main()
{
    // 初始化device和stream，退出时自动释放资源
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

    // 构造输入Tensor，计算结果将原地写回selfRef
    std::vector<int64_t> selfRefShape = {3, 3};
    std::vector<int64_t> otherShape = {3, 3};
    DeviceMemPtr selfRefDeviceAddr(nullptr, &aclrtFree);
    DeviceMemPtr otherDeviceAddr(nullptr, &aclrtFree);
    TensorPtr selfRef(nullptr, &aclDestroyTensor);
    TensorPtr other(nullptr, &aclDestroyTensor);
    std::vector<int64_t> selfRefHostData = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    std::vector<int64_t> otherHostData = {1, 1, 2, 3, 4, 5, 6, 7, 8};

    // 创建selfRef aclTensor
    ret = CreateAclTensor(selfRefHostData, selfRefShape, aclDataType::ACL_INT64, selfRefDeviceAddr, selfRef, "selfRef");
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor for selfRef failed. ERROR: %d\n", ret); return ret);
    // 创建other aclTensor
    ret = CreateAclTensor(otherHostData, otherShape, aclDataType::ACL_INT64, otherDeviceAddr, other, "other");
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor for other failed. ERROR: %d\n", ret); return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // 调用aclnnInplaceRemainderTensorTensor第一段接口
    ret = aclnnInplaceRemainderTensorTensorGetWorkspaceSize(selfRef.get(), other.get(), &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnInplaceRemainderTensorTensorGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    // 根据第一段接口计算出的workspaceSize申请device内存
    DeviceMemPtr workspaceAddr(nullptr, &aclrtFree);
    if (workspaceSize > static_cast<uint64_t>(0)) {
        void* rawWorkspaceAddr = nullptr;
        ret = aclrtMalloc(&rawWorkspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddr.reset(rawWorkspaceAddr);
    }
    // 调用aclnnInplaceRemainderTensorTensor第二段接口
    ret = aclnnInplaceRemainderTensorTensor(workspaceAddr.get(), workspaceSize, executor, stream.get());
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnInplaceRemainderTensorTensor failed. ERROR: %d\n", ret); return ret);

    // 等待stream上的计算完成后再读取结果
    ret = aclrtSynchronizeStream(stream.get());
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 将selfRef中的余数从device拷贝到host
    auto size = GetShapeSize(selfRefShape);
    std::vector<int64_t> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), selfRefDeviceAddr.get(),
                      size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %ld\n", i, resultData[i]);
    }

    return 0;
}
```
