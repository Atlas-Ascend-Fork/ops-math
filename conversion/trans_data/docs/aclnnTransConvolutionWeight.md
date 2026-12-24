# aclnnTransConvolutionWeight

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：不支持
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
- <term>Atlas推理系列产品</term>：支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

需要和[aclnnCalculateConvolutionWeightSize](./aclnnCalculateConvolutionWeightSize.md)接口配套使用，用于创建一个对于Convolution算子计算性能亲和的weight Tensor。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnTransConvolutionWeightGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnTransConvolutionWeight”接口执行计算。

```cpp
aclnnStatus aclnnTransConvolutionWeightGetWorkspaceSize(
    const aclTensor* weightIn,
    bool             transposed,
    const int64_t    groups,
    aclTensor*       weightOut,
    uint64_t*        workspaceSize,
    aclOpExecutor**  executor)
```

```cpp
aclnnStatus aclnnTransConvolutionWeight(
    void*           workspace,
    uint64_t        workspaceSize,
    aclOpExecutor*  executor,
    aclrtStream     stream)
```

## aclnnTransConvolutionWeightGetWorkspaceSize

- **参数说明：**

  <table>
  <tr>
  <th style="width:211px">参数名</th>
  <th style="width:120px">输入/输出</th>
  <th style="width:266px">描述</th>
  <th style="width:308px">使用说明</th>
  <th style="width:240px">数据类型</th>
  <th style="width:110px">数据格式</th>
  <th style="width:150px">维度（shape）</th>
  <th style="width:145px">非连续Tensor</th>
  </tr>
  <tr>
  <td>weightIn（const aclTensor*）</td>
  <td>输入</td>
  <td>表示一个待处理的Convolution的weight Tensor。</td>
  <td>支持空Tensor输入；当weightIn为空Tensor时，weightOut也必须为空Tensor。</td>
  <td>FLOAT16、FLOAT32</td>
  <td>NCHW</td>
  <td>4</td>
  <td style="text-align:center">√</td>
  </tr>
  <tr>
  <td>transposed（bool）</td>
  <td>输入</td>
  <td>表明是否为转置卷积。</td>
  <td>目前仅支持设为false。</td>
  <td>BOOL</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>groups（int64_t）</td>
  <td>输入</td>
  <td>表示从输入通道到输出通道的块连接个数。</td>
  <td>取值范围为[1,65535]。</td>
  <td>INT64</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>weightOut（aclTensor*）</td>
  <td>输出</td>
  <td>表示输入weight转换为私有格式后的Tensor。</td>
  <td>支持空Tensor输出；当weightOut为空Tensor时，weightIn也必须为空Tensor。</td>
  <td>FLOAT16</td>
  <td>NCHW</td>
  <td>4</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>workspaceSize（uint64_t*）</td>
  <td>输出</td>
  <td>返回需要在Device侧申请的workspace大小。</td>
  <td>不能为空指针；空Tensor场景下返回0。</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>executor（aclOpExecutor**）</td>
  <td>输出</td>
  <td>返回op执行器，包含了算子计算流程。</td>
  <td>不能为空指针。</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  </table>

- **返回值：**

  `aclnnStatus`：返回状态码，具体参见 <a href="../../../docs/zh/context/aclnn_return_code.md">aclnn返回码</a>。

  第一段接口完成入参校验，出现以下场景时报错：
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
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>输入输出Tensor的数据类型、数据格式以及其他参数不符合预期。比如输入weightIn为非FLOAT16、FLOAT32数据类型或者非NCHW数据格式；或weightIn/weightOut空Tensor状态不一致。</td>
    </tr>
  </tbody>
  </table>

## aclnnTransConvolutionWeight

- **参数说明：**

  <table style="table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 184px">
  <col style="width: 134px">
  <col style="width: 832px">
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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnTransConvolutionWeightGetWorkspaceSize获取。</td>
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

  `aclnnStatus`：返回状态码，具体参见 <a href="../../../docs/zh/context/aclnn_return_code.md">aclnn返回码</a>。

## 约束说明

- 确定性计算：aclnnTransConvolutionWeight默认确定性实现。
- 仅支持正向Conv2D场景。
- 不支持转置卷积。
- 不支持缓存能力。
- 支持空Tensor：当weightIn与weightOut均为空Tensor时，不执行实际转换，workspaceSize返回0。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。
示例在完成权重转换后调用`aclnnConvolutionGetWorkspaceSize`和`aclnnConvolution`验证转换结果；这两个接口的参数约束和使用方式请参考CANN算子库的`aclnnConvolution`接口文档。

示例中，`transWeight`的逻辑形状沿用`weightShape`，设备内存按`transWeightSize`个FLOAT16元素分配。Conv2D的步长、填充、输出填充和膨胀率分别按高、宽设置。调用`aclnnConvolutionGetWorkspaceSize`时，`cubeMathType`取2（USE_FP16），使用FLOAT16计算。

```cpp
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_convolution.h"
#include "aclnnop/aclnn_trans_convolution_weight.h"

#define CHECK(call) do {                                              \
    const auto macroCheckStatus = (call);                             \
    if (macroCheckStatus != ACL_SUCCESS) {                            \
        std::printf("%s failed: %d\n", #call, macroCheckStatus);      \
        return macroCheckStatus;                                      \
    }                                                                 \
} while (0)

using DevicePtr = std::unique_ptr<void, decltype(&aclrtFree)>;
using ArrayPtr = std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)>;

size_t ElementCount(const std::vector<int64_t>& shape)
{
    size_t count = 1;
    for (auto dim : shape) {
        count *= static_cast<size_t>(dim);
    }
    return count;
}

ArrayPtr MakeArray(const std::vector<int64_t>& values)
{
    return ArrayPtr(aclCreateIntArray(values.data(), values.size()), aclDestroyIntArray);
}

struct Tensor {
    DevicePtr data{nullptr, aclrtFree};
    std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> handle{nullptr, aclDestroyTensor};
};

// shape描述逻辑形状，capacityBytes包含格式转换需要的补齐空间。
int CreateTensor(Tensor& tensor, const std::vector<int64_t>& shape, aclDataType dtype,
                 size_t capacityBytes, const void* src = nullptr, size_t srcBytes = 0)
{
    void* addr = nullptr;
    CHECK(aclrtMalloc(&addr, capacityBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    tensor.data.reset(addr);
    if (src != nullptr) {
        CHECK(aclrtMemcpy(addr, capacityBytes, src, srcBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    }
    std::vector<int64_t> strides(shape.size(), 1);
    for (size_t i = shape.size(); i > 1; --i) {
        strides[i - 2] = shape[i - 1] * strides[i - 1];
    }
    tensor.handle.reset(aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0,
                                        ACL_FORMAT_NCHW, shape.data(), shape.size(), addr));
    return tensor.handle ? ACL_SUCCESS : ACL_ERROR_BAD_ALLOC;
}

// 同步完成后释放本次调用的workspace。
template <typename Op>
int Execute(Op op, uint64_t bytes, aclOpExecutor* executor, aclrtStream stream)
{
    DevicePtr workspace(nullptr, aclrtFree);
    if (bytes > 0) {
        void* addr = nullptr;
        auto ret = aclrtMalloc(&addr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            // 尚未调用第二段接口，需手动释放执行器。
            aclDestroyAclOpExecutor(executor);
            return ret;
        }
        workspace.reset(addr);
    }
    // 本例未启用执行器复用，框架在第二段调用时自动释放执行器。
    CHECK(op(workspace.get(), bytes, executor, stream));
    return aclrtSynchronizeStream(stream);
}

int Run(aclrtStream stream)
{
    // 计算转换后的FLOAT16权重容量。
    constexpr int64_t batch = 1;
    constexpr int64_t inChannels = 4;
    constexpr int64_t outChannels = 2;
    constexpr int64_t inputSize = 16;
    constexpr int64_t kernelSize = 8;
    // 步长和膨胀率均为1，不填充，输入和卷积核均为正方形。
    constexpr int64_t outputSize = inputSize - kernelSize + 1;
    const std::vector<int64_t> inputShape = {batch, inChannels, inputSize, inputSize};
    const std::vector<int64_t> weightShape = {outChannels, inChannels, kernelSize, kernelSize};
    const std::vector<int64_t> biasShape = {outChannels};
    const std::vector<int64_t> outShape = {batch, outChannels, outputSize, outputSize};
    constexpr bool transposed = false;
    constexpr int64_t groups = 1;
    auto shape = MakeArray(weightShape);
    if (!shape) {
        return ACL_ERROR_BAD_ALLOC;
    }
    uint64_t transWeightSize = 0;
    CHECK(aclnnCalculateConvolutionWeightSize(shape.get(), transposed, groups, ACL_FLOAT16, &transWeightSize));

    using Element = float;
    constexpr aclDataType dtype = ACL_FLOAT;
    const Element one = 1.0f;
    const std::vector<Element> inputHostData(ElementCount(inputShape), one);
    const std::vector<Element> weightHostData(ElementCount(weightShape), one);
    const std::vector<Element> biasHostData(ElementCount(biasShape), one);
    std::vector<Element> result(ElementCount(outShape));
    const size_t inputBytes = inputHostData.size() * sizeof(Element);
    const size_t weightBytes = weightHostData.size() * sizeof(Element);
    const size_t biasBytes = biasHostData.size() * sizeof(Element);
    const size_t outBytes = result.size() * sizeof(Element);
    Tensor input;
    Tensor weight;
    Tensor bias;
    Tensor out;
    Tensor transWeight;
    CHECK(CreateTensor(input, inputShape, dtype, inputBytes, inputHostData.data(), inputBytes));
    CHECK(CreateTensor(weight, weightShape, dtype, weightBytes, weightHostData.data(), weightBytes));
    CHECK(CreateTensor(bias, biasShape, dtype, biasBytes, biasHostData.data(), biasBytes));
    CHECK(CreateTensor(out, outShape, dtype, outBytes));
    CHECK(CreateTensor(transWeight, weightShape, ACL_FLOAT16, transWeightSize * sizeof(aclFloat16)));

    // 转换权重。
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    CHECK(aclnnTransConvolutionWeightGetWorkspaceSize(weight.handle.get(), transposed, groups,
                                                      transWeight.handle.get(), &workspaceSize, &executor));
    CHECK(Execute(aclnnTransConvolutionWeight, workspaceSize, executor, stream));

    // 设置高、宽两个空间维度的参数，执行卷积。
    auto strides = MakeArray({1, 1});
    auto pads = MakeArray({0, 0});
    auto outPads = MakeArray({0, 0});
    auto dilations = MakeArray({1, 1});
    if (!strides || !pads || !outPads || !dilations) {
        return ACL_ERROR_BAD_ALLOC;
    }
    constexpr int8_t useFp16 = 2;
    CHECK(aclnnConvolutionGetWorkspaceSize(input.handle.get(), transWeight.handle.get(), bias.handle.get(),
                                          strides.get(), pads.get(), dilations.get(), transposed, outPads.get(),
                                          groups, out.handle.get(), useFp16, &workspaceSize, &executor));
    CHECK(Execute(aclnnConvolution, workspaceSize, executor, stream));

    // 拷回并打印卷积结果。
    CHECK(aclrtMemcpy(result.data(), outBytes, out.data.get(), outBytes, ACL_MEMCPY_DEVICE_TO_HOST));
    for (size_t i = 0; i < result.size(); ++i) {
        std::printf("result[%zu] is: %f\n", i, result[i]);
    }
    return ACL_SUCCESS;
}

int main()
{
    // 初始化设备和Stream。Run返回时已释放张量和设备内存。
    const int32_t deviceId = 0;
    CHECK(aclInit(nullptr));
    auto ret = aclrtSetDevice(deviceId);
    if (ret == ACL_SUCCESS) {
        aclrtStream stream = nullptr;
        ret = aclrtCreateStream(&stream);
        if (ret == ACL_SUCCESS) {
            ret = Run(stream);
            aclrtDestroyStream(stream);
        }
        aclrtResetDevice(deviceId);
    }
    aclFinalize();
    return ret;
}
```
