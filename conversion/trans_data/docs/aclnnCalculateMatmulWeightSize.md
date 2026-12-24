# aclnnCalculateMatmulWeightSize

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

接口通过输出参数`weightTensorSize`返回FLOAT16或BFLOAT16权重从ND格式转换为NZ格式所需的元素个数，输入`tensorShape`保持不变。

可用的批次维度数量取决于产品，详见下方`tensorShape`的产品说明。

对于形状`tensorShape = [..., n, k]`，仅对齐最后两维。设d为输入维数，B为前d−2个批次维度大小的乘积，二维输入时B为1。Align(x, a)表示将x向上对齐到a的整数倍。对于INT8权重，请使用[aclnnCalculateMatmulWeightSizeV2](./aclnnCalculateMatmulWeightSizeV2.md)。

$$
result = B \times \mathrm{Align}(n, 16) \times \mathrm{Align}(k, 16)
$$

例如，形状为`[510, 510]`时，接口按`[512, 512]`计算，将262144写入`weightTensorSize`。

## 函数原型

```cpp
aclnnStatus aclnnCalculateMatmulWeightSize(
    const aclIntArray *tensorShape,
    uint64_t          *weightTensorSize)
```

## aclnnCalculateMatmulWeightSize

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
      <td>tensorShape（const aclIntArray*）</td>
      <td>输入</td>
      <td>ND格式的权重形状，最后两维分别为公式中的n和k。</td>
      <td>输入shape为（batch、n、k），其中batch表示批次维度，n表示单个batch权重矩阵第1维的大小，k表示单个batch权重矩阵第2维的大小。不支持空Array。</td>
      <td>INT64</td>
      <td>-</td>
      <td>2～6</td>
      <td>-</td>
    </tr>
    <tr>
      <td>weightTensorSize（uint64_t*）</td>
      <td>输出</td>
      <td>根据Matmul内部处理逻辑，计算该输入下weight需要多少个元素的数据量，公式中的result。</td>
      <td>-</td>
      <td>UINT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT系列产品</term>：tensorShape仅支持2维，即（n、k）。
<!-- end id7 -->

<!-- npu="910b,A3" id8 -->
- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：tensorShape支持2~6维，其中包含0至4个批次维度。
<!-- end id8 -->

<!-- npu="310p" id9 -->
- <term>Atlas推理系列产品</term>：tensorShape仅支持2维，即（n、k）。
<!-- end id9 -->

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  接口完成入参校验，出现以下场景时报错：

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
      <td>输入维数不符合要求、维度大小为负数或元素个数超过INT64范围。</td>
    </tr>
  </tbody>
  </table>

## 约束说明

- 当tensorShape中至少一维的大小为0，且其余输入满足要求、计算未溢出时，接口返回ACLNN_SUCCESS，weightTensorSize为0。

- 确定性计算：
  - aclnnCalculateMatmulWeightSize默认确定性实现。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

示例使用`aclFloatToFloat16`初始化FLOAT16数据。`cubeMathType`是后续`aclnnMmGetWorkspaceSize`的参数。本例选用`ALLOW_FP32_DOWN_PRECISION`，输入已是FLOAT16，因此不会转为HFLOAT32。

| 取值 | 名称 | 含义 |
| --- | --- | --- |
| 0 | KEEP_DTYPE | 保持输入精度。 |
| 1 | ALLOW_FP32_DOWN_PRECISION | 允许降低FLOAT32输入的计算精度，其他输入保持原精度。 |
| 2 | USE_FP16 | 使用FLOAT16计算，不支持BFLOAT16输入。 |
| 3 | USE_HF32 | 使用HFLOAT32计算，仅适用于FLOAT32输入。 |
| 4 | USE_FP32_ADD | 采用产品支持的高精度计算方式。 |

<!-- npu="310p" id10 -->
- <term>Atlas推理系列产品</term>：FLOAT32输入不支持模式0，模式1将FLOAT32转为FLOAT16计算。不支持模式3，模式4不做额外处理。
<!-- end id10 -->

<!-- npu="910b,A3" id11 -->
- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：对FLOAT32输入，模式1使用HFLOAT32计算，模式4在归约维度K大于2048时使用分组累加。
<!-- end id11 -->

<!-- npu="950" id12 -->
- <term>Ascend 950PR&950DT系列产品</term>：对FLOAT32输入，模式1使用HFLOAT32计算，模式4使用Vector核提高精度。
<!-- end id12 -->

```cpp
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_mm.h"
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
                                        ACL_FORMAT_ND, shape.data(), shape.size(), addr));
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
    // 计算mat2的NZ容量，按原始ND数据量拷贝。
    constexpr int64_t m = 16;
    constexpr int64_t k = 32;
    constexpr int64_t n = 16;
    const std::vector<int64_t> selfShape = {m, k};
    const std::vector<int64_t> mat2Shape = {k, n};
    const std::vector<int64_t> outShape = {m, n};
    auto shape = MakeArray(mat2Shape);
    if (!shape) {
        return ACL_ERROR_BAD_ALLOC;
    }
    uint64_t weightTensorSize = 0;
    CHECK(aclnnCalculateMatmulWeightSize(shape.get(), &weightTensorSize));

    const std::vector<aclFloat16> selfHostData(ElementCount(selfShape), aclFloatToFloat16(1.0f));
    const std::vector<aclFloat16> mat2HostData(ElementCount(mat2Shape), aclFloatToFloat16(1.0f));
    std::vector<aclFloat16> result(ElementCount(outShape));
    const size_t selfBytes = selfHostData.size() * sizeof(aclFloat16);
    const size_t outBytes = result.size() * sizeof(aclFloat16);
    Tensor self;
    Tensor mat2;
    Tensor out;
    CHECK(CreateTensor(self, selfShape, ACL_FLOAT16, selfBytes, selfHostData.data(), selfBytes));
    CHECK(CreateTensor(mat2, mat2Shape, ACL_FLOAT16, weightTensorSize * sizeof(aclFloat16),
                       mat2HostData.data(), mat2HostData.size() * sizeof(aclFloat16)));
    CHECK(CreateTensor(out, outShape, ACL_FLOAT16, outBytes));

    // 转换mat2。
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    CHECK(aclnnTransMatmulWeightGetWorkspaceSize(mat2.handle.get(), &workspaceSize, &executor));
    CHECK(Execute(aclnnTransMatmulWeight, workspaceSize, executor, stream));

    // 使用转换后的权重执行矩阵乘法。
    constexpr int8_t allowFp32DownPrecision = 1;
    CHECK(aclnnMmGetWorkspaceSize(self.handle.get(), mat2.handle.get(), out.handle.get(),
                                 allowFp32DownPrecision, &workspaceSize, &executor));
    CHECK(Execute(aclnnMm, workspaceSize, executor, stream));

    // 将FLOAT16结果转为float后打印。
    CHECK(aclrtMemcpy(result.data(), outBytes, out.data.get(), outBytes, ACL_MEMCPY_DEVICE_TO_HOST));
    for (size_t i = 0; i < result.size(); ++i) {
        std::printf("result[%zu] is: %f\n", i, aclFloat16ToFloat(result[i]));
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
