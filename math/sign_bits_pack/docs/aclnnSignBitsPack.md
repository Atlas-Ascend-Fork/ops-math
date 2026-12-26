# aclnnSignBitsPack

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
- <term>Atlas推理系列产品</term>：支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

将FLOAT16类型或者FLOAT类型输入的非负标志打包为UINT8。

- 每8个输入元素的非负标志打包为一个 `UINT8` 字节，按最低有效位优先（LSB-first）排列。组内第一个元素对应 `bit0`，第八个对应 `bit7`。
- 输入元素满足 `x >= 0` 时标志为 `1`，满足 `x < 0` 时标志为 `0`。
- 最后一组不足8个元素时，最后一个字节未使用的高位均填为 `0`。
- 正无穷（`+Inf`）编码为 `1`，负无穷（`-Inf`）编码为 `0`。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnSignBitsPackGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnSignBitsPack”接口执行计算。

```cpp
aclnnStatus aclnnSignBitsPackGetWorkspaceSize(
  const aclTensor  *self,
  int64_t           size,
  aclTensor        *out,
  uint64_t         *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnSignBitsPack(
  void             *workspace,
  uint64_t          workspaceSize,
  aclOpExecutor    *executor,
  aclrtStream       stream)
```

## aclnnSignBitsPackGetWorkspaceSize

- **参数说明**

  <table style="table-layout: fixed; width: 1500px"><colgroup>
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
      <th>维度（shape）</th>
      <th>非连续Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>self（const aclTensor*）</td>
      <td>输入</td>
      <td>表示待打包的浮点张量，提取每个元素的非负标志。</td>
      <td><li>支持空Tensor。</li><li>不支持NaN值输入。</li><li>+0和-0均视为非负（标志为1）。</li></td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>size（int64_t）</td>
      <td>输入</td>
      <td>表示reshape时输出张量的第一个维度。</td>
      <td>取值必须为正整数（size &ge; 1），且ceil(N/8)必须能被size整除。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out（aclTensor*）</td>
      <td>输出</td>
      <td>表示非负标志打包结果。每8个输入元素打包为1个UINT8，第1个输入元素对应bit0，第8个输入元素对应bit7。</td>
      <td><li>支持空Tensor。</li><li>输出第一维必须等于size。</li><li>输出总长度为ceil(N/8)，其中N为self的元素个数。</li><li>当N不是8的倍数时，最后一个字节未被输入元素占用的高位填0。该补零只影响打包结果，不改变输入Tensor。</li></td>
      <td>UINT8</td>
      <td>ND</td>
      <td>2</td>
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
  </tbody></table>

- **返回值**

    aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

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
      <td>传入的self、out、workspaceSize或executor是空指针。</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>传入的self或out的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>self的维度不是一维，或out的维度不是二维。</td>
    </tr>
    <tr>
      <td>size小于等于0，或ceil(N/8)无法被size整除。</td>
    </tr>
    <tr>
      <td>out的第一维大小不等于size。</td>
    </tr>
    <tr>
      <td>out的第二维大小不等于ceil(N/8)/size。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_CREATE_EXECUTOR</td>
      <td>561101</td>
      <td>创建内部算子执行器失败。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_NULLPTR</td>
      <td>561103</td>
      <td>内部Tensor创建、算子注册、输入连续化或输出ViewCopy失败。</td>
    </tr>
    </tbody></table>

## aclnnSignBitsPack

- **参数说明**

    <table style="table-layout: fixed; width: 1000px"><colgroup>
    <col style="width: 180px">
    <col style="width: 120px">
    <col style="width: 700px">
    </colgroup>
    <thead>
            <tr><th>参数名</th><th>输入/输出</th><th>描述</th></tr>
        </thead>
        <tbody>
            <tr><td>workspace</td><td>输入</td><td>在Device侧申请的workspace内存地址。</td></tr>
            <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnSignBitsPackGetWorkspaceSize获取。</td></tr>
            <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
            <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
        </tbody>
    </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性说明：aclnnSignBitsPack默认确定性实现。
- 输入self必须为1D（rank=1），输出out必须为2D（rank=2）。
- 类型组合固定为FLOAT16→UINT8或FLOAT→UINT8，不支持其他dtype组合。
- 属性size必须为正整数（size >= 1），且ceil(N/8)必须能被size整除。
- 输出out的第一维大小必须等于size。
- +0和-0均视为非负（标志为1）；NaN不支持，行为未定义。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_sign_bits_pack.h"

#define CHECK_RET(cond, return_expr) \
    do {                               \
        if (!(cond)) {                   \
            return_expr;                   \
        }                                \
    } while (0)

#define LOG_PRINT(message, ...)     \
    do {                              \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream) {
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); aclFinalize(); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); aclrtResetDevice(deviceId);
              aclFinalize(); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); aclrtFree(*deviceAddr);
              *deviceAddr = nullptr; return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); aclrtFree(*deviceAddr);
              *deviceAddr = nullptr; return ACL_ERROR_FAILURE);
    return 0;
}

class PendingStreamGuard {
public:
    explicit PendingStreamGuard(aclrtStream stream) noexcept : stream_(stream) {}
    PendingStreamGuard(const PendingStreamGuard&) = delete;
    PendingStreamGuard& operator=(const PendingStreamGuard&) = delete;

    void MarkSubmitted() noexcept { pending_ = true; }
    void RecordApiStatus(int status) noexcept
    {
        apiStatus_ = status;
        apiStatusKnown_ = true;
    }

    aclError Synchronize(bool fromCleanup = false) noexcept
    {
        const auto syncStatus = aclrtSynchronizeStream(stream_);
        if (syncStatus != ACL_SUCCESS) {
            // 等待失败不能确认任务已完成，继续正常析构清理并不安全。
            std::fprintf(stderr,
                         "Pending stream failed: api2_status_known=%d api2_status=%d "
                         "sync_status=%d cleanup=%d; exiting without normal cleanup\n",
                         static_cast<int>(apiStatusKnown_), apiStatus_, static_cast<int>(syncStatus),
                         static_cast<int>(fromCleanup));
            std::fflush(stderr);
            std::_Exit(EXIT_FAILURE);
        }
        pending_ = false;
        return syncStatus;
    }

    ~PendingStreamGuard() noexcept
    {
        if (pending_) {
            (void)Synchronize(true);
        }
    }

private:
    aclrtStream stream_;
    bool pending_ = false;
    bool apiStatusKnown_ = false;
    int apiStatus_ = 0;
};

int main() {
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    void* workspaceAddr = nullptr;
    std::vector<uint8_t> resultData;
    int64_t outSize = 0;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    int64_t size = 2;
    std::vector<int64_t> selfShape = {16};
    std::vector<int64_t> outShape = {2, 1};
    void* selfDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    aclTensor* self = nullptr;
    aclTensor* out = nullptr;
    std::vector<float> selfHostData = {-1.0, 2.0, -3.0, 4.0, -5.0, 6.0, -7.0, 8.0,
                                       -9.0, 10.0, -11.0, 12.0, -13.0, 14.0, -15.0, 16.0};
    std::vector<uint8_t> outHostData = {0, 0};

    ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_UINT8, &out);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);

    ret = aclnnSignBitsPackGetWorkspaceSize(self, size, out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSignBitsPackGetWorkspaceSize failed. ERROR: %d\n", ret);
              goto cleanup);

    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); goto cleanup);
    }
    {
        PendingStreamGuard pendingStream(stream);
        pendingStream.MarkSubmitted();
        ret = aclnnSignBitsPack(workspaceAddr, workspaceSize, executor, stream);
        executor = nullptr;
        pendingStream.RecordApiStatus(ret);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSignBitsPack failed. ERROR: %d\n", ret); goto cleanup);

        ret = pendingStream.Synchronize();
    }

    outSize = GetShapeSize(outShape);
    resultData.assign(outSize, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(uint8_t), outDeviceAddr,
                      outSize * sizeof(uint8_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); goto cleanup);
    // 输入交替为负数/正数，预期两个输出字节均为170（0xAA）
    for (int64_t i = 0; i < outSize; i++) {
        LOG_PRINT("result[%ld] is: %u\n", i, (unsigned int)resultData[i]);
    }

cleanup:
    if (executor != nullptr) {
        auto executorRet = aclSetAclOpExecutorRepeatable(executor);
        if (executorRet == ACL_SUCCESS) {
            executorRet = aclDestroyAclOpExecutor(executor);
        }
        if (executorRet != ACL_SUCCESS) {
            LOG_PRINT("destroy executor failed. ERROR: %d\n", executorRet);
        }
    }
    if (self != nullptr) {
        aclDestroyTensor(self);
    }
    if (out != nullptr) {
        aclDestroyTensor(out);
    }
    if (selfDeviceAddr != nullptr) {
        aclrtFree(selfDeviceAddr);
    }
    if (outDeviceAddr != nullptr) {
        aclrtFree(outDeviceAddr);
    }
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    if (stream != nullptr) {
        aclrtDestroyStream(stream);
    }
    aclrtResetDevice(deviceId);
    aclFinalize();
    return ret;
}
```
