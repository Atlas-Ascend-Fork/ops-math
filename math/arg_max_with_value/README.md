# ArgMaxWithValue

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                             |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    √     |
| <term>Atlas训练系列产品</term>                              |    √     |

## 功能说明

算子功能：返回Tensor指定维度的最大值及其索引位置。最大值保存到out中，最大值的索引保存到indices中。如果keepdim为false，则不保留对应的轴；如果为true，则保留指定轴的维度值为1。

## 参数说明

<table style="table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>self</td>
      <td>输入</td>
      <td>待计算最大值的输入张量，支持[非连续的Tensor](../../docs/zh/context/non_contiguous_tensor.md)，支持[1, 8]维。</td>
      <td>FLOAT、FLOAT16、INT64、BOOL、BFLOAT16、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dim</td>
      <td>输入</td>
      <td>指定的维度，取值范围在[-self.dim(), self.dim())。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>keepdim</td>
      <td>输入</td>
      <td>reduce轴的维度是否保留。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>最大值输出张量，数据类型和self一致，支持[非连续的Tensor](../../docs/zh/context/non_contiguous_tensor.md)。</td>
      <td>FLOAT、FLOAT16、INT64、BOOL、BFLOAT16、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>输出</td>
      <td>最大值的索引输出张量，支持[非连续的Tensor](../../docs/zh/context/non_contiguous_tensor.md)。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Atlas推理系列产品</term>、<term>Atlas训练系列产品</term>：self、out的数据类型支持FLOAT、FLOAT16、INT64、BOOL。
- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：self、out的数据类型支持FLOAT、FLOAT16、INT64、BOOL、BFLOAT16。
- <term>Ascend 950PR&950DT系列产品</term>：self、out的数据类型支持FLOAT、FLOAT16、INT64、BOOL、BFLOAT16、INT32。
- <term>Atlas推理系列产品</term>、<term>Atlas训练系列产品</term>：indices的数据类型支持BOOL、FLOAT32、FLOAT16、INT8、INT16、UINT16、UINT8、INT32、INT64、UINT32、UINT64、DOUBLE、COMPLEX64、COMPLEX128。
- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>、<term>Ascend 950PR&950DT系列产品</term>：indices的数据类型在上述基础上增加BFLOAT16。

## 函数原型

每个算子分为[两段式接口](../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnMaxDimGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnMaxDim”接口执行计算。

- `aclnnStatus aclnnMaxDimGetWorkspaceSize(const aclTensor *self, int64_t dim, bool keepdim, aclTensor *out, aclTensor *indices, uint64_t *workspaceSize, aclOpExecutor **executor)`
- `aclnnStatus aclnnMaxDim(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)`

## aclnnMaxDimGetWorkspaceSize

- **参数说明：**

  - self(aclTensor*，计算输入)：Device侧的aclTensor。支持[非连续的Tensor](../../docs/zh/context/non_contiguous_tensor.md)，[数据格式](../../docs/zh/context/data_format.md)支持ND。支持[1, 8]维。
     * <term>Atlas推理系列产品</term>、<term>Atlas训练系列产品</term>：数据类型支持FLOAT、FLOAT16、INT64、BOOL
     * <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：数据类型支持FLOAT、FLOAT16、INT64、BOOL、BFLOAT16
     * <term>Ascend 950PR&950DT系列产品</term>：数据类型支持FLOAT、FLOAT16、INT64、BOOL、BFLOAT16、INT32

  - dim(int64_t，计算输入)：指定的维度，数据类型为INT64，取值范围在[-self.dim(), self.dim())。

  - keepdim(bool，计算输入)：reduce轴的维度是否保留，数据类型为BOOL。

  - out(aclTensor*，计算输出)：Device侧的aclTensor，且数据类型和self一致。支持[非连续的Tensor](../../docs/zh/context/non_contiguous_tensor.md)，[数据格式](../../docs/zh/context/data_format.md)支持ND。如果keepdim为false，则输出维度为self维度减1；如果keepdim为true，则输出维度等于self维度。
     * <term>Atlas推理系列产品</term>、<term>Atlas训练系列产品</term>：数据类型支持FLOAT、FLOAT16、INT64、BOOL
     * <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：数据类型支持FLOAT、FLOAT16、INT64、BOOL、BFLOAT16
     * <term>Ascend 950PR&950DT系列产品</term>：数据类型支持FLOAT、FLOAT16、INT64、BOOL、BFLOAT16、INT32

  - indices(aclTensor*，计算输出)：Device侧的aclTensor。支持[非连续的Tensor](../../docs/zh/context/non_contiguous_tensor.md)，[数据格式](../../docs/zh/context/data_format.md)支持ND。
     * <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>、<term>Ascend 950PR&950DT系列产品</term>：数据类型支持BOOL、FLOAT32、FLOAT16、INT8、INT16、UINT16、UINT8、INT32、INT64、UINT32、UINT64、DOUBLE、COMPLEX64、COMPLEX128、BFLOAT16。
     * <term>Atlas推理系列产品</term>、<term>Atlas训练系列产品</term>：数据类型支持BOOL、FLOAT32、FLOAT16、INT8、INT16、UINT16、UINT8、INT32、INT64、UINT32、UINT64、DOUBLE、COMPLEX64、COMPLEX128。

  - workspaceSize(uint64_t*，出参)：返回需要在Device侧申请的workspace大小。

  - executor(aclOpExecutor**，出参)：返回op执行器，包含了算子计算流程。

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../docs/zh/context/aclnn_return_code.md)。

```text
第一段接口完成入参校验，出现以下场景时报错：
161001 (ACLNN_ERR_PARAM_NULLPTR): 1. 传入的self、out和indices是空指针。
161002 (ACLNN_ERR_PARAM_INVALID): 1. self、out和indices数据类型不在支持的范围内。
                                  2. self、out和indices的数据格式不在支持的范围内。
                                  3. dim超出输入self的维度范围。
```

## aclnnMaxDim

- **参数说明：**

  - workspace(void*，入参)：在Device侧申请的workspace内存地址。

  - workspaceSize(uint64_t，入参)：在Device侧申请的workspace大小，由第一段接口aclnnMaxDimGetWorkspaceSize获取。

  - executor(aclOpExecutor*，入参)：op执行器，包含了算子计算流程。

  - stream(aclrtStream，入参)：指定执行任务的Stream。

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

无

## 调用说明

| 调用方式 | 样例代码                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_max_dim](./examples/test_aclnn_max_dim.cpp) | 通过[aclnnMaxDim](./docs/aclnnMaxDim.md)接口方式调用ArgMaxWithValue算子。 |
