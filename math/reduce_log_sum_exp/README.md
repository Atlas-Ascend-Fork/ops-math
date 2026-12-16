# ReduceLogSumExp

## 产品支持情况

| 产品                                                                | 是否支持 |
|:------------------------------------------------------------------| :------: |
| <term>Ascend 960DT系列产品</term>                            |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                            |    √     |
| <term>Atlas A3系列产品</term>                      |    √     |
| <term>Atlas A2系列产品</term>  |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                               |    ×     |
| <term>Atlas推理系列产品</term>                                        |    √     |
| <term>Atlas训练系列产品</term>                                         |    √     |

## 功能说明

- 算子功能：返回输入tensor指定维度上的指数之和的对数。
- 计算公式：
  公式中x对应输入参数self，logsumexp(x)对应输出参数out，i为dim指定的维度，j为输入在指定维度上的元素索引。
  $$
  logsumexp(x)_i = log\sum_{j} exp(x_{ij} )
  $$

- 示例

```text
例1：
  self: [2, 3, 4]       # self_shape=[2, 3, 4];
  dim: [2]              # 指定维度dim_shape=[2], dim_data = {1, 2};
  keepDim: false
  out: [2]              # out_shape=[2];

例2：
  self: [2, 3, 4]       # self_shape=[2, 3, 4];
  dim: [2]              # 指定维度dim_shape=[2], dim_data = {1, 2};
  keepDim: true
  out: [2, 1, 1]        # out_shape=[2, 1, 1];
```

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| self | 输入 | 公式中的x，Device侧的aclTensor。shape支持0-8维，数据类型需要可转换成out数据类型（参见[互转换关系](../../docs/zh/context/conversion_relationship.md)）。支持[非连续的Tensor](../../docs/zh/context/non_contiguous_tensor.md)，[数据格式](../../docs/zh/context/data_format.md)支持ND。支持空Tensor，self为空Tensor时不进行归约计算，out的元素均填充为-INF。 | FLOAT、FLOAT16、BFLOAT16、INT32、INT64、INT16、INT8、UINT8、BOOL | ND |
| dim | 输入 | 参与计算的维度，公式中的i，Host侧的aclIntArray。取值范围为[-self.dim(), self.dim()-1]，如果dim为[]，则对所有维度做reduce。 | INT64 | - |
| keepDim | 输入 | 决定reduce轴的维度是否保留，HOST侧的BOOL常量。 | BOOL | - |
| out | 输出 | 公式中的$logsumexp(x)$，Device侧的aclTensor。shape支持0-8维。若keepDim为true，除dim指定维度上的size为1以外，其余维度的shape需要与self保持一致；若keepDim为false，reduce轴的维度不保留，其余维度shape需要与self一致。self的数据类型需要可转换成out数据类型（参见[互转换关系](../../docs/zh/context/conversion_relationship.md)）。支持[非连续的Tensor](../../docs/zh/context/non_contiguous_tensor.md)，[数据格式](../../docs/zh/context/data_format.md)支持ND。支持空Tensor，out为空Tensor时不写入数据。 | FLOAT、FLOAT16、BFLOAT16 | ND |
| workspaceSize | 输出 | 返回需要在Device侧申请的workspace大小。 | - | - |
| executor | 输出 | 返回op执行器，包含了算子计算流程。 | - | - |

- <term>Atlas推理系列产品</term>、<term>Atlas训练系列产品</term>：self数据类型支持FLOAT、FLOAT16、INT32、INT64、INT16、INT8、UINT8、BOOL，out数据类型支持FLOAT、FLOAT16。
- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>、<term>Ascend 950PR&950DT系列产品</term>：self数据类型支持FLOAT、FLOAT16、BFLOAT16、INT32、INT64、INT16、INT8、UINT8、BOOL，out数据类型支持FLOAT、FLOAT16、BFLOAT16。

## 约束说明

无

## 调用说明

| 调用方式   | 样例代码                                                                         | 说明                                                                                 |
| ---------------- |------------------------------------------------------------------------------|------------------------------------------------------------------------------------|
| aclnn接口  | [test_aclnn_logsumexp.cpp](examples/test_aclnn_logsumexp.cpp) | 通过[aclnnLogSumExp](docs/aclnnLogSumExp.md)接口方式调用ReduceLogSumExp算子。 |
