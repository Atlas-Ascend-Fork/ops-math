# GreaterEqual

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

- 算子功能：判断输入self中的每个元素是否大于等于输入other的值，返回一个Bool类型的Tensor。

- 计算公式：
  对于入参self（x1）和other（x2），ge可以用如下数学公式表示：

  $$
  y_{i}= (x1_i >= x2_i) ? True : False
  $$

## 参数说明

<table style="table-layout: fixed; width: 820px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 190px">
  <col style="width: 260px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x1</td>
      <td>输入</td>
      <td>公式中的输入张量x1。</td>
      <td>FLOAT、FLOAT16、BFLOAT16、INT32、INT64、UINT64、INT8、UINT8、BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>公式中的输入张量x2。</td>
      <td>FLOAT、FLOAT16、BFLOAT16、INT32、INT64、UINT64、INT8、UINT8、BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>公式中的输出张量y。</td>
      <td>BOOL</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- 本表为算子内核支持的数据类型；aclnn接口支持的数据类型及类型转换规则见[aclnnGeTensor和aclnnInplaceGeTensor](./docs/aclnnGeTensor&aclnnInplaceGeTensor.md)、[aclnnGeScalar和aclnnInplaceGeScalar](./docs/aclnnGeScalar&aclnnInplaceGeScalar.md)。

## 约束说明

- x1、x2的shape需满足broadcast关系。
- GE图模式下，x1、x2的数据类型必须一致。
- 支持动态shape与动态rank。

## 调用说明

| 调用方式 | 样例代码                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn API | [test_aclnn_ge_scalar](./examples/test_aclnn_ge_scalar.cpp) | 通过[aclnnGeScalar&aclnnInplaceGeScalar](./docs/aclnnGeScalar&aclnnInplaceGeScalar.md)接口方式调用GreaterEqual算子。    |
| GE图模式 | [test_geir_greater_equal](./examples/test_geir_greater_equal.cpp) | 通过[算子IR](./op_graph/greater_equal_proto.h)构图方式调用GreaterEqual算子。 |
| aclnn调用 | [test_aclnn_ge_tensor.cpp](./examples/test_aclnn_ge_tensor.cpp) | 通过[aclnnGeTensor&aclnnInplaceGeTensor](./docs/aclnnGeTensor&aclnnInplaceGeTensor.md)接口方式调用greater_equal算子。 |
