# Less

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                             |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    √     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    √     |

## 功能说明

- 算子功能：判断输入x1中的每个元素是否小于输入x2的值，返回一个Bool类型的Tensor。

- 计算公式：

  $$
  y_i = (x1_i < x2_i)  ?  [True] : [False]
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
      <td>DOUBLE、FLOAT、FLOAT16、BFLOAT16、INT32、UINT32、INT64、UINT64、INT16、UINT16、INT8、UINT8、BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>公式中的输入张量x2。</td>
      <td>DOUBLE、FLOAT、FLOAT16、BFLOAT16、INT32、UINT32、INT64、UINT64、INT16、UINT16、INT8、UINT8、BOOL</td>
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

- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：INT16、UINT16、UINT32类型，只有aclnn调用支持。

## 约束说明

- x1、x2的shape需满足broadcast关系。
- GE图模式下，x1、x2的数据类型必须一致。
- 支持动态shape与动态rank。
- x1、x2为INT32类型时，|x2 - x1|超过2^31的情况下精度不保证。

## 调用说明

| 调用方式 | 样例代码                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn API | [test_aclnn_lt_scalar](./examples/test_aclnn_lt_scalar.cpp) | 通过[aclnnLtScalar&aclnnInplaceLtScalar](./docs/aclnnLtScalar&aclnnInplaceLtScalar.md)接口方式调用Less算子。    |
| GE图模式 | [test_geir_less](./examples/test_geir_less.cpp)   | 通过[算子IR](./op_graph/less_proto.h)构图方式调用Less算子。 |
| aclnn调用 | [test_aclnn_inplace_lt_scalar.cpp](./examples/test_aclnn_inplace_lt_scalar.cpp) | 通过[aclnnLtScalar&aclnnInplaceLtScalar](./docs/aclnnLtScalar&aclnnInplaceLtScalar.md#aclnninplaceltscalar)接口方式调用less算子。 |
| aclnn调用 | [test_aclnn_inplace_lt_tensor.cpp](./examples/test_aclnn_inplace_lt_tensor.cpp) | 通过[aclnnLtTensor&aclnnInplaceLtTensor](./docs/aclnnLtTensor&aclnnInplaceLtTensor.md)接口方式调用less算子。 |
| aclnn调用 | [test_aclnn_lt_tensor.cpp](./examples/test_aclnn_lt_tensor.cpp) | 通过[aclnnLtTensor&aclnnInplaceLtTensor](./docs/aclnnLtTensor&aclnnInplaceLtTensor.md#aclnnlttensor)接口方式调用less算子。 |
