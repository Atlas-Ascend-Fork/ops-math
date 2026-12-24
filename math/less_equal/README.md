# LessEqual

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

- 算子功能：判断输入self中的元素值是否小于等于other的值，并将self的每个元素的值与other值的比较结果写入out中。
- 计算公式：

  $$
  out_i = (self_i <= other) ? [True] : [False]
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
      <td>公式中的输入张量self_i。</td>
      <td>FLOAT、FLOAT16、BFLOAT16、INT32、INT64、UINT64、UINT8、INT8、BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>公式中的输入张量other。</td>
      <td>FLOAT、FLOAT16、BFLOAT16、INT32、INT64、UINT64、UINT8、INT8、BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>公式中的输出张量out_i。</td>
      <td>BOOL</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- 本表为算子内核支持的数据类型；aclnn接口支持的数据类型及类型转换规则见[aclnnLeTensor和aclnnInplaceLeTensor](./docs/aclnnLeTensor&aclnnInplaceLeTensor.md)、[aclnnLeScalar和aclnnInplaceLeScalar](./docs/aclnnLeScalar&aclnnInplaceLeScalar.md)。

## 约束说明

- x1、x2的shape需满足broadcast关系。
- GE图模式下，x1、x2的数据类型必须一致。
- 支持动态shape与动态rank。
- x1、x2为INT32类型时，|x2 - x1|超过2^31的情况下精度不保证。

## 调用说明

| 调用方式 | 样例代码                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn API | [test_aclnn_le_scalar](./examples/test_aclnn_le_scalar.cpp) | 通过[aclnnLeScalar&aclnnInplaceLeScalar](./docs/aclnnLeScalar&aclnnInplaceLeScalar.md)接口方式调用LessEqual算子。    |
| GE图模式 | - | 通过[算子IR](./op_graph/less_equal_proto.h)构图方式调用LessEqual算子。 |
| aclnn API | [test_aclnn_inplace_le_scalar.cpp](./examples/test_aclnn_inplace_le_scalar.cpp) | 通过[aclnnLeScalar&aclnnInplaceLeScalar](./docs/aclnnLeScalar&aclnnInplaceLeScalar.md#aclnninplacelescalar)接口方式调用less_equal算子。 |
| aclnn API | [test_aclnn_inplace_le_tensor.cpp](./examples/test_aclnn_inplace_le_tensor.cpp) | 通过[aclnnLeTensor&aclnnInplaceLeTensor](./docs/aclnnLeTensor&aclnnInplaceLeTensor.md)接口方式调用less_equal算子。 |
| aclnn API | [test_aclnn_le_tensor.cpp](./examples/test_aclnn_le_tensor.cpp) | 通过[aclnnLeTensor&aclnnInplaceLeTensor](./docs/aclnnLeTensor&aclnnInplaceLeTensor.md#aclnnletensor)接口方式调用less_equal算子。 |
