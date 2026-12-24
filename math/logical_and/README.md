# LogicalAnd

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

- 算子功能：对两个输入张量的对应元素执行「与逻辑」判断，输出布尔型张量（True/False）。

- 计算公式：

  $$
  y = x1 ∧ x2
  $$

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
    </tr></thead>
  <tbody>
    <tr>
      <td>x1</td>
      <td>输入</td>
      <td>待进行logical_and计算的入参，公式中的x1。</td>
      <td>BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>待进行logical_and计算的入参，公式中的x2。</td>
      <td>BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>待进行logical_and计算的出参，公式中的y。</td>
      <td>BOOL</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- 本表为算子内核支持的数据类型；aclnn接口支持的数据类型及类型转换规则见[aclnnLogicalAnd和aclnnInplaceLogicalAnd](./docs/aclnnLogicalAnd&aclnnInplaceLogicalAnd.md)。
- <term>Atlas训练系列产品</term>、<term>Atlas推理系列产品</term>：不支持BFLOAT16。

## 约束说明

- 支持动态shape与动态rank。

## 调用说明

| 调用方式 | 样例代码                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_logical_and](./examples/test_aclnn_logical_and.cpp) | 通过[aclnnLogicalAnd](./docs/aclnnLogicalAnd&aclnnInplaceLogicalAnd.md)接口方式调用LogicalAnd算子。 |
| aclnn调用 | [test_aclnn_inplace_logical_and.cpp](./examples/test_aclnn_inplace_logical_and.cpp) | 通过[aclnnLogicalAnd&aclnnInplaceLogicalAnd](./docs/aclnnLogicalAnd&aclnnInplaceLogicalAnd.md#aclnninplacelogicaland)接口方式调用logical_and算子。 |
| 图模式调用 | - | 通过[算子IR](./op_graph/logical_and_proto.h)构图方式调用LogicalAnd算子。 |
