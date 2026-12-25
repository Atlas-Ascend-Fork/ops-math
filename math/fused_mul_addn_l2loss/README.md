# FusedMulAddNL2loss

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                             |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    √     |
| <term>Atlas推理系列产品</term>                             |    √     |
| <term>Atlas训练系列产品</term>                              |    √     |

## 功能说明

- 算子功能：融合标量乘加与L2 Loss计算。对输入张量逐元素执行乘加运算得到y1，同时对x1执行全量平方归约得到y2（单元素标量）。该算子为GE图融合内部算子（由 `Mul + AddN + L2Loss` 子图融合生成）。

- 计算公式：

$$
y_1 = x_1 \times x_3[0] + x_2
$$

$$
y_2 = \sum \frac{x_1^2}{2}
$$

## 参数说明

<table style="table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 310px">
  <col style="width: 212px">
  <col style="width: 100px">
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
      <td>公式中的输入张量x1，ND张量。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>公式中的输入张量x2，ND张量，shape和数据类型与x1相同。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x3</td>
      <td>输入</td>
      <td>公式中的标量输入张量x3，单元素张量，计算时仅取x3[0]，数据类型与x1相同。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y1</td>
      <td>输出</td>
      <td>公式中的输出张量y1，shape和数据类型与x1相同。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y2</td>
      <td>输出</td>
      <td>公式中的输出张量y2，为x1的L2 Loss，单元素标量（shape (1,)），数据类型与x1相同。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Atlas A3系列产品, Atlas A2系列产品, Atlas 200I/500 A2推理产品, Atlas推理系列产品, Atlas训练系列产品</term>：x1、x2、x3、y1、y2的数据类型不支持FLOAT16，只支持FLOAT。

## 约束说明

- x1、x2的shape必须一致（InferShape逐维校验，tiling校验元素数）。
- x1/x2/x3/y1/y2数据类型必须一致，仅支持FLOAT、FLOAT16。
- FLOAT16支持范围说明：kernel通路支持FLOAT16，图模式通路下不支持。
- x3为单元素标量张量（须恰有1个元素），计算时仅取x3[0]；InferShape与tiling校验元素个数，空x3拒绝。
- y2为单元素标量输出（shape (1,)），数据类型与x1相同。
- FLOAT16数据类型下，y2结果超过65504时溢出（与910b内置实现一致，为数据类型固有限制）。
- 该算子不提供aclnn接口，仅支持图模式调用。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| 图模式调用 | [test_geir_fused_mul_addn_l2loss](./examples/arch35/test_geir_fused_mul_addn_l2loss.cpp)   | 通过[算子IR](./op_graph/fused_mul_addn_l2loss_proto.h)构图方式调用FusedMulAddNL2loss算子。 |
