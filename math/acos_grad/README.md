# AcosGrad

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                       |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                       |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term>     |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    √     |
| <term>Atlas推理系列产品</term>                              |    √     |
| <term>Atlas训练系列产品</term>                              |    √     |

## 功能说明

- 算子功能：计算Acos（反余弦）算子的反向梯度。
- 算子公式：

  $$
  z_i = -1 \cdot dy_i \cdot \dfrac{1}{\sqrt{1 - y_i^2}}
  $$

  其中：

  - $y_i$ 为前向Acos算子的输入张量；
  - $dy_i$ 为上游传入的梯度；
  - $z_i$ 为对原始输入张量的梯度，等于上游梯度乘以 $-1/\sqrt{1 - y_i^2}$。

- 边界行为：当 $y_i = \pm 1$ 时，$1 - y_i^2 = 0$，$dy_i \neq 0$ 时除零结果为 $\pm\text{Inf}$（符号与 $-dy_i$ 一致），$dy_i = 0$ 时 $0/0$ 结果为NaN；超出定义域（$|y_i| > 1$）时，$1 - y_i^2 < 0$，平方根结果为NaN，结果同样为NaN。建议输入 $y$ 的值域落在 $(-1, 1)$，以避免产生Inf或NaN结果。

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
      <td>y</td>
      <td>输入</td>
      <td>前向Acos算子的输入张量。值域期望落在 [-1, 1]。</td>
      <td>FLOAT16, FLOAT, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dy</td>
      <td>输入</td>
      <td>上游传入的梯度张量，shape与dtype与y一致。</td>
      <td>FLOAT16, FLOAT, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>z</td>
      <td>输出</td>
      <td>对原始输入张量的梯度，shape与dtype与y一致。</td>
      <td>FLOAT16, FLOAT, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- y与dy的shape必须完全一致。
- y与dy的dtype必须完全一致。

## 调用说明

| 调用方式 | 调用样例                                                                | 说明                                                                                       |
| -------- | ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| 图模式调用 | [test_geir_acos_grad](./examples/test_geir_acos_grad.cpp)               | 通过 [算子IR](./op_graph/acos_grad_proto.h)构图方式调用AcosGrad算子。                   |
