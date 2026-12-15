# AbsGrad

## 产品支持情况

| 产品                                              | 是否支持 |
|:------------------------------------------------| :------: |
| <term>Ascend 960DT系列产品</term>                |    √     |
| <term>Ascend 950PR&950DT系列产品</term>          |    √     |
| <term>Atlas A3系列产品</term>    |    √     |
| <term>Atlas A2系列产品</term>    |    √     |
| <term>Atlas 200I/500 A2推理产品</term>             |    ×     |
| <term>Atlas推理系列产品</term>                       |    √     |
| <term>Atlas训练系列产品</term>                       |    √     |

## 功能说明

- 算子功能：计算绝对值函数（Abs）的梯度。根据前向输入张量y和上游梯度dy，计算下游梯度z。

- 计算公式：

$$z_i=dy_i \times sign(y_i)$$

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
      <td>y</td>
      <td>输入</td>
      <td>原始Abs算子的输入，公式中的y<sub>i</sub>。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dy</td>
      <td>输入</td>
      <td>Abs算子输出的上游梯度，公式中的dy<sub>i</sub>。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>z</td>
      <td>输出</td>
      <td>Abs算子输入的下游梯度，公式中的z<sub>i</sub>。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- Atlas训练系列产品、Atlas推理系列产品：不支持BFLOAT16。

## 约束说明

- y、dy和z的数据类型需相同。
- 所有输入和输出的shape不能包含0（不支持空tensor）。

## 第三方框架兼容性

- 与TensorFlow的AbsGrad算子兼容。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|--------------|--------|------|
| 图模式调用 | [test_geir_abs_grad](./examples/test_geir_abs_grad.cpp) | 通过[算子IR](./op_graph/abs_grad_proto.h)构图方式调用AbsGrad算子。 |
