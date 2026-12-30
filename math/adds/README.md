# Adds

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | √ |

## 功能说明

- 算子功能：实现张量`x`与标量`value`的逐元素加法，对输入张量的每个元素加上标量值，输出结果张量；与Add（两个张量相加）相比，本算子的第二个操作数为标量。
- 计算公式：

  $$
  y_i = x_i + scalar
  $$

  其中，$x_i$表示输入张量的第i个元素，$scalar$表示标量值（对应属性`value`），$y_i$表示输出张量的第i个元素。

- 接口说明：本算子仅支持GE图模式调用；对应的aclnn接口`aclnnAdds`/`aclnnInplaceAdds`位于[add](../add/README.md)目录，额外支持标量系数`alpha`，计算公式为$out_i = self_i + alpha \times other$，其中`other`为标量；`aclnnAdds`将结果写入输出张量`out`，`aclnnInplaceAdds`将结果写回输入张量`selfRef`。

- 使用场景：深度学习模型中的标量加法操作，常见于偏置添加、常数调整等场景。

## 参数说明

<table style="table-layout: fixed; width: 1576px"><colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 200px">
<col style="width: 200px">
<col style="width: 170px">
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
    <td>x</td>
    <td>输入</td>
    <td>输入张量，对应公式中的x。支持1-8维Tensor。</td>
    <td>FLOAT16、FLOAT32、BFLOAT16、INT16、INT32、INT64</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>value</td>
    <td>属性</td>
    <td>必填标量属性，对应公式中的scalar。</td>
    <td>FLOAT</td>
    <td>-</td>
  </tr>
  <tr>
    <td>y</td>
    <td>输出</td>
    <td>输出张量，对应公式中的y。数据类型与输入张量x保持一致，shape与x一致。</td>
    <td>FLOAT16、FLOAT32、BFLOAT16、INT16、INT32、INT64</td>
    <td>ND</td>
  </tr>
</tbody></table>

## 约束说明

- **数据类型约束**：输入张量x和输出张量y的数据类型必须一致。
- **shape约束**：输出张量y的shape必须与输入张量x的shape完全一致。
- **维度约束**：输入输出张量支持1-8维。

## 调用说明

| 调用方式 | 样例代码  | 说明     |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| 图模式调用 | [test\_geir\_adds](./examples/test_geir_adds.cpp) | 通过[算子IR](./op_graph/adds_proto.h)构图方式调用Adds算子。 |
