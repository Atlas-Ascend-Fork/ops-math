# ClipByValue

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

- 算子功能: 将输入的所有元素限制在[clip_value_min,clip_value_max]范围内，若元素大于clip_value_max则限制为clip_value_max，若元素小于clip_value_min则限制为clip_value_min，否则等于元素本身。
- 计算公式：

$$
{y}_{i} = max(min({{x}_{i}},{clip\_value\_max}_{i}),{clip\_value\_min}_{i})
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
      <td>x</td>
      <td>输入</td>
      <td>输入张量。</td>
      <td>INT8、INT16、INT32、INT64、UINT8、UINT16、 <br>
      FLOAT16、FLOAT、DOUBLE、BOOL、BFLOAT16、COMPLEX32、COMPLEX64、COMPLEX128</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>clip_value_min</td>
      <td>输入</td>
      <td>限制元素范围的最小值。</td>
      <td>同输入张量x</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>clip_value_max</td>
      <td>输入</td>
      <td>限制元素范围的最大值。</td>
      <td>同输入张量x</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>将输入张量x裁剪后的输出张量。</td>
      <td>同输入张量x</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：仅支持FLOAT16、BFLOAT16、FLOAT、INT32、INT64。

## 约束说明

- 支持动态shape与动态rank。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式调用 | [test_geir_clip_by_value](./examples/test_geir_clip_by_value.cpp)   | 通过[算子IR](./op_graph/clip_by_value_proto.h)构图方式调用clip_by_value算子。 |
