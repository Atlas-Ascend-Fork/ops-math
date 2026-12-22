# RandomUniformIntV2

## 产品支持情况

| 产品                                                               | 是否支持 |
| :----------------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                                  |    √    |
| <term>Ascend 950PR&950DT系列产品</term>                            |    √    |
| <term>Atlas A3系列产品</term>                                      |    ×    |
| <term>Atlas A2系列产品</term>                                      |    ×    |
| <term>Atlas 200I/500 A2推理产品</term>                             |    ×    |
| <term>Atlas推理系列产品</term>                                     |    ×    |
| <term>Atlas训练系列产品</term>                                     |    ×    |

## 功能说明

- 算子功能：返回均匀分布的随机整数数列，输出`y`的元素取值范围为`[min, max)`。

## 参数说明

<table style="table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 140px">
  <col style="width: 140px">
  <col style="width: 180px">
  <col style="width: 213px">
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
      <td>shape</td>
      <td>输入</td>
      <td>输出`y`的形状，必须为一维Tensor。</td>
      <td>INT64、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>min</td>
      <td>输入</td>
      <td>生成的整数的包含下界，仅含1个元素。</td>
      <td>INT64、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>max</td>
      <td>输入</td>
      <td>生成的整数的排除上界，仅含1个元素，数据类型必须与`min`相同。</td>
      <td>INT64、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>offset</td>
      <td>输入</td>
      <td>随机数序列的偏移值，仅含1个元素；大于0时跳过相应偏移，小于0时按0处理。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>seed</td>
      <td>可选属性</td>
      <td>随机数种子，默认值为0。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>seed2</td>
      <td>可选属性</td>
      <td>第二个随机数种子，用于避免种子碰撞，默认值为0。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>生成的随机数序列，形状由`shape`指定，数据类型与`min`相同。</td>
      <td>INT64、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>offset</td>
      <td>输出</td>
      <td>更新后的随机数序列偏移值，仅含1个元素。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- `shape`的元素不能为负，且所描述的输出`y`的元素个数必须大于0。
- `min`、`max`和输出`y`的数据类型必须一致，且`max`的值必须大于`min`的值。
- `seed`和`seed2`均为0时，使用随机种子；否则使用给定的`seed`和`seed2`。
- 输出`offset`的值为输入`offset`（小于0时取0）加上输出`y`的元素个数乘以256。

## 调用说明

| 调用方式   | 样例代码                                                                       | 说明                                                                                     |
| ---------- | ------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------- |
| 图模式调用 | [test_geir_random_uniform_int_v2](./examples/test_geir_random_uniform_int_v2.cpp) | 通过[算子IR](./op_graph/random_uniform_int_v2_proto.h)构图方式调用RandomUniformIntV2算子。 |
