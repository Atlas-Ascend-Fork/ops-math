# MultinomialAliasDraw

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    √     |
| <term>Atlas推理系列产品</term>                             |    √     |
| <term>Atlas训练系列产品</term>                              |    √     |

## 功能说明

- 算子功能：基于MultinomialAliasSetup生成的别名表，从多项分布中采样num_samples个类别下标。

## 参数说明

<table style="table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 140px">
  <col style="width: 140px">
  <col style="width: 320px">
  <col style="width: 305px">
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
      <td>q</td>
      <td>输入</td>
      <td>别名表中的概率表，1维张量。</td>
      <td>FLOAT、DOUBLE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>j</td>
      <td>输入</td>
      <td>别名表（各类别对应的别名下标），1维张量。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>num_samples</td>
      <td>属性</td>
      <td>采样个数，必填。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>seed</td>
      <td>属性</td>
      <td>随机数种子，默认值为0。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>采样得到的类别下标。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- q与j必须为1维张量，且元素个数相同、元素个数大于0。
- num_samples必须大于0。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|--------|--------|--------|
| 图模式调用 | - | 该算子运行在AI CPU上，可通过[算子IR](./op_graph/multinomial_alias_draw_proto.h)构图方式调用。 |
