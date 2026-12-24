# MultinomialWithReplacement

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

- 算子功能：按输入x描述的多项分布采样，每行返回numsamples个类别下标。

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
      <td>x</td>
      <td>输入</td>
      <td>各类别的权重，1维或2维张量。</td>
      <td>FLOAT16、FLOAT、DOUBLE、BF16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>seed</td>
      <td>输入</td>
      <td>随机数种子，为-1且offset为0时使用随机种子。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>offset</td>
      <td>输入</td>
      <td>偏移值，用于避免种子冲突。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>numsamples</td>
      <td>属性</td>
      <td>每行采样的个数，必填。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>replacement</td>
      <td>属性</td>
      <td>是否放回采样，默认值为false。</td>
      <td>BOOL</td>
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

- x必须为1维或2维张量，元素不能为负数，且每一行元素之和必须大于0。
- numsamples必须大于等于0。
- replacement为false时，numsamples不能超过x的类别数。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|--------|--------|--------|
| 图模式调用 | - | 该算子运行在AI CPU上，可通过[算子IR](./op_graph/multinomial_with_replacement_proto.h)构图方式调用。 |
