# Exponential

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

- 算子功能：输出服从指数分布的随机值，输出形状与输入x一致。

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
      <td>形状张量，决定输出y的形状。</td>
      <td>FLOAT16、FLOAT、DOUBLE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>lambda</td>
      <td>属性</td>
      <td>指数分布的率参数，默认值为1。</td>
      <td>FLOAT</td>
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
      <td>服从指数分布的随机值。</td>
      <td>FLOAT16、FLOAT、DOUBLE</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- lambda必须大于0。
- 输入x与输出y的数据类型必须一致。
- seed为0时Eigen使用随机种子，同一次运行结果不可复现。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|--------|--------|--------|
| 图模式调用 | - | 该算子运行在AI CPU上，可通过[算子IR](./op_graph/exponential_proto.h)构图方式调用。 |
