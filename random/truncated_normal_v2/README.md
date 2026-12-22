# TruncatedNormalV2

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
|<term>Ascend 960DT系列产品</term> |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                         |    √     |
| <term>Atlas A3系列产品</term>     |    ×     |
| <term>Atlas A2系列产品</term> |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                              |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：返回标准正态分布经(-2, 2)范围截断后的随机数列。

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
      <td>输出张量的形状。</td>
      <td>INT64、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>offset</td>
      <td>输入</td>
      <td>偏移值。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>seed</td>
      <td>属性</td>
      <td>随机数种子。</td>
      <td>INT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>seed2</td>
      <td>属性</td>
      <td>随机数种子。</td>
      <td>INT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dtype</td>
      <td>属性</td>
      <td>可选属性，指定输出数据类型，必须与输出y的数据类型一致。支持0（FLOAT）、1（FLOAT16）、27（BF16），默认值为0。</td>
      <td>INT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>生成的随机数序列。</td>
      <td>FLOAT16、FLOAT、BF16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>offset</td>
      <td>输出</td>
      <td>记录并更新随机数生成器的状态偏移量。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- shape必须为1维的INT32或INT64张量，用于描述输出y的形状。
- 输入offset的shapeSize必须为1，数据类型为INT64。
- 输出offset的shapeSize必须为1，数据类型为INT64。
- dtype属性必须与输出y的数据类型一致；输出y支持FLOAT、FLOAT16、BF16。
- 输出y的每个元素为标准正态分布经(-2, 2)范围截断后的随机数。

## 调用说明

| 调用方式  | 样例代码                                                     | 说明                                                         |
| --------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| 图模式调用 | [test_geir_truncated_normal_v2](./examples/test_geir_truncated_normal_v2.cpp)   | 通过[算子IR](./op_graph/truncated_normal_v2_proto.h)构图方式调用TruncatedNormalV2算子。 |
