# Cummin

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                           |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                     |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term>     |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                     |    √     |
| <term>Atlas推理系列产品</term>                             |    √     |
| <term>Atlas训练系列产品</term>                             |    √     |

## 功能说明

- 算子功能：计算self中的累积最小值，并返回最小值以及对应的索引。

- 计算公式：

  valuesOut：

  $$
  valuesOut_{i} = min(self_{1}, self_{2}, self_{3}, ...... , self_{i})
  $$

  indicesOut：

  $$
  indicesOut_{i} = argmin(self_{1}, self_{2}, self_{3}, ...... , self_{i})
  $$

## 参数说明

<table style="table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 290px">
  <col style="width: 450px">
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
      <td>公式中的self，输入Tensor。</td>
      <td>FLOAT16、FLOAT、DOUBLE、UINT8、INT8、INT16、INT32、INT64、BOOL、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>公式中的valuesOut，x的累积最小值。</td>
      <td>FLOAT16、FLOAT、DOUBLE、UINT8、INT8、INT16、INT32、INT64、BOOL、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>argmin</td>
      <td>输出</td>
      <td>公式中的indicesOut，y应的索引。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>属性</td>
      <td>处理维度</td>
      <td>int64_t</td>
      <td>-</td>
    </tr>

  </tbody></table>

- AI CPU路径还支持UINT16、UINT32和UINT64输入，不支持BOOL输入。图模式下，索引输出名为`indices`。

## 约束说明

无

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn调用 | [test_aclnn_cummin](./examples/test_aclnn_cummin.cpp) | 通过[aclnnCummin](./docs/aclnnCummin.md)接口方式调用Cummin算子。    |
| 图模式调用 | [test_geir_cummin](./examples/test_geir_cummin.cpp) | 通过[算子IR](./op_graph/cummin_proto.h)构图调用Cummin算子。 |
