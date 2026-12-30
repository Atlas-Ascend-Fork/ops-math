# AddN

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                                   |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    √     |

## 功能说明

- 算子功能：对输入TensorList中的N个同shape张量执行逐元素相加求和，输出单个张量；不包含alpha、beta等缩放系数，输入张量之间不支持广播。与Add（两个张量相加）相比，本算子支持任意数量输入。

- 计算公式：

  $$
  y = x_1 + x_2 + ... + x_n
  $$

## 参数说明

<table style="table-layout: fixed; width: 820px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 190px">
  <col style="width: 260px">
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
      <td>x</td>
      <td>输入</td>
      <td>公式中的输入张量x</td>
      <td>INT32, INT64, FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>公式中的输出张量y</td>
      <td>同x</td>
      <td>ND</td>
    </tr>
        <tr>
      <td>N</td>
      <td>属性</td>
      <td>公式中的输入x的数量</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 调用说明

| 调用方式 | 调用样例                                             | 说明                                                                                         |
|---------|----------------------------------------------------|----------------------------------------------------------------------------------------------|
| 图模式调用 | [test_geir_add_n](./examples/test_geir_add_n.cpp)   | 通过[算子IR](./op_graph/add_n_proto.h)构图方式调用AddN算子                                      |
| aclnn调用 | [test_aclnn_add_n](./examples/test_aclnn_add_n.cpp) | 通过[aclnn API](./op_api/aclnn_add_n.h)方式调用AddN算子                    |
