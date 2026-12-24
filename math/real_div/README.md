# RealDiv

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                             |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                       |    √     |
| <term>Atlas A3系列产品</term>       |    √     |
| <term>Atlas A2系列产品</term>       |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                       |    √     |
| <term>Atlas推理系列产品</term>                               |    √     |
| <term>Atlas训练系列产品</term>                               |    √     |

## 功能说明

- 算子功能：按元素逐个返回x1/x2的结果。

- 计算公式：

  $$
  y = x1 / x2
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
      <td>x1</td>
      <td>输入</td>
      <td>公式中的输入张量x1。</td>
      <td>FLOAT, FLOAT16, BF16, DOUBLE, UINT8, INT8,
                           UINT16, INT16, INT32, INT64, BOOL,
                           COMPLEX64, COMPLEX128</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>公式中的输入张量x2。</td>
      <td>同x1</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>公式中的输出张量y。</td>
      <td>图模式下，若x1为BOOL，则y为FLOAT；否则，y与x1的数据类型相同。</td>
      <td>ND</td>
    </tr>
  </tbody></table>

### 数据类型范围说明

上述参数表列出[算子IR](./op_graph/real_div_proto.h)定义的类型集合，不表示各产品的AICore实现支持其中的全部类型，也不表示类型可以任意组合。

本仓当前[OpDef](./op_host/real_div_def.cpp)在DAV_3510和DAV_9201架构上的输入、输出类型按同一位置配对，登记的ND格式组合如下：

| x1 | x2 | y |
| --- | --- | --- |
| BF16 | BF16 | BF16 |
| FLOAT16 | FLOAT16 | FLOAT16 |
| FLOAT | FLOAT | FLOAT |
| INT32 | INT32 | INT32 |
| BOOL | BOOL | FLOAT |
| INT32 | INT32 | FLOAT |

图模式由框架依据目标产品及已安装算子包选择实现；构图时不能仅凭IR类型集合推断上述AICore组合之外的执行能力。本说明不改变其他产品或接口的类型支持范围。ACLNN接口的类型转换与支持范围请查阅对应接口文档。

- GE图模式下支持动态shape，`-1`表示未知维度，`[-2]`表示未知rank。

## 约束说明

- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：当两个输入均为INT32时，RealDiv AICore内核支持INT32和FLOAT两种输出类型。对于这组输入，图模式自动推导的输出类型为INT32。
- x1和x2的shape需满足[广播规则](../../docs/zh/context/broadcast_relationship.md)。

## 调用说明

| 调用方式 | 样例代码                                             | 说明                                                                                         |
|---------|----------------------------------------------------|----------------------------------------------------------------------------------------------|
| 图模式调用 | [test_geir_real_div](./examples/test_geir_real_div.cpp)   | 通过[算子IR](./op_graph/real_div_proto.h)构图方式调用RealDiv算子                                      |
