# IsInf

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                                   |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    √     |
| <term>Atlas训练系列产品</term>                              |    ×     |
| <term>KirinX90处理器系列产品</term>                         |    √     |
| <term>Kirin9030处理器系列产品</term>                  | √ |

## 功能说明

- 算子功能：判断张量中哪些元素是无限大值，即为inf、-inf。
- 计算公式：

  $$
  out_i=(input_i == ±inf)
  $$

- 示例：
  - 若x=[9, 6, 3]，计算结果为[False, False, False]。
  - 若x=[[-3.14, inf], [2.7183, nan]]，计算结果为[[False, True], [False, False]]。
  注意：本接口仅支持FLOAT、FLOAT16、BFLOAT16浮点类型输入，整型、布尔类型不在支持范围内。

## 参数说明

<table style="table-layout: fixed; width: 920px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 290px">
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
      <td>待进行判断的入参，公式中的input_i。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>待进行判断的出参，公式中的out_i。</td>
      <td>BOOL</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- Atlas训练系列产品、Atlas推理系列产品（Ascend 310P）：不支持BFLOAT16。
- KirinX90处理器系列产品、Kirin9030处理器系列产品：不支持BFLOAT16。

## 约束说明

无

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_is_inf](./examples/test_aclnn_is_inf.cpp) | 通过[aclnnIsInf](./docs/aclnnIsInf.md)接口方式调用IsInf算子。 |
| 图模式调用 | [test_geir_is_inf](./examples/test_geir_is_inf.cpp)   | 通过[算子IR](./op_graph/is_inf_proto.h)构图方式调用IsInf算子。 |
