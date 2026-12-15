# IsNegInf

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

## 功能说明

- 算子功能：判断张量中哪些元素是负无穷大，即为-inf。
- 计算公式：

  $$
  out_i=(input_i == -inf)
  $$

- 示例：
  - 若x=[9, 6, -inf]，isNegInf(x)的结果是[False, False, True]。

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
      <td>y</td>
      <td>输出</td>
      <td>待进行判断的出参，公式中的out_i。</td>
      <td>BOOL</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 调用说明

| 调用方式 | 调用样例                                             | 说明                                                                                         |
|---------|----------------------------------------------------|----------------------------------------------------------------------------------------------|
| aclnn调用 | [test_aclnn_isneginf](./examples/test_aclnn_isneginf.cpp) | 通过[aclnnIsNegInf](./docs/aclnnIsNegInf.md)接口方式调用IsNegInf算子  |
| 图模式调用 | [test_geir_is_neg_inf](./examples/test_geir_is_neg_inf.cpp) | 通过[算子IR](./op_graph/is_neg_inf_proto.h)构图方式调用IsNegInf算子。 |
