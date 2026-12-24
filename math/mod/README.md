# Mod

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                            |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                      |    √     |
| <term>Atlas A3系列产品</term>      |    √     |
| <term>Atlas A2系列产品</term>       |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    √     |
| <term>Atlas训练系列产品</term>                              |    √     |

## 功能说明

- 算子功能：返回x1除以x2的余数。

- 计算公式：

  将x1和x2广播至相同shape后，Mod可以用如下数学公式表示：

  $$
  y_{i} = x1_{i} - \mathrm{trunc}\left(\frac{x1_{i}}{x2_{i}}\right) \times x2_{i}
  $$

## 参数说明

<table style="table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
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
      <td>待进行mod计算的入参，公式中的x1_i。</td>
      <td>DOUBLE、BFLOAT16、FLOAT16、FLOAT32、INT32、INT64、INT8、UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>待进行mod计算的入参，公式中的x2_i。</td>
      <td>DOUBLE、BFLOAT16、FLOAT16、FLOAT32、INT32、INT64、INT8、UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>待进行mod计算的出参，公式中的y_i。</td>
      <td>DOUBLE、BFLOAT16、FLOAT16、FLOAT32、INT32、INT64、INT8、UINT8</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- GE图模式下支持动态shape，`-1`表示未知维度，`[-2]`表示未知rank。
- GE图模式下，x1、x2和y的数据类型必须一致，x2的元素不能为0。

## 约束说明

- x1和x2的shape必须满足[广播规则](../../docs/zh/context/broadcast_relationship.md#广播规则)。
- 数据维度不支持8维以上。

## 调用说明

| 调用方式 | 样例代码  | 说明  |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn接口 | [test_aclnn_fmod_scalar](examples/test_aclnn_fmod_scalar.cpp) | 通过[aclnnFmodScalar](docs/aclnnFmodScalar&aclnnInplaceFmodScalar.md)接口方式调用Mod算子。 |
| aclnn接口 | [test_aclnn_fmod_tensor](examples/test_aclnn_fmod_tensor.cpp) | 通过[aclnnFmodTensor](docs/aclnnFmodTensor&aclnnInplaceFmodTensor.md)接口方式调用Mod算子。 |
| GE图模式 | - | 通过[算子IR](op_graph/mod_proto.h)构图方式调用Mod算子。 |
