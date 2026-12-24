# Pow

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                           |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                     |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term>      |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    √     |
| <term>Atlas推理系列产品</term>                             |    √     |
| <term>Atlas训练系列产品</term>                              |    √     |

## 功能说明

- 算子功能：以x1为底数、x2为指数，广播后逐元素计算幂。

- 计算公式：

  $$
  y_i = {x1_i}^{x2_i}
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
      <th>输入/输出</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x1</td>
      <td>输入</td>
      <td>表示底数。数据类型与x2满足<a href ="../../docs/zh/context/deduction_relationship.md">Tensor与Tensor互推导关系</a>。</td>
      <td>FLOAT、FLOAT16、DOUBLE、INT16、INT32、INT64、INT8、UINT8、COMPLEX64、COMPLEX128、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>表示指数。数据类型与x1满足<a href ="../../docs/zh/context/deduction_relationship.md">Tensor与Tensor互推导关系</a>。</td>
      <td>FLOAT、FLOAT16、DOUBLE、INT16、INT32、INT64、INT8、UINT8、COMPLEX64、COMPLEX128、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>表示x1的x2次幂，数据类型由x1和x2推导得到。</td>
      <td>FLOAT、FLOAT16、DOUBLE、INT16、INT32、INT64、INT8、UINT8、COMPLEX64、COMPLEX128、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody>
  </table>

- GE图模式下支持动态shape，`-1`表示未知维度，`[-2]`表示未知rank。

## 约束说明

- INT32整型计算在如下范围以外的场景，会出现超时。

| 广播后的输出元素个数 | exponent_value|
|----|----|
|<=100000（十万） |-200000000~200000000(两亿)|
|<=1000000（百万） |-20000000~20000000(两千万)|
|<=10000000（千万） |-2000000~2000000(两百万)|
|<=100000000（亿） |-200000~200000(二十万)|
|<=1000000000（十亿） |-20000~20000(两万)|

- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：Pow AICore Kernel支持FLOAT16、BFLOAT16、FLOAT、INT8、UINT8、INT16和INT32，且两个输入与输出的数据类型须相同。
- x1和x2的shape需满足[广播规则](../../docs/zh/context/broadcast_relationship.md)。

## 调用说明

| 调用方式 | 样例代码  | 说明     |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn API | [test_aclnn_exp2](./examples/test_aclnn_exp2.cpp) | 通过[aclnnExp2](./docs/aclnnExp2&aclnnInplaceExp2.md)接口计算以2为底的幂。 |
| aclnn API | [test_aclnn_pow_tensor_tensor](./examples/test_aclnn_pow_tensor_tensor.cpp) | 通过[aclnnPowTensorTensor](./docs/aclnnPowTensorTensor&aclnnInplacePowTensorTensor.md)接口方式调用Pow算子。 |
| aclnn API | - | 通过[aclnnPowScalarTensor](./docs/aclnnPowScalarTensor.md)接口计算标量底数与张量指数的幂。 |
| GE图模式 | [test_geir_pow](./examples/test_geir_pow.cpp) | 通过[算子IR](./op_graph/pow_proto.h)构图方式调用Pow算子。 |
| aclnn API | [test_aclnn_pow](./examples/test_aclnn_pow.cpp) | 通过[aclnnPowTensorScalar&aclnnInplacePowTensorScalar](./docs/aclnnPowTensorScalar&aclnnInplacePowTensorScalar.md)接口方式调用Pow算子。 |
