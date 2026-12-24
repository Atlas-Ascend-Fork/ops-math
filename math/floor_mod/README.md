# FloorMod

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

- 算子功能：将x1和x2广播至相同shape后，逐元素计算向下取整除法的余数。

- 计算公式：

  $$
  y_i = x1_i - \mathrm{floor}(x1_i / x2_i) \times x2_i
  $$

- 示例：

```text
x1 = [[5, 5], [5, 5]]
x2 = [[-1, -2], [-3, -4]]
y = [[0, -1], [-1, -3]]
```

## 参数说明

下表列出<term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>的AICore参数。aclnn接口支持的数据类型见对应的接口文档。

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
      <td>被除数x1。</td>
      <td>FLOAT16、BFLOAT16、FLOAT、INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>除数x2。</td>
      <td>FLOAT16、BFLOAT16、FLOAT、INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>余数y。</td>
      <td>FLOAT16、BFLOAT16、FLOAT、INT32、INT64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- GE图模式下支持动态shape，`-1`表示未知维度，`[-2]`表示未知rank。
- GE图模式下，x1、x2和y的数据类型必须一致。
- 其他产品的参数类型请参见[算子IR](./op_graph/floor_mod_proto.h)和对应接口文档。

## 约束说明

- x1和x2的shape需满足[广播规则](../../docs/zh/context/broadcast_relationship.md)。

## 调用说明

| 调用方式 | 样例代码                                             | 说明                                                                                         |
|---------|----------------------------------------------------|----------------------------------------------------------------------------------------------|
| aclnn API | [test_aclnn_remainder_scalar_tensor](./examples/test_aclnn_remainder_scalar_tensor.cpp) | 通过[aclnnRemainderScalarTensor](./docs/aclnnRemainderScalarTensor.md)接口方式调用FloorMod算子。 |
| aclnn API | [test_aclnn_inplace_remainder_tensor_scalar](./examples/test_aclnn_inplace_remainder_tensor_scalar.cpp) | 通过[aclnnRemainderTensorScalar&aclnnInplaceRemainderTensorScalar](./docs/aclnnRemainderTensorScalar&aclnnInplaceRemainderTensorScalar.md)接口方式调用FloorMod算子。 |
| aclnn API | [test_aclnn_inplace_remainder_tensor_tensor](./examples/test_aclnn_inplace_remainder_tensor_tensor.cpp) | 通过[aclnnRemainderTensorTensor&aclnnInplaceRemainderTensorTensor](./docs/aclnnRemainderTensorTensor&aclnnInplaceRemainderTensorTensor.md)接口方式调用FloorMod算子。 |
| aclnn API | [test_aclnn_remainder_tensor_scalar](./examples/test_aclnn_remainder_tensor_scalar.cpp) | 通过[aclnnRemainderTensorScalar&aclnnInplaceRemainderTensorScalar](./docs/aclnnRemainderTensorScalar&aclnnInplaceRemainderTensorScalar.md#aclnnremaindertensorscalar)接口方式调用FloorMod算子。 |
| aclnn API | [test_aclnn_remainder_tensor_tensor](./examples/test_aclnn_remainder_tensor_tensor.cpp) | 通过[aclnnRemainderTensorTensor&aclnnInplaceRemainderTensorTensor](./docs/aclnnRemainderTensorTensor&aclnnInplaceRemainderTensorTensor.md#aclnnremaindertensortensor)接口方式调用FloorMod算子。 |
| GE图模式 | - | 通过[算子IR](./op_graph/floor_mod_proto.h)构图方式调用FloorMod算子。 |
