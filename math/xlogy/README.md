# Xlogy

## 产品支持情况

| 产品                                              | 是否支持 |
|:------------------------------------------------| :------: |
| <term>Ascend 960DT系列产品</term>          |    √     |
| <term>Ascend 950PR&950DT系列产品</term>          |    √     |
| <term>Atlas A3系列产品</term>    |    √     |
| <term>Atlas A2系列产品</term>    |    √     |
| <term>Atlas 200I/500 A2推理产品</term>             |    √     |
| <term>Atlas推理系列产品</term>                       |    √     |
| <term>Atlas训练系列产品</term>                       |    √     |

## 功能说明

- 算子功能：计算x1 * log(x2)，逐元素运算，支持广播。

- 计算公式：

$$out_i = \begin{cases} 0 & \text{if } x1_i = 0 \\ x1_i \cdot \ln(x2_i) & \text{otherwise} \end{cases}$$

当x2为NaN时，输出传播NaN。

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
      <td>xlogy的第一个输入，公式中的x1_i。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>xlogy的第二个输入，公式中的x2_i。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>xlogy的输出，公式中的out_i。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入x1和x2必须具有相同的数据类型。
- 最大维度数为8。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
|--------------|------|------|
| aclnn API | [test_aclnn_x_log_y_tensor](./examples/test_aclnn_x_log_y_tensor.cpp) | 通过[aclnnXLogYTensor](./docs/aclnnXLogYTensor&aclnnInplaceXLogYTensor.md)与[aclnnInplaceXLogYTensor](./docs/aclnnXLogYTensor&aclnnInplaceXLogYTensor.md)接口调用Xlogy算子。 |
| aclnn API | [test_aclnn_x_log_y_scalar_self](./examples/test_aclnn_x_log_y_scalar_self.cpp) | 通过[aclnnXLogYScalarSelf](./docs/aclnnXLogYScalarSelf.md)接口调用Xlogy算子。 |
| aclnn API | [test_aclnn_x_log_y_scalar_other](./examples/test_aclnn_x_log_y_scalar.cpp) | 通过[aclnnXLogYScalarOther](./docs/aclnnXLogYScalarOther&aclnnInplaceXLogYScalarOther.md)与[aclnnInplaceXLogYScalarOther](./docs/aclnnXLogYScalarOther&aclnnInplaceXLogYScalarOther.md)接口调用Xlogy算子。 |
| GE图模式 | [test_geir_xlogy](./examples/test_geir_xlogy.cpp) | 通过[算子IR](./op_graph/xlogy_proto.h)构图方式调用Xlogy算子。 |
