# FloorMod

English | [简体中文](./README.md)

## Product Support Status

| Product                                                         | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                                   |    √     |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    ×     |
| <term>Atlas training products</term>                              |    √     |

## Function Description

- Operator function: broadcasts x1 and x2 to the same shape and computes the element-wise remainder using floor division.

- Computation formula:

  $$
  y_i = x1_i - \mathrm{floor}(x1_i / x2_i) \times x2_i
  $$

- Example:

```text
x1 = [[5, 5], [5, 5]]
x2 = [[-1, -2], [-3, -4]]
y = [[0, -1], [-1, -3]]
```

## Parameter Description

The table lists AICore parameters for <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>. For aclnn data types, see the corresponding API documentation.

<table style="table-layout: fixed; width: 820px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 190px">
  <col style="width: 260px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter Name</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Data Format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x1</td>
      <td>Input</td>
      <td>Dividend x1.</td>
      <td>FLOAT16, BFLOAT16, FLOAT, INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>Divisor x2.</td>
      <td>FLOAT16, BFLOAT16, FLOAT, INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Remainder y.</td>
      <td>FLOAT16, BFLOAT16, FLOAT, INT32, INT64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- In GE graph mode, `-1` represents an unknown dimension and `[-2]` represents an unknown rank.
- In GE graph mode, x1, x2 and y must have the same data type.
- For other products, see the [operator IR](./op_graph/floor_mod_proto.h) and the corresponding API documentation.

## Constraint Description

- The shapes of x1 and x2 must satisfy the [broadcast rules](../../docs/en/context/broadcast_relationship.md).

## Invocation Description

| Invocation Method | Sample Code                                             | Description                                                                                         |
|---------|----------------------------------------------------|----------------------------------------------------------------------------------------------|
| aclnn API | [test_aclnn_remainder_scalar_tensor](./examples/test_aclnn_remainder_scalar_tensor.cpp) | Invokes the FloorMod operator through the [aclnnRemainderScalarTensor](./docs/aclnnRemainderScalarTensor_en.md) API. |
| aclnn API | [test_aclnn_inplace_remainder_tensor_scalar](./examples/test_aclnn_inplace_remainder_tensor_scalar.cpp) | Invokes the FloorMod operator through the [aclnnRemainderTensorScalar&aclnnInplaceRemainderTensorScalar](./docs/aclnnRemainderTensorScalar&aclnnInplaceRemainderTensorScalar_en.md) APIs. |
| aclnn API | [test_aclnn_inplace_remainder_tensor_tensor](./examples/test_aclnn_inplace_remainder_tensor_tensor.cpp) | Invokes the FloorMod operator through the [aclnnRemainderTensorTensor&aclnnInplaceRemainderTensorTensor](./docs/aclnnRemainderTensorTensor&aclnnInplaceRemainderTensorTensor_en.md) APIs. |
| aclnn API | [test_aclnn_remainder_tensor_scalar](./examples/test_aclnn_remainder_tensor_scalar.cpp) | Invokes the FloorMod operator through the [aclnnRemainderTensorScalar&aclnnInplaceRemainderTensorScalar](./docs/aclnnRemainderTensorScalar&aclnnInplaceRemainderTensorScalar_en.md#aclnnremaindertensorscalar) APIs. |
| aclnn API | [test_aclnn_remainder_tensor_tensor](./examples/test_aclnn_remainder_tensor_tensor.cpp) | Invokes the FloorMod operator through the [aclnnRemainderTensorTensor&aclnnInplaceRemainderTensorTensor](./docs/aclnnRemainderTensorTensor&aclnnInplaceRemainderTensorTensor_en.md#aclnnremaindertensortensor) APIs. |
| GE graph mode | - | Builds a graph using the [FloorMod operator IR](./op_graph/floor_mod_proto.h). |
