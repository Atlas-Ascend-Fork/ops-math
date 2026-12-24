# Pow

English | [简体中文](./README.md)

## Product Support Status

| Product                                                     | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                           |    √     |
| <term>Ascend 950PR&950DT products</term>                     |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term>      |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    √     |
| <term>Atlas inference products</term>                             |    √     |
| <term>Atlas training products</term>                              |    √     |

## Function Description

- Operator function: broadcasts x1 and x2 and raises each element of x1 to the corresponding power in x2.

- Computation formula:

  $$
  y_i = {x1_i}^{x2_i}
  $$

## Parameter Description

<table style="table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter Name</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Data Format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x1</td>
      <td>Input</td>
      <td>Base x1. The types of x1 and x2 must follow the <a href="../../docs/en/context/deduction_relationship.md">tensor-to-tensor type promotion rules</a>.</td>
      <td>FLOAT, FLOAT16, DOUBLE, INT16, INT32, INT64, INT8, UINT8, COMPLEX64, COMPLEX128, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>Exponent x2. The types of x1 and x2 must follow the <a href="../../docs/en/context/deduction_relationship.md">tensor-to-tensor type promotion rules</a>.</td>
      <td>FLOAT, FLOAT16, DOUBLE, INT16, INT32, INT64, INT8, UINT8, COMPLEX64, COMPLEX128, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Indicates x1 raised to the power of x2. The data type of y is inferred from x1 and x2.</td>
      <td>FLOAT, FLOAT16, DOUBLE, INT16, INT32, INT64, INT8, UINT8, COMPLEX64, COMPLEX128, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody>
  </table>

- In GE graph mode, `-1` represents an unknown dimension and `[-2]` represents an unknown rank.

## Constraint Description

- For INT32 integer computation, a timeout occurs in scenarios beyond the following ranges.

| Number of output elements after broadcasting | exponent_value|
|----|----|
|<=100000 (100 thousand) |-200000000~200000000 (200 million)|
|<=1000000 (1 million) |-20000000~20000000 (20 million)|
|<=10000000 (10 million) |-2000000~2000000 (2 million)|
|<=100000000 (100 million) |-200000~200000 (200 thousand)|
|<=1000000000 (1 billion) |-20000~20000 (20 thousand)|

- <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>: The Pow AICore kernel supports FLOAT16, BFLOAT16, FLOAT, INT8, UINT8, INT16 and INT32. Both inputs and the output must have the same data type.
- The shapes of x1 and x2 must satisfy the [broadcast rules](../../docs/en/context/broadcast_relationship.md).

## Invocation Description

| Invocation Method | Sample Code  | Description     |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn API | [test_aclnn_exp2](./examples/test_aclnn_exp2.cpp) | Computes powers of 2 through the [aclnnExp2](./docs/aclnnExp2&aclnnInplaceExp2_en.md) API. |
| aclnn API | [test_aclnn_pow_tensor_tensor](./examples/test_aclnn_pow_tensor_tensor.cpp) | Invokes the Pow operator through the [aclnnPowTensorTensor](./docs/aclnnPowTensorTensor&aclnnInplacePowTensorTensor_en.md) API. |
| aclnn API | - | Raises a scalar base to tensor exponents through [aclnnPowScalarTensor](./docs/aclnnPowScalarTensor_en.md). |
| GE graph mode | [test_geir_pow](./examples/test_geir_pow.cpp) | Invokes the Pow operator by building a graph through the [operator IR](./op_graph/pow_proto.h). |
| aclnn API | [test_aclnn_pow](./examples/test_aclnn_pow.cpp) | Invokes the Pow operator through the [aclnnPowTensorScalar&aclnnInplacePowTensorScalar](./docs/aclnnPowTensorScalar&aclnnInplacePowTensorScalar_en.md) APIs. |
