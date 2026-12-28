# Addcdiv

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

- Operator function: a tensor computation function that performs the combined multiply-divide-add operation and merges tensor division (with scaling) + tensor addition into a single operation.

- Computation formula:

$y = \mathrm{input\_data} + value \times (x1 / x2)$

## Parameter Description

The table lists AICore parameters for <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>. For aclnn data types, see the corresponding API documentation.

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
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Data Format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>input_data</td>
      <td>Input</td>
      <td>Input parameter for the addcdiv computation, which is input_data in the formula.</td>
      <td>FLOAT16, BFLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x1</td>
      <td>Input</td>
      <td>Input parameter for the addcdiv computation, which is x1 in the formula.</td>
      <td>FLOAT16, BFLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>Input parameter for the addcdiv computation, which is x2 in the formula.</td>
      <td>FLOAT16, BFLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>value</td>
      <td>Input</td>
      <td>Scaling factor value in the formula. It contains one element.</td>
      <td>FLOAT16, BFLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output parameter for the addcdiv computation, which is y in the formula.</td>
      <td>FLOAT16, BFLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- For other products, see the [operator IR](./op_graph/addcdiv_proto.h) and the corresponding API documentation.
- <term>Atlas training products</term>: BFLOAT16 is not supported.
- In GE graph mode, input_data, x1, x2 and y must have the same data type.
- The AI CPU implementation also accepts DOUBLE and INT64 inputs and allows INT32 for `value`. For INT64 inputs, divisors must be nonzero.

## Constraint Description

- On <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>, value must have the same data type as input_data or be of type FLOAT.
- The shapes of input_data, x1, and x2 must satisfy the [broadcast rules](../../docs/en/context/broadcast_relationship.md).

## Invocation Description

| Invocation Method   | Sample Code                                       | Description                                                                                 |
| ---------- | ---------------------------------------------- | ------------------------------------------------------------------------------------ |
| aclnn API  | [test\_aclnn\_addcdiv](./examples/test_aclnn_addcdiv.cpp) <br> [test\_aclnn\_Inplace\_addcdiv](./examples/test_aclnn_Inplace_addcdiv.cpp) | Invokes the Addcdiv operator through the [aclnnAddcdiv&aclnnInplaceAddcdiv](./docs/aclnnAddcdiv&aclnnInplaceAddcdiv_en.md) APIs. |
| GE graph mode | [test\_geir\_addcdiv](./examples/test_geir_addcdiv.cpp)   | Invokes the Addcdiv operator by building a graph through the [operator IR](./op_graph/addcdiv_proto.h). For compilation and verification, see [Compile and Run Samples](../../docs/en/context/compile_and_run_sample.md). |
