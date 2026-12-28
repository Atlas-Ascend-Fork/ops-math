# Addcmul

English | [简体中文](./README.md)

## Product Support Status

| Product                                                         | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                             |    √     |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    ×     |
| <term>Atlas training products</term>                              |    √     |

## Function Description

- Operator function: a tensor computation function that performs the combined multiply and add operation and merges tensor multiplication (with scaling) + tensor addition into a single operation.

- Computation formula:

$y = input\_data + value × x1 × x2$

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
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Data Format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>input_data</td>
      <td>Input</td>
      <td>Input parameter for the addcmul computation, which is input_data in the formula.</td>
      <td>FLOAT16, BFLOAT16, FLOAT, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x1</td>
      <td>Input</td>
      <td>Input parameter for the addcmul computation, which is x1 in the formula.</td>
      <td>FLOAT16, BFLOAT16, FLOAT, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>Input parameter for the addcmul computation, which is x2 in the formula.</td>
      <td>FLOAT16, BFLOAT16, FLOAT, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>value</td>
      <td>Input</td>
      <td>Input parameter for the addcmul computation, which is value in the formula.</td>
      <td>FLOAT16, BFLOAT16, FLOAT, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output parameter for the addcmul computation, which is y in the formula.</td>
      <td>FLOAT16, BFLOAT16, FLOAT, INT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- Atlas training products and Atlas inference products: BFLOAT16 is not supported.
- The AI CPU implementation also accepts DOUBLE, INT8, UINT8, and INT64 inputs. The type of `value` must match `input_data`.

## Constraint Description

None

## Invocation Description

| Invocation Method   | Sample Code                                       | Description                                                                                 |
| ---------- | ---------------------------------------------- | ------------------------------------------------------------------------------------ |
| aclnn API  | [test\_aclnn\_addcmul](./examples/test_aclnn_addcmul.cpp) <br> [test\_aclnn\_inplace\_addcmul](./examples/test_aclnn_inplace_addcmul.cpp) | Invokes the Addcmul operator through the [aclnnAddcmul&aclnnInplaceAddcmul](./docs/aclnnAddcmul&aclnnInplaceAddcmul_en.md) APIs. |
| GE graph mode | [test\_geir\_addcmul](./examples/test_geir_addcmul.cpp)   | Invokes the Addcmul operator by building a graph through the [operator IR](./op_graph/addcmul_proto.h). For compilation and verification, see [Compile and Run Samples](../../docs/en/context/compile_and_run_sample.md). |
