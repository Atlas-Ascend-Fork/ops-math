# Minimum

English | [简体中文](./README.md)

## Product Support Status

| Product | Supported |
| ---- | :----:|
| <term>Ascend 960DT products</term> |√|
| <term>Ascend 950PR&950DT products</term> |√|
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    √     |
| <term>Atlas training products</term>                              |    √     |

## Function Description

- Operator function: returns a new tensor composed of the minimum values of the two input tensors.

- Computation formula:

$$out[i] = min(x_1[i], x_2[i])$$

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
      <td>x1</td>
      <td>Input</td>
      <td>Input parameter for the Minimum computation, which is x1 in the formula.</td>
      <td>FLOAT, FLOAT16, BFLOAT16, DOUBLE, INT8, UINT8, INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>Input parameter for the Minimum computation, which is x2 in the formula.</td>
      <td>FLOAT, FLOAT16, BFLOAT16, DOUBLE, INT8, UINT8, INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Element-wise minimum result of the tensors, which is out in the formula.</td>
      <td>FLOAT, FLOAT16, BFLOAT16, DOUBLE, INT8, UINT8, INT32, INT64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraint Description

- In GE graph mode, x1, x2 and y must have the same data type.
- Dynamic shape and dynamic rank are supported.
- On <term>Ascend 950PR&950DT products</term>, when the input is FLOAT, FLOAT16, or BFLOAT16, the special value constraints are as follows: when either input is NaN, the output is NaN (consistent with torch.minimum); ±Inf is compared according to IEEE 754. For details, see [aclnnMinimum](./docs/aclnnMinimum_en.md).

## Invocation Description

| Invocation Method   | Sample Code                                       | Description                                                                                 |
| ---------- | ---------------------------------------------- | ------------------------------------------------------------------------------------ |
| aclnn API  | [test\_aclnn\_Minimum](./examples/test_aclnn_Minimum.cpp) | Invokes the aclnnMinimum operator through the [aclnnMinimum](./docs/aclnnMinimum_en.md) API. |
| aclnn API  | [test\_aclnn\_MinN](./examples/test_aclnn_MinN.cpp) | Invokes the aclnnMinN operator through the [aclnnMinN](./docs/aclnnMinN_en.md) API. |
| GE graph mode | [test\_geir\_minimum](./examples/test_geir_minimum.cpp)   | Invokes the Minimum operator by building a graph through the [operator IR](./op_graph/minimum_proto.h). For compilation and verification, see [Compile and Run Samples](../../docs/en/context/compile_and_run_sample.md). |
