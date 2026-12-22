# TruncateMod

English | [简体中文](./README.md)

## Product Support Status

| Product                                                         | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                      |    √     |
| <term>Ascend 950PR&950DT products</term>                      |    √     |
| <term>Atlas A3 products</term>      |    √     |
| <term>Atlas A2 products</term>       |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    √     |
| <term>Atlas inference products</term>                             |    √     |
| <term>Atlas training products</term>                              |    √     |

## Function Description

- Operator function: returns the remainder of x1 divided by x2.

- Computation formula:

  After input tensors x1 and x2 are broadcast into tensors of the same shape, TruncateMod can be expressed by the following mathematical formula, where trunc denotes truncation toward zero and the subscript i denotes the element index at the corresponding position of the broadcast tensors:

  $$
  y_{i} = x1_{i} - trunc \left(\frac{x1_{i}}{x2_{i}}\right) * x2_{i}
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
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Data Format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x1</td>
      <td>Input</td>
      <td>Input parameter for the TruncateMod computation, which is x1 in the formula.</td>
      <td>BFLOAT16, FLOAT16, FLOAT32, INT32, INT8, INT64, UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>Input parameter for the TruncateMod computation, which is x2 in the formula.</td>
      <td>BFLOAT16, FLOAT16, FLOAT32, INT32, INT8, INT64, UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output parameter for the TruncateMod computation, which is y in the formula.</td>
      <td>BFLOAT16, FLOAT16, FLOAT32, INT32, INT8, INT64, UINT8</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraint Description

- The data types must satisfy the data type deduction rule, and the deduced data type must be within the supported data type range.
- The shapes of x1 and x2 must satisfy the [broadcast rules](../../docs/en/context/broadcast_relationship.md#broadcast-rules).
- More than 8 dimensions are not supported.

## Invocation Description

| Invocation Method | Sample Code  | Description  |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| geir API | [test_geir_truncate_mod](examples/test_geir_truncate_mod.cpp) | Invokes the TruncateMod operator through the geir API. |
