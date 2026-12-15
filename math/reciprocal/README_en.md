# Reciprocal

English | [简体中文](./README.md)

## Product Support Status

| Product                                                         | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                                   |    √     |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |   ×    |
| <term>Atlas inference products</term>                             |    √     |
| <term>Atlas training products</term>                              |    √    |

## Function Description

- Operator function: returns a new tensor with the reciprocal of each input element.
- Computation formula:

$$
out = {\frac{1} {input}}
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
      <td>self</td>
      <td>Input</td>
      <td>Input in the formula.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out</td>
      <td>Output</td>
      <td>out in the formula.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraint Description

None

## Invocation Description

| Invocation Method | Invocation Sample                                                                   | Description                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn invocation | [test_aclnn_reciprocal](./examples/test_aclnn_reciprocal.cpp) | Invokes the Reciprocal operator through the [aclnnReciprocal&aclnnInplaceReciprocal](./docs/aclnnReciprocal&aclnnInplaceReciprocal_en.md) API. |
| Graph-mode invocation | [test_geir_reciprocal](./examples/test_geir_reciprocal.cpp) | Invokes the Reciprocal operator by building a graph through the [operator IR](./op_graph/reciprocal_proto.h). |
