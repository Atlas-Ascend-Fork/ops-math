# AxpyV2

English | [简体中文](./README.md)

## Product Support Status

| Product                                           | Supported |
|----------------------------------------------|:----:|
| <term>Ascend 960DT products</term>       |  √   |
| <term>Ascend 950PR&950DT products</term>       |  √   |
| <term>Atlas A3 products</term> |  √   |
| <term>Atlas A2 products</term> |  √   |
| <term>Atlas 200I/500 A2 inference products</term>          |  √   |
| <term>Atlas inference products</term>                    |  √   |
| <term>Atlas training products</term>                    |  √   |

## Function Description

- Operator function: multiplies each element in the source operand by the corresponding element in a tensor, and then adds the product to the corresponding element in the destination operand.

- Computation formula:

$out_i=self_i + alpha_i × other_i$

- Broadcasting is supported. For the rules, see [broadcast relationship](../../docs/en/context/broadcast_relationship.md).
- When the data type is BOOL, bitwise computation is used: $y = x1 | (x2 \& alpha)$.

## Parameter Description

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
      <td>Input tensor self_i in the formula.</td>
      <td>FLOAT16, BFLOAT16, FLOAT, INT32, UINT8, INT8, INT64, BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>Input tensor other_i in the formula.</td>
      <td>FLOAT16, BFLOAT16, FLOAT, INT32, UINT8, INT8, INT64, BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>alpha</td>
      <td>Input</td>
      <td>Input tensor alpha_i in the formula.</td>
      <td>FLOAT16, BFLOAT16, FLOAT, INT32, UINT8, INT8, INT64, BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output tensor out_i in the formula.</td>
      <td>FLOAT16, BFLOAT16, FLOAT, INT32, UINT8, INT8, INT64, BOOL</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraint Description

- The data types of x1, x2, alpha and y must be identical.
- The shapes of x1 and x2 must comply with the [broadcast rules](../../docs/en/context/broadcast_relationship.md); y has the broadcast shape of x1 and x2. The shape of alpha must be broadcastable to y without changing the shape of y.

## Invocation Description

| Invocation Method | Sample Code                                             | Description                                                                                         |
|---------|----------------------------------------------------|----------------------------------------------------------------------------------------------|
| Graph-mode invocation | [test_geir_axpy_v2](./examples/test_geir_axpy_v2.cpp)   | Invokes the AxpyV2 operator by building a graph through the [operator IR](./op_graph/axpy_v2_proto.h) |
