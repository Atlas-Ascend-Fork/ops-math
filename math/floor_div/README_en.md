# FloorDiv

English | [简体中文](./README.md)

## Product Support Status

| Product                                                         | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                                   |    √     |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    √     |
| <term>Atlas training products</term>                              |    √     |

## Function Description

- Operator function: performs the division computation and rounds the result down.
- Computation formula:

  $$
  y_i = \mathrm{floor}(\frac{x1_i}{x2_i})
  $$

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
      <td>FLOAT16, BFLOAT16, FLOAT, INT32, INT64, INT8, UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>Divisor x2.</td>
      <td>FLOAT16, BFLOAT16, FLOAT, INT32, INT64, INT8, UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Quotient rounded down.</td>
      <td>FLOAT16, BFLOAT16, FLOAT, INT32, INT64, INT8, UINT8</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- In GE graph mode, `-1` represents an unknown dimension and `[-2]` represents an unknown rank.
- For other products, see the [operator IR](./op_graph/floor_div_proto.h) and the corresponding API documentation.
- <term>Atlas training products</term>: BFLOAT16 is not supported.

## Constraint Description

- For the AICore implementation listed above, x1, x2 and y must have the same data type.
- The shapes of x1 and x2 must satisfy the [broadcast rules](../../docs/en/context/broadcast_relationship.md).
- On <term>Ascend 950PR&950DT products</term>, the AICore kernel supports non-contiguous inputs. Each input dimension must be positive when calling host tiling directly.

## Invocation Description

| Invocation Method   | Sample Code                                       | Description                                                                                 |
| ---------- | ---------------------------------------------- | ------------------------------------------------------------------------------------ |
| aclnn API  | [test\_aclnn\_floor\_divide](./examples/test_aclnn_floor_divide.cpp) <br> [test\_aclnn\_inplace\_floor\_divide](./examples/test_aclnn_inplace_floor_divide.cpp) | Invokes the FloorDiv operator through the [aclnnFloorDivide&aclnnInplaceFloorDivide](./docs/aclnnFloorDivide&aclnnInplaceFloorDivide_en.md) APIs. |
| aclnn API      | [test\_aclnn\_floor\_divides](./examples/test_aclnn_floor_divides.cpp) <br> [test\_aclnn\_inplace\_floor\_divides](./examples/test_aclnn_inplace_floor_divides.cpp) | Invokes the FloorDiv operator through the [aclnnFloorDivides&aclnnInplaceFloorDivides](./docs/aclnnFloorDivides&aclnnInplaceFloorDivides_en.md) APIs. |
| GE graph mode | [test\_geir\_floor\_div](./examples/test_geir_floor_div.cpp)   | Invokes the FloorDiv operator by building a graph through the [operator IR](./op_graph/floor_div_proto.h). For compilation and verification, see [Compile and Run Samples](../../docs/en/context/compile_and_run_sample.md). |
