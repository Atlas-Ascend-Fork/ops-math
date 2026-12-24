# RealDiv

English | [简体中文](./README.md)

## Product Support Status

| Product                                                         | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                             |    √     |
| <term>Ascend 950PR&950DT products</term>                       |    √     |
| <term>Atlas A3 products</term>       |    √     |
| <term>Atlas A2 products</term>       |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                       |    √     |
| <term>Atlas inference products</term>                               |    √     |
| <term>Atlas training products</term>                               |    √     |

## Function Description

- Operator function: returns the result of x1/x2 element-wise.

- Computation formula:

  $$
  y = x1 / x2
  $$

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
      <td>Input tensor x1 in the formula.</td>
      <td>FLOAT, FLOAT16, BF16, DOUBLE, UINT8, INT8,
                           UINT16, INT16, INT32, INT64, BOOL,
                           COMPLEX64, COMPLEX128</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>Input tensor x2 in the formula.</td>
      <td>Same as x1</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output tensor y in the formula.</td>
      <td>In graph mode, if x1 is BOOL, y is FLOAT. Otherwise, y has the same data type as x1.</td>
      <td>ND</td>
    </tr>
  </tbody></table>

### Data Type Range

The parameter table above lists the type sets defined by the [operator IR](./op_graph/real_div_proto.h). It does not mean that each product's AICore implementation supports every listed type or arbitrary combinations of those types.

In the current [OpDef](./op_host/real_div_def.cpp), input and output types for DAV_3510 and DAV_9201 are paired by position. The registered ND-format combinations are:

| x1 | x2 | y |
| --- | --- | --- |
| BF16 | BF16 | BF16 |
| FLOAT16 | FLOAT16 | FLOAT16 |
| FLOAT | FLOAT | FLOAT |
| INT32 | INT32 | INT32 |
| BOOL | BOOL | FLOAT |
| INT32 | INT32 | FLOAT |

In graph mode, the framework selects an implementation for the target product and installed operator package. Do not infer execution support beyond these AICore combinations from the IR type sets alone. This description does not change type support for other products or APIs. Refer to the corresponding ACLNN API documentation for its type conversion and support rules.

- In GE graph mode, `-1` represents an unknown dimension and `[-2]` represents an unknown rank.

## Constraints

- <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>: For two INT32 inputs, the RealDiv AICore kernel supports both INT32 and FLOAT outputs. In graph mode, type inference selects INT32 for this input combination.
- The shapes of x1 and x2 must satisfy the [broadcast rules](../../docs/en/context/broadcast_relationship.md).

## Invocation Description

| Invocation Method | Sample Code                                             | Description                                                                                         |
|---------|----------------------------------------------------|----------------------------------------------------------------------------------------------|
| Graph-mode invocation | [test_geir_real_div](./examples/test_geir_real_div.cpp)   | Invokes the RealDiv operator by building a graph through the [operator IR](./op_graph/real_div_proto.h)                                      |
