# TruncatedNormalV2

English | [简体中文](./README.md)

## Product Support Status

| Product                                                         | Supported |
| :----------------------------------------------------------- | :------: |
|<term>Ascend 960DT products</term> |    √     |
| <term>Ascend 950PR&950DT products</term>                         |    √     |
| <term>Atlas A3 products</term>     |    ×     |
| <term>Atlas A2 products</term> |    ×     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                              |    ×     |
| <term>Atlas training products</term>                              |    ×     |

## Function Description

- Operator function: returns a sequence of random numbers from a standard normal distribution truncated to the range (-2, 2).

## Parameter Description

<table style="table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 140px">
  <col style="width: 140px">
  <col style="width: 180px">
  <col style="width: 213px">
  <col style="width: 100px">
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
      <td>shape</td>
      <td>Input</td>
      <td>Shape of the output tensor.</td>
      <td>INT64, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>offset</td>
      <td>Input</td>
      <td>Offset value.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>seed</td>
      <td>Attribute</td>
      <td>Random number seed.</td>
      <td>INT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>seed2</td>
      <td>Attribute</td>
      <td>Random number seed.</td>
      <td>INT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dtype</td>
      <td>Attribute</td>
      <td>Optional attribute that specifies the data type of the output. It must match the data type of output y. Valid values are 0 (FLOAT), 1 (FLOAT16), and 27 (BF16); the default is 0.</td>
      <td>INT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Generated random number sequence.</td>
      <td>FLOAT16, FLOAT, BF16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>offset</td>
      <td>Output</td>
      <td>Records and updates the state offset of the random number generator.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraint Description

- shape must be a 1-D INT32 or INT64 tensor that describes the shape of y.
- The shapeSize of the input offset must be 1 and its data type must be INT64.
- The shapeSize of the output offset must be 1 and its data type must be INT64.
- The dtype attribute must match the data type of output y; output y supports FLOAT, FLOAT16, and BF16.
- Each element of output y is a standard normal random number truncated to the range (-2, 2).

## Invocation Description

| Invocation Method  | Sample Code                                                     | Description                                                         |
| --------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| Graph-mode invocation | [test_geir_truncated_normal_v2](./examples/test_geir_truncated_normal_v2.cpp)   | Invokes the TruncatedNormalV2 operator by building a graph through the [operator IR](./op_graph/truncated_normal_v2_proto.h). |
