# Exponential

English | [简体中文](./README.md)

## Product Support Status

| Product | Supported |
| ---- | :----:|
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    √     |
| <term>Atlas inference products</term>                             |    √     |
| <term>Atlas training products</term>                              |    √     |

## Function Description

- Operator function: outputs random values that follow an exponential distribution. The shape of the output is the same as that of the input x.

## Parameter Description

<table style="table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 140px">
  <col style="width: 140px">
  <col style="width: 320px">
  <col style="width: 305px">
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
      <td>x</td>
      <td>Input</td>
      <td>Shape tensor, which determines the shape of the output y.</td>
      <td>FLOAT16, FLOAT, DOUBLE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>lambda</td>
      <td>Attribute</td>
      <td>Rate parameter of the exponential distribution. The default value is 1.</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>seed</td>
      <td>Attribute</td>
      <td>Random number seed. The default value is 0.</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Random values that follow an exponential distribution.</td>
      <td>FLOAT16, FLOAT, DOUBLE</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraint Description

- lambda must be greater than 0.
- The data types of the input x and the output y must be the same.
- When seed is 0, Eigen uses a random seed, so the results of a run cannot be reproduced.

## Invocation Description

| Invocation Method | Sample Code | Description |
|--------|--------|--------|
| Graph-mode invocation | - | This operator runs on AI CPU and can be invoked by building a graph through the [operator IR](./op_graph/exponential_proto.h). |
