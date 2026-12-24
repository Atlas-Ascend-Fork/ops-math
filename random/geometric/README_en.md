# Geometric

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

- Operator function: outputs random values that follow a geometric distribution. The shape of the output is the same as that of the input x.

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
      <td>FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>p</td>
      <td>Attribute</td>
      <td>Probability of success of a single trial in a Bernoulli experiment. This attribute is required.</td>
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
      <td>Random values that follow a geometric distribution.</td>
      <td>FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraint Description

- p must be in the open interval (0, 1).
- The data types of the input x and the output y must be the same, and their data sizes (in bytes) must be the same.

## Invocation Description

| Invocation Method | Sample Code | Description |
|--------|--------|--------|
| Graph-mode invocation | - | This operator runs on AI CPU and can be invoked by building a graph through the [operator IR](./op_graph/geometric_proto.h). |
