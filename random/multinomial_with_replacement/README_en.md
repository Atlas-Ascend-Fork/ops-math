# MultinomialWithReplacement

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

- Operator function: samples according to the multinomial distribution described by the input x, and returns numsamples class indices for each row.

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
      <td>Weights of the classes, a 1-D or 2-D tensor.</td>
      <td>FLOAT16, FLOAT, DOUBLE, BF16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>seed</td>
      <td>Input</td>
      <td>Random number seed. A random seed is used when seed is -1 and offset is 0.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>offset</td>
      <td>Input</td>
      <td>Offset, which is used to avoid seed conflicts.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>numsamples</td>
      <td>Attribute</td>
      <td>Number of samples in each row. This attribute is required.</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>replacement</td>
      <td>Attribute</td>
      <td>Whether to sample with replacement. The default value is false.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Sampled class indices.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraint Description

- x must be a 1-D or 2-D tensor, its elements cannot be negative, and the sum of the elements in each row must be greater than 0.
- numsamples must be greater than or equal to 0.
- When replacement is false, numsamples cannot exceed the number of classes of x.

## Invocation Description

| Invocation Method | Sample Code | Description |
|--------|--------|--------|
| Graph-mode invocation | - | This operator runs on AI CPU and can be invoked by building a graph through the [operator IR](./op_graph/multinomial_with_replacement_proto.h). |
