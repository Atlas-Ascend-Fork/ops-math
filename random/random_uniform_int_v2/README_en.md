# RandomUniformIntV2

English | [简体中文](./README.md)

## Product Support Status

| Product                                                               | Supported |
| :----------------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                           |    √    |
| <term>Ascend 950PR&950DT products</term>                           |    √    |
| <term>Atlas A3 products</term>                                     |    ×    |
| <term>Atlas A2 products</term>                                     |    ×    |
| <term>Atlas 200I/500 A2 inference products</term>                  |    ×    |
| <term>Atlas inference products</term>                              |    ×    |
| <term>Atlas training products</term>                               |    ×    |

## Function Description

- Operator function: returns a sequence of random integers that follow the uniform distribution. Each element of the output `y` is in the range `[min, max)`.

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
      <td>Shape of the output `y`, which must be a one-dimensional tensor.</td>
      <td>INT64, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>min</td>
      <td>Input</td>
      <td>Inclusive lower bound of the generated integers. Contains exactly one element.</td>
      <td>INT64, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>max</td>
      <td>Input</td>
      <td>Exclusive upper bound of the generated integers. Contains exactly one element and must have the same data type as `min`.</td>
      <td>INT64, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>offset</td>
      <td>Input</td>
      <td>Offset of the random sequence. Contains exactly one element. A positive value skips the corresponding offset; a negative value is treated as 0.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>seed</td>
      <td>Optional attribute</td>
      <td>Random number seed. The default value is 0.</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>seed2</td>
      <td>Optional attribute</td>
      <td>Second random number seed used to avoid seed collisions. The default value is 0.</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Generated random number sequence. Its shape is specified by `shape`, and its data type is the same as `min`.</td>
      <td>INT64, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>offset</td>
      <td>Output</td>
      <td>Updated offset of the random sequence. Contains exactly one element.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraint Description

- Elements of `shape` cannot be negative, and the output `y` described by `shape` must contain more than 0 elements.
- `min`, `max`, and the output `y` must have the same data type, and the value of `max` must be greater than `min`.
- If both `seed` and `seed2` are 0, a random seed is used. Otherwise, the specified `seed` and `seed2` are used.
- The output `offset` equals the input `offset` (or 0 if the input is negative) plus the number of elements in `y` multiplied by 256.

## Invocation Description

| Invocation Method   | Sample Code                                                                       | Description                                                                                     |
| ---------- | ------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------- |
| Graph-mode invocation | [test_geir_random_uniform_int_v2](./examples/test_geir_random_uniform_int_v2.cpp) | Invokes the RandomUniformIntV2 operator by building a graph through the [operator IR](./op_graph/random_uniform_int_v2_proto.h). |
