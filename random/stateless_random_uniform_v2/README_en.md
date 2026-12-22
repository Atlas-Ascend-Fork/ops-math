# StatelessRandomUniformV2

English | [简体中文](./README.md)

## Product Support Status

| Product                                                         | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                     |     √    |
| <term>Ascend 950PR&950DT products</term>                     |     √    |
| <term>Atlas A3 products</term>    |    ×     |
| <term>Atlas A2 products</term>    |    ×     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                               |    ×     |
| <term>Atlas training products</term>                               |    ×     |

## Function Description

- Operator function: returns a random number tensor, where the random numbers are drawn from independent uniform distributions.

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
      <td>shape</td>
      <td>Input</td>
      <td>Shape of the output tensor.</td>
      <td>INT64, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>key</td>
      <td>Input</td>
      <td>Key used by the counter-based random number generation algorithm, with the shape [1].</td>
      <td>UINT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>counter</td>
      <td>Input</td>
      <td>Initial counter value used by the counter-based random number generation algorithm. It is a 1D tensor with at least 2 elements.</td>
      <td>UINT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>alg</td>
      <td>Input</td>
      <td>Algorithm used to generate random numbers.</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dtype</td>
      <td>Attribute</td>
      <td>Optional attribute that specifies the output data type. Defaults to `ge::DT_FLOAT` (0); valid values are `ge::DT_FLOAT` (0), `ge::DT_FLOAT16` (1), and `ge::DT_BF16` (27).</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Outputs random values with the specified shape.</td>
      <td>FLOAT, BF16, FLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraint Description

- alg must be a one-element tensor. Currently only RNG_ALG_AUTO_SELECT (3, automatically mapped to PHILOX) and RNG_ALG_PHILOX (1) are supported; other values return failure.

## Invocation Description

| Invocation Method | Sample Code                                                                   | Description                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn invocation | [test_aclnn_stateless_random_uniform_v2](examples/arch35/test_aclnn_stateless_random_uniform_v2.cpp) | Invokes the StatelessRandomUniformV2 operator through the [aclnnInplaceUniform](../dsa_random_uniform/docs/aclnnInplaceUniform_en.md) API. |
