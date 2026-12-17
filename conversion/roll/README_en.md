# Roll

English | [简体中文](./README.md)

This directory contains only the ACLNN API corresponding to the Roll operator. If you want to contribute the Ascend C implementation of this operator, refer to the [contribution process](../../CONTRIBUTING_en.md).

## Product Support Status

| Product | Supported |
| :--- | :---: |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | √ |
| <term>Atlas training products</term> | √ |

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
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>Input</td>
      <td>Raw input data.</td>
      <td>BFLOAT16, FLOAT16, FLOAT32, INT8, UINT8, INT32, INT64, UINT32, BOOL, INT16, COMPLEX64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>shifts</td>
      <td>Input</td>
      <td>Specifies the number of positions to roll along each dimension.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dims</td>
      <td>Input</td>
      <td>Specifies the dimensions along which to roll.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>Output</td>
      <td>Output data after rolling.</td>
      <td>BFLOAT16, FLOAT16, FLOAT32, INT8, UINT8, INT32, INT64, UINT32, BOOL, INT16, COMPLEX64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Ascend 950PR&950DT products</term>: x and out do not support INT16.

## Constraint Description

None
