# ReduceMin

English | [简体中文](./README.md)

This directory contains only the aclnn APIs of the ReduceMin operator. If you want to contribute the Ascend C implementation of this operator, refer to [Contribution Process](../../CONTRIBUTING_en.md).

## Product Support Status

| Product | Supported |
| :--- | :---: |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | √ |
| <term>Atlas training products</term> | √ |

- <term>Atlas inference products</term>: aclnnAminmaxDim and aclnnAminmaxAll are not supported.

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
      <td>self</td>
      <td>Input</td>
      <td>Input tensor.</td>
      <td>FLOAT, BFLOAT16, FLOAT16, DOUBLE, INT8, INT16, INT32, INT64, UINT8, BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dim</td>
      <td>Input</td>
      <td>Specifies the reduce dimensions. It is used by aclnnAmin, aclnnAminmax, and aclnnAminmaxDim.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>keepDim</td>
      <td>Input</td>
      <td>Specifies whether to retain the reduced dimensions. It is used by aclnnAmin, aclnnAminmax, and aclnnAminmaxDim.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>Output</td>
      <td>Output tensor of the minimum values. It is used by aclnnAmin and aclnnMin.</td>
      <td>FLOAT, BFLOAT16, FLOAT16, DOUBLE, INT8, INT16, INT32, INT64, UINT8, BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>minOut</td>
      <td>Output</td>
      <td>Output tensor of the minimum values. It is used by aclnnAminmax, aclnnAminmaxDim, and aclnnAminmaxAll.</td>
      <td>FLOAT, BFLOAT16, FLOAT16, DOUBLE, INT8, INT16, INT32, INT64, UINT8, BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>maxOut</td>
      <td>Output</td>
      <td>Output tensor of the maximum values. It is used by aclnnAminmax, aclnnAminmaxDim, and aclnnAminmaxAll.</td>
      <td>FLOAT, BFLOAT16, FLOAT16, DOUBLE, INT8, INT16, INT32, INT64, UINT8, BOOL</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraint Description

None
