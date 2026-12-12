# ConfusionTransposeD

English | [简体中文](./README.md)

## Product Support Status

| Product | Supported |
| ---- | :----:|
| <term>Ascend 960DT products</term> | √ |
|<term>Ascend 950PR&950DT products</term>|√|

## Function Description

- Operator function: fuses the reshape and transpose operations.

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
      <td>x</td>
      <td>Input</td>
      <td>Input tensor.</td>
      <td>INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32, UINT64, FLOAT16, FLOAT, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output tensor.</td>
      <td>Same as the input x.</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>perm</td>
      <td>Attribute</td>
      <td>Index of the axis before transposition corresponding to each axis after transposition.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>shape</td>
      <td>Attribute</td>
      <td>Shape after reshape.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>transpose_first</td>
      <td>Attribute</td>
      <td>Determines whether the transpose operation is performed first.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody></table>

## Constraint Description

- The input and output ranks and the length of the shape attribute must be between 1 and 8.
- Each entry in perm must be unique and in the range [0, len(perm) - 1]. When transpose_first is true, len(perm) must equal the rank of x. When false, it must equal len(shape).
- The product of the entries in shape must equal the number of elements in x. The output shape is shape when transpose_first is true, or shape reordered by perm when false.

## Invocation Description

| Invocation Method | Sample Code                                                                   | Description                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn API | [test_aclnn_confusion_transpose.cpp](examples/arch35/test_aclnn_confusion_transpose.cpp) | Invokes the ConfusionTransposeD operator through the [aclnnConfusionTranspose](./docs/aclnnConfusionTranspose_en.md) API. |
| GE graph mode | - | See the [ConfusionTransposeD IR definition](op_graph/confusion_transpose_d_proto.h). |
