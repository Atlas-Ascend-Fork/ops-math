# HansEncode

English | [简体中文](./README.md)

## Product Support Status

| Product | Supported |
| ---- | :----:|
| <term>Ascend 960DT products</term>                                   |    √     |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    ×     |
| <term>Atlas training products</term>                              |    ×     |

## Function Description

- Operator function: performs PDF statistics on the bytes containing the exponent bits of a tensor, performs lossless compression according to the PDF distribution statistics, and stores the compressed result in the memory on the device or offloads it to the host side.

## Parameter Description

<table class="tg" style="undefined;table-layout: fixed; width: 1300px"><colgroup>
  <col style="width: 60px">
  <col style="width: 60px">
  <col style="width: 310px">
  <col style="width: 150px">
  <col style="width: 60px">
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
      <td>input_tensor</td>
      <td>Input</td>
      <td>Indicates the input tensor to be compressed. The element count must be a multiple of 64 and greater than or equal to 32768.</td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>pdf</td>
      <td>Input/Output</td>
      <td>Indicates the probability density distribution of the bytes containing the exponent bits of input_tensor. The shape must be (1, 256). When statistic is false, the supplied distribution is used; when true, it is recomputed and written back.</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mantissa</td>
      <td>Output</td>
      <td>Indicates the output mantissa part.</td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>fixed</td>
      <td>Output</td>
      <td>Indicates the fixed-length part of the exponent bit compression of input.</td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>var</td>
      <td>Output</td>
      <td>Indicates the variable-length part of the exponent bit compression of input.</td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>statistic</td>
      <td>Optional attribute</td>
      <td><ul><li>Indicates whether to perform PDF statistics.</li><li>The default value is false.</li></ul></td>
      <td>Bool</td>
      <td>-</td>
    </tr>
    <tr>
      <td>reshuff</td>
      <td>Optional attribute</td>
      <td><ul><li>true compacts the per-core encoding results, and false preserves the per-core layout.</li><li>The default value is false. Decoding must use the same value.</li></ul></td>
      <td>Bool</td>
      <td>-</td>
    </tr>
  </tbody></table>

## Constraint Description

- mantissa, fixed, and var must have the same data type as input_tensor. pdf must have data type INT32.
- For the exact mantissa length, fixed/var capacity requirements, and product differences, see [Output capacity](./docs/aclnnHansEncode_en.md#output-capacity).

## Invocation Description

| Invocation Method | Invocation Sample                                                                   | Description                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn invocation | [test_aclnn_hans_encode](./examples/test_aclnn_hans_encode.cpp) | Invokes the HansEncode operator through the [aclnnHansEncode](./docs/aclnnHansEncode_en.md) API.    |
