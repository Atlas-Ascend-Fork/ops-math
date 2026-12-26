# SignBitsPack

## Applicable Products

| Product                                                         | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                       |    √     |
| <term>Ascend 950PR&950DT products</term>                       |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term>     |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                              |    √     |
| <term>Atlas training products</term>                              |    ×     |

## Description

- Operator function: extracts the non-negative flags of floating-point numbers and packs them into uint8 bytes. The flags of every 8 floating-point numbers (1 for x >= 0 and 0 for x < 0) are packed into 1 uint8 byte, where the 1st floating-point number corresponds to bit0 and the 8th corresponds to bit7 (LSB-first). It is mainly used in the 1-bit Adam optimizer scenario to compress and store sign information.
- Computation formula:

$$
b_i = \begin{cases} 1 & x_i \geq 0 \\ 0 & x_i < 0 \end{cases}
$$

$$
y_j = \sum_{k=0}^{7} b_{8j+k} \cdot 2^{k}
$$

$$
\text{out} = \mathrm{reshape}\!\left(\{y_j\},\; (\text{size},\; L\,/\,\text{size})\right)
$$

Here, $L = \lceil N / 8 \rceil$, and $N$ is the number of input elements. When $N$ is not a multiple of 8, the unused high bits of the last byte are set to 0.

Empty tensors (N=0) are supported, and the output shape is [size, 0]. Both +0 and -0 are encoded as 1. +Inf is encoded as 1, and -Inf is encoded as 0.

## Parameters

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
      <td>Floating-point tensor to be packed, 1D. The non-negative flag of each element is extracted. Non-contiguous Tensor input is automatically converted to a contiguous Tensor by the framework before execution.</td>
      <td>FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Sign bit packing result, 2D. Its shape is [size, ceil(N/8)/size], and its dtype is always uint8. Non-contiguous Tensor output is automatically converted to a contiguous Tensor by the framework before execution.</td>
      <td>UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>size</td>
      <td>Attribute</td>
      <td><ul><li>This attribute is required.</li><li>Size of the first dimension of the output.</li><li>The value must be a positive integer (size &ge; 1).</li><li>ceil(N/8) % size == 0 must be satisfied.</li></ul></td>
      <td>INT64</td>
      <td>-</td>
    </tr>
  </tbody></table>

## Constraints

- NaN is not supported, and its behavior is undefined.

## Invocation Description

| Invocation Method | Invocation Sample                                                                   | Description                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| Single-operator invocation | [test_aclnn_sign_bits_pack](./examples/test_aclnn_sign_bits_pack.cpp) | Invokes the SignBitsPack operator through the [aclnnSignBitsPack API](./docs/aclnnSignBitsPack_en.md). |
| Graph-mode invocation | - | Invokes the SignBitsPack operator by building a graph using the [operator IR](./op_graph/sign_bits_pack_proto.h). |
