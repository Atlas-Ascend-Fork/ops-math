# ReduceProd

English | [简体中文](./README.md)

## Product Support Status

| Product                                                         | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                             |    √     |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    √     |
| <term>Atlas training products</term>                              |    √     |

## Function Description

Operator function: returns the product of all elements in the input tensor.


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
      <td>aclTensor on the Device side. [Non-contiguous Tensor](../../docs/en/context/non_contiguous_tensor.md) is supported.</td>
      <td>FLOAT16, FLOAT, DOUBLE, INT8, UINT8, INT16, INT32, INT64, BOOL, COMPLEX64, COMPLEX128, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dtype</td>
      <td>Input</td>
      <td>aclDataType on the Host side. It is the data type of the output tensor and must be the same as the data type of out.</td>
      <td>FLOAT16, FLOAT, DOUBLE, INT8, UINT8, INT16, INT32, INT64, BOOL, COMPLEX64, COMPLEX128, BFLOAT16</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>Output</td>
      <td>aclTensor on the Device side. The data type is the same as dtype, or the same as self if dtype is not passed in. [Non-contiguous Tensor](../../docs/en/context/non_contiguous_tensor.md) is supported. The output shape is (1).</td>
      <td>Same as dtype</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Atlas inference products</term>、<term>Atlas training products</term>: self, dtype, and out do not support BFLOAT16.
- When the input is an empty tensor, the output type cannot be the complex types COMPLEX64 and COMPLEX128.
## Constraint Description

None

## Invocation Description

| Invocation Method   | Sample Code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API | [test_aclnn_prod](./examples/test_aclnn_prod.cpp) | Invokes the ReduceProd operator through the [aclnnProd](docs/aclnnProd_en.md) API. |
| aclnn API | [test_aclnn_prod_dim](./examples/test_aclnn_prod_dim.cpp) | Invokes the ReduceProd operator through the [aclnnProdDim](docs/aclnnProdDim_en.md) API. |
