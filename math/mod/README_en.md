# Mod

English | [简体中文](./README.md)

## Product Support Status

| Product                                                     | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                            |    √     |
| <term>Ascend 950PR&950DT products</term>                      |    √     |
| <term>Atlas A3 products</term>      |    √     |
| <term>Atlas A2 products</term>       |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    √     |
| <term>Atlas training products</term>                              |    √     |

## Function Description

- Operator function: returns the remainder of x1 divided by x2.

- Computation formula:

  After x1 and x2 are broadcast into tensors of the same shape, Mod can be expressed by the following mathematical formula:

  $$
  y_{i} = x1_{i} - \mathrm{trunc}\left(\frac{x1_{i}}{x2_{i}}\right) \times x2_{i}
  $$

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
      <td>x1</td>
      <td>Input</td>
      <td>Input parameter for the mod computation, which is x1_i in the formula.</td>
      <td>DOUBLE, BFLOAT16, FLOAT16, FLOAT32, INT32, INT64, INT8, UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>Input parameter for the mod computation, which is x2_i in the formula.</td>
      <td>DOUBLE, BFLOAT16, FLOAT16, FLOAT32, INT32, INT64, INT8, UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output parameter for the mod computation, which is y_i in the formula.</td>
      <td>DOUBLE, BFLOAT16, FLOAT16, FLOAT32, INT32, INT64, INT8, UINT8</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- In GE graph mode, `-1` represents an unknown dimension and `[-2]` represents an unknown rank.
- In GE graph mode, x1, x2 and y must have the same data type. Each element of x2 must be nonzero.

## Constraint Description

- The shapes of x1 and x2 must satisfy the [broadcast rules](../../docs/en/context/broadcast_relationship.md).
- Data with more than 8 dimensions is not supported.

## Invocation Description

| Invocation Method | Sample Code  | Description  |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn API | [test_aclnn_fmod_scalar](examples/test_aclnn_fmod_scalar.cpp) | Invokes the Mod operator through the [aclnnFmodScalar](docs/aclnnFmodScalar&aclnnInplaceFmodScalar_en.md) API. |
| aclnn API | [test_aclnn_fmod_tensor](examples/test_aclnn_fmod_tensor.cpp) | Invokes the Mod operator through the [aclnnFmodTensor](docs/aclnnFmodTensor&aclnnInplaceFmodTensor_en.md) API. |
| GE graph mode | - | Builds a graph using the [Mod operator IR](op_graph/mod_proto.h). |
