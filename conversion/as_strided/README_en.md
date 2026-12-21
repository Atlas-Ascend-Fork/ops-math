# AsStrided

English | [简体中文](./README.md)

## Product Support Status

| Product                                                         | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                                   |    √     |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    √     |
| <term>Atlas inference products</term>                             |    √     |
| <term>Atlas training products</term>                              |    √     |

## Function Description

- Operator function: reads elements from the input tensor x according to the output shape size, stride, and storage offset storage_offset, and writes the output tensor y.

- Computation formula:

$$
out_i=input_{\text{storage\_offset}+\sum_{d=0}^{D-1}(i_d\cdot \text{strided}[d])}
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
      <td>x</td>
      <td>Input</td>
      <td>Input parameter, which is input_i in the formula.</td>
      <td>INT64, UINT64, INT32, UINT32, FLOAT, FLOAT16, INT8, UINT8, BF16, INT16, UINT16, BOOL, COMPLEX32, COMPLEX64, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>size</td>
      <td>Input</td>
      <td>Shape of the output tensor.</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>stride</td>
      <td>Input</td>
      <td>stride[d] is the stride of the input tensor along dimension d.</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
     <tr>
      <td>storage_offset</td>
      <td>Input</td>
      <td>Offset of out_i relative to the storage of the original tensor input_i.</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output parameter, which is out_i in the formula.</td>
      <td>INT64, UINT64, INT32, UINT32, FLOAT, FLOAT16, INT8, UINT8, BF16, INT16, UINT16, BOOL, COMPLEX32, COMPLEX64, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraint Description

None

## Invocation Description

| Invocation Method | Invocation Sample                                             | Description                                                                                         |
|---------|----------------------------------------------------|----------------------------------------------------------------------------------------------|
| Graph-mode invocation | [test_geir_as_strided](./examples/test_geir_as_strided.cpp)   | Invokes the as_strided operator by building a graph through the [operator IR](./op_graph/as_strided_proto.h).
| aclnn API invocation | [test_aclnn_as_strided](./examples/arch35/test_aclnn_as_strided.cpp)   | Invokes the as_strided operator through the [aclnnAsStrided](./docs/aclnnAsStrided.md) API.
