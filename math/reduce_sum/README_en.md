# ReduceSumOp

## Applicable Products

| Product                                                         | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                             |    √     |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    √     |
| <term>Atlas training products</term>                              |    √     |

## Description

Operator function: returns the sum of each row of the input tensor over the given dimensions. When dtype is BOOL, a logical OR (ReduceAny) operation is performed; when self is BOOL and dtype is INT64, the output is the number of True values.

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
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>self</td>
      <td>Input</td>
      <td>aclTensor on the device. The shape supports 0-8 dimensions, and [Non-contiguous tensors](../../docs/en/context/non_contiguous_tensor.md) are supported.</td>
      <td>FLOAT16, FLOAT32, INT8, INT16, INT32, INT64, UINT8, BOOL, DOUBLE, COMPLEX64, COMPLEX128, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dims</td>
      <td>Input</td>
      <td>aclIntArray on the host. It specifies the reduce dimensions. The value range is [-self.dim(), self.dim()-1]. When self is a 0-dimensional scalar, it is treated as 1-dimensional, and the value range is [-1, 0].</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>keepDims</td>
      <td>Input</td>
      <td>BOOL value on the host. It specifies whether to retain the dimensions of the input tensor in the output tensor.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dtype</td>
      <td>Input</td>
      <td>aclDataType on the device. It specifies the data type of the output tensor.</td>
      <td>FLOAT16, FLOAT32, INT8, INT16, INT32, INT64, UINT8, BOOL, DOUBLE, COMPLEX64, COMPLEX128, BFLOAT16</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>Output</td>
      <td>aclTensor on the device. [non-contiguous tensors](../../docs/en/context/non_contiguous_tensor.md) are supported. When self is a 0-dimensional scalar, the scalar is output directly (out shape can be [] or [1]); when self is an empty tensor, the out shape is not checked and out is filled with 0 when the second-phase API executes.</td>
      <td>FLOAT16, FLOAT32, INT8, INT16, INT32, INT64, UINT8, BOOL, DOUBLE, COMPLEX64, COMPLEX128, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Atlas inference products</term>、<term>Atlas training products</term>: self, dtype, and out do not support BFLOAT16.
- When the input is an empty tensor, the output type cannot be the complex types COMPLEX64 and COMPLEX128.

## Constraints

None

## Invocation Description

| Invocation Method   | Sample Code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn invocation | [test_aclnn_reduce_sum](./examples/test_aclnn_reduce_sum.cpp) | Invokes the ReduceSum operator through the [aclnnReduceSum](docs/aclnnReduceSum_en.md) API. |
| Graph-mode invocation  | [test_geir_reduce_sum.cpp](./examples/test_geir_reduce_sum.cpp) | Invokes the ReduceSum operator through the GE IR graph mode. |
