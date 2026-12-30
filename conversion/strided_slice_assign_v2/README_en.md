# StridedSliceAssignV2

## Applicable Products

| Product                                                         | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                            |    √     |
| <term>Ascend 950PR&950DT products</term>                     |    √     |
| <term>Atlas A3 products</term>    |    √     |
| <term>Atlas A2 products</term>    |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                               |    ×     |
| <term>Atlas training products</term>                               |    ×     |
| <term>KirinX90 processor products</term>                          |    √     |
| <term>Kirin9030 processor products</term>                         |    √     |

## Description

- Operator function: StridedSliceAssignV2 performs a tensor slice assignment operation. It assigns the content of the input tensor input_value to the slice positions of the target tensor var specified by begin, end, and strides, leaving elements outside the slice unchanged. The output var shares the same name and shape as the input var with in-place semantics.

- Computation formula:

$$
out[b_0:e_0:s_0, b_1:e_1:s_1, \dots] = input\_value
$$

The length of the i-th dimension of the slice is $sliceLen[i] = \max(0, \lceil\frac{end[i] - begin[i]}{strides[i]}\rceil)$, where $\lceil x \rceil$ denotes the ceiling of $x$. The parameters $begin$ and $end$ are values after negative-index normalization and boundary clamping: if $x < 0$, then $x = x + dim$. For a positive stride, the value is clamped to the $[0, dim]$ interval. For a negative stride (supported only on <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>), $begin$ is clamped to $[0, dim-1]$, and $end$ is clamped to $[-1, dim]$.

## Parameters

<table style="table-layout: fixed; width: 1162px"><colgroup>
<col style="width: 139px">
<col style="width: 148px">
<col style="width: 532px">
<col style="width: 267px">
<col style="width: 76px">
</colgroup>
<thead>
  <tr>
    <th>Parameter</th>
    <th>Input/Output/Attribute</th>
    <th>Description</th>
    <th>Data Type</th>
    <th>Data Format</th>
  </tr></thead>
<tbody>
  <tr>
    <td>var</td>
    <td>Input</td>
    <td>Target tensor for slice assignment.</td>
    <td>FLOAT16, FLOAT, BFLOAT16, INT32, INT64, DOUBLE, and INT8</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>input_value</td>
    <td>Input</td>
    <td>Tensor that replaces the slice content. Its dtype must match that of var, and its shape must strictly equal the computed slice shape.</td>
    <td>FLOAT16, FLOAT, BFLOAT16, INT32, INT64, DOUBLE, and INT8</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>begin</td>
    <td>Input</td>
    <td>Start indices of the slice positions. This 1D constant tensor must have a length not exceeding the rank of var.</td>
    <td>INT64</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>end</td>
    <td>Input</td>
    <td>End indices of the slice positions. This 1D constant tensor must have a length not exceeding the rank of var.</td>
    <td>INT64</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>strides</td>
    <td>Input</td>
    <td>Step sizes of the slice. This 1D constant tensor must have a length not exceeding the rank of var.</td>
    <td>INT64</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>axes</td>
    <td>Input</td>
    <td>Optional parameter that specifies the target axes for slicing. This 1D constant tensor must have the same length as begin.</td>
    <td>INT64</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>var</td>
    <td>Output</td>
    <td>Result tensor after slice assignment. It shares the same name, shape, and dtype as the input var.</td>
    <td>FLOAT16, FLOAT, BFLOAT16, INT32, INT64, DOUBLE, and INT8</td>
    <td>ND</td>
  </tr>
</tbody></table>

## Constraints

- The begin, end, and strides inputs are value-dependent, and axes is an optional value-dependent input. All four have the INT64 dtype, and their concrete values must be available on the host side.
- The input var supports 1D to 8D tensors, and its rank must equal the rank of input_value:
  - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>, <term>KirinX90 processor products</term>, and <term>Kirin9030 processor products</term>: Every dimension of var must be greater than 0.
  - <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>: Zero-length dimensions are allowed in var (handled as an empty-slice no-op, returning the input var unchanged).
- The begin, end, and strides inputs must have the same length, which must not exceed the rank of var. The length of axes must equal that of begin.
- No dimension of strides can be 0.
- The dtype of input_value must match that of var, and its shape must strictly equal the computed slice shape. Broadcasting is not supported.
- Each axis in axes must be in the range [-dim, dim) with no duplicates. When axes is omitted, slicing applies to the first len(begin) axes (equivalent to axes=[0, 1, ..., len(begin)-1]), and the remaining unlisted axes use full-axis slicing (begin=0, end=dim, and strides=1).
- The output var and input var use in-place semantics, and the output shape equals the shape of the input var.
- This operator performs pure data movement. The result is bit-exact with no precision loss.
- <term>Atlas A2 products</term>, <term>Atlas A3 products</term>, <term>KirinX90 processor products</term>, and <term>Kirin9030 processor products</term>: strides must be positive (negative strides are not supported), and the stride for the innermost dimension (the last dimension) must be 1.
- <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>: strides can be negative to support reverse slicing, and axes can mix positive and negative strides. The innermost-dimension stride is not required to be 1.
- <term>KirinX90 processor products</term> and <term>Kirin9030 processor products</term>: BFLOAT16 is not supported.

## Invocation Description

| Invocation Method  | Sample Code                                                     | Description                                                         |
| --------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| aclnn invocation | [test_aclnn_strided_slice_assign_v2](./examples/test_aclnn_strided_slice_assign_v2.cpp) | Invokes the StridedSliceAssignV2 operator through the [aclnnStridedSliceAssignV2](./docs/aclnnStridedSliceAssignV2_en.md) API. |
| Graph-mode invocation | [test_geir_strided_slice_assign_v2](./examples/test_geir_strided_slice_assign_v2.cpp) | Invokes the StridedSliceAssignV2 operator by building a graph with the [operator IR](./op_graph/strided_slice_assign_v2_proto.h). |
