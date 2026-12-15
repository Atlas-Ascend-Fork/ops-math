# CircularPad

English | [简体中文](./README.md)

## Product Support Status

| Product                                              | Supported |
|:------------------------------------------------| :------: |
| <term>Ascend 960DT products</term>          |    √     |
| <term>Ascend 950PR&950DT products</term>          |    √     |
| <term>Atlas A3 products</term>    |    √     |
| <term>Atlas A2 products</term>    |    √     |
| <term>Atlas 200I/500 A2 inference products</term>             |    ×     |
| <term>Atlas inference products</term>                       |    ×     |
| <term>Atlas training products</term>                       |    ×     |
| <term>KirinX90 processor series products</term> | √ |
| <term>Kirin9030 processor series products</term> | √ |

## Function Description

- Operator function: pads the input tensor in a circular padding mode.
- CircularPad2d: performs circular padding on the last two dimensions of the input tensor.
- CircularPad3d: performs circular padding on the last three dimensions of the input tensor.

## Parameter Description

<table style="table-layout: fixed; width: 974px"><colgroup>
<col style="width: 139px">
<col style="width: 146px">
<col style="width: 342px">
<col style="width: 251px">
<col style="width: 96px">
</colgroup>
<thead>
  <tr>
    <th>Parameter Name</th>
    <th>Input/Output</th>
    <th>Description</th>
    <th>Data Type</th>
    <th>Data Format</th>
  </tr></thead>
<tbody>
  <tr>
    <td>x</td>
    <td>Input</td>
    <td>Original input data to be padded. The shape supports 3 to 5 dimensions: in 2d mode, the last 2 dimensions are padded; in 3d mode, the last 3 dimensions are padded.</td>
    <td>FLOAT16, BFLOAT16, FLOAT32, INT8, INT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>paddings</td>
    <td>Input</td>
    <td>Padding configuration. When the length is 4, the values sequentially represent the padding values for left, right, top, and bottom (2d mode); when the length is 6, the values sequentially represent the padding values for left, right, top, bottom, front, and back (3d mode).</td>
    <td>INT64</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>y</td>
    <td>Output</td>
    <td>Output result after padding, with the same number of dimensions as x.</td>
    <td>FLOAT16, BFLOAT16, FLOAT32, INT8, INT32</td>
    <td>ND</td>
  </tr>
</tbody>
</table>

- KirinX90/Kirin9030 processor series products: BFLOAT16 is not supported.

## Constraint Description

- For CircularPad of Ascend 950 (Arch35), the positive padding can be equal to the corresponding size used for verification (the valid size after negative padding cropping in graph mode, and the input dimension for the ACLNN API); wrapping around for multiple loops beyond this size is not supported. For other products, refer to the constraints in the corresponding version documentation.
- The size of the last dimension of x must be less than half of the UB size divided by the element size; if the constraint is not met, the API returns 161002. For Atlas A2/A3 with the current CANN version, the constraints are:
  - int8: (0, 98176)
  - float16/bfloat16: (0, 49088)
  - int32/float32: (0, 24544)
- The same upper limit applies to KirinX90/Kirin9030 series products, where the threshold is derived from the product-specific UB size. Ascend 950/960/350 (Arch35) has no such upper limit.
- The data types of the input and output must be the same.
- In 2d mode (paddings length 4), x must have 3 or 4 dimensions; in 3d mode (paddings length 6), x must have 4 or 5 dimensions. That is, the length of paddings must equal 2 × the number of dimensions to be padded (the last 2 dimensions in 2d mode, and the last 3 dimensions in 3d mode).

## Invocation Description

| Invocation Method  | Sample Code                                                     | Description                                                         |
| --------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| aclnn API | [test_aclnn_circular_pad](./examples/test_aclnn_circular_pad.cpp) | Invokes the CircularPad operator through the [aclnnCircularPad2d](docs/aclnnCircularPad2d_en.md) and [aclnnCircularPad3d](docs/aclnnCircularPad3d_en.md) APIs. |
| Graph-mode invocation | [test_geir_circular_pad](./examples/test_geir_circular_pad.cpp) | Invokes the CircularPad operator by building a graph through the [operator IR](./op_graph/circular_pad_proto.h). |

- Note: Atlas A2/A3 products do not support graph-mode (GEIR) invocation.
