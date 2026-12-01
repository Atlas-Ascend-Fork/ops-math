# Greater

English | [简体中文](./README.md)

## Product Support Status

| Product                                                         | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    √     |
| <term>Atlas training products</term>                              |    √     |

## Function Description

- Operator function: checks whether each element in the input tensor is greater than the value of the other scalar, and returns a tensor of the Bool type, indicating whether the greater-than check at each position in the input tensor holds.

- Computation formula:
  For the input parameter self and the comparison scalar other, gt can be expressed by the following mathematical formula:

  $$
  y_{i}= (x1_i > x2_i) ? True : False
  $$

## Parameter Description

<table style="table-layout: fixed; width: 820px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 190px">
  <col style="width: 260px">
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
      <td>Input tensor x1 in the formula.</td>
      <td>DOUBLE, FLOAT, FLOAT16, BFLOAT16, INT32, UINT32, INT64, UINT64, INT16, UINT16, INT8, UINT8, BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>Input tensor x2 in the formula.</td>
      <td>DOUBLE, FLOAT, FLOAT16, BFLOAT16, INT32, UINT32, INT64, UINT64, INT16, UINT16, INT8, UINT8, BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output tensor y in the formula.</td>
      <td>BOOL</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraint Description

None

## Invocation Description

| Invocation Method | Sample Code                                                                   | Description                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn API | [test_aclnn_gt_scalar](./examples/test_aclnn_gt_scalar.cpp) | Invokes the Greater operator through the [aclnnGtScalar&aclnnInplaceGtScalar](./docs/aclnnGtScalar&aclnnInplaceGtScalar_en.md) API.    |
| GE graph mode | [test_geir_greater](./examples/test_geir_greater.cpp)   | Invokes the Greater operator by building a graph through the [operator IR](./op_graph/greater_proto.h). |
| aclnn invocation | [test\_aclnn\_gt\_tensor](./examples/test_aclnn_gt_tensor.cpp) | Invokes the greater operator through the [aclnnGtTensor&aclnnInplaceGtTensor](./docs/aclnnGtTensor&aclnnInplaceGtTensor_en.md) APIs |
| aclnn invocation | [test\_aclnn\_inplace\_gt\_scalar](./examples/test_aclnn_inplace_gt_scalar.cpp) | Invokes the greater operator through the [aclnnGtScalar&aclnnInplaceGtScalar](./docs/aclnnGtScalar&aclnnInplaceGtScalar_en.md#aclnninplacegtscalar) APIs |
| aclnn invocation | [test\_aclnn\_inplace\_gt\_tensor](./examples/test_aclnn_inplace_gt_tensor.cpp) | Invokes the greater operator through the [aclnnGtTensor&aclnnInplaceGtTensor](./docs/aclnnGtTensor&aclnnInplaceGtTensor_en.md#aclnninplacegttensor) APIs |
