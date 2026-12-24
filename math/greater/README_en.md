# Greater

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

- Operator function: checks whether each element in the input x1 is greater than the value of the input x2, and returns a tensor of the Bool type, indicating whether the greater-than check at each position in the input tensor holds.

- Computation formula:
  For the input parameter x1 and the comparison tensor x2, gt can be expressed by the following mathematical formula:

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
      <td>DOUBLE, FLOAT, FLOAT16, BFLOAT16, INT32, UINT32, INT64, UINT64, INT16, UINT16, INT8, UINT8, BOOL, FLOAT8_E4M3FN, FLOAT8_E5M2</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>Input tensor x2 in the formula.</td>
      <td>DOUBLE, FLOAT, FLOAT16, BFLOAT16, INT32, UINT32, INT64, UINT64, INT16, UINT16, INT8, UINT8, BOOL, FLOAT8_E4M3FN, FLOAT8_E5M2</td>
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

- <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>:
  - For x1/x2 of FLOAT8_E4M3FN or FLOAT8_E5M2: available via aclnnGtScalar/aclnnInplaceGtScalar and the GE graph mode; the scalar is quantized to the FP8 type of x1 before comparison, and a NaN scalar is quantized and compared (all-false results); FLOAT8_E5M2 supports ±Inf scalars and rejects finite scalars with absolute value greater than 57344 at parameter check; FLOAT8_E4M3FN has no Inf encoding and rejects ±Inf or absolute values greater than 448 at parameter check.
  - For out of FLOAT8_E4M3FN or FLOAT8_E5M2: the result is converted via the BOOL->FP16->FP8 two-step cast.
- <term>Atlas inference products</term>, <term>Atlas training products</term>, <term>Atlas A2 products</term>, <term>Atlas A3 products</term>: FLOAT8_E4M3FN and FLOAT8_E5M2 are not supported.
- The shapes of x1 and x2 must satisfy the broadcast relationship.
- In GE graph mode, x1 and x2 must have the same data type.
- Dynamic shape and dynamic rank are supported.
- When x1 and x2 are of the INT32 type, accuracy is not guaranteed if |x2 - x1| exceeds 2^31.

## Invocation Description

| Invocation Method | Sample Code                                                                   | Description                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn API | [test_aclnn_gt_scalar](./examples/test_aclnn_gt_scalar.cpp) | Invokes the Greater operator through the [aclnnGtScalar&aclnnInplaceGtScalar](./docs/aclnnGtScalar&aclnnInplaceGtScalar_en.md) API.    |
| GE graph mode | [test_geir_greater](./examples/test_geir_greater.cpp)   | Invokes the Greater operator by building a graph through the [operator IR](./op_graph/greater_proto.h). |
| aclnn invocation | [test\_aclnn\_gt\_tensor](./examples/test_aclnn_gt_tensor.cpp) | Invokes the greater operator through the [aclnnGtTensor&aclnnInplaceGtTensor](./docs/aclnnGtTensor&aclnnInplaceGtTensor_en.md) APIs |
| aclnn invocation | [test\_aclnn\_inplace\_gt\_scalar](./examples/test_aclnn_inplace_gt_scalar.cpp) | Invokes the greater operator through the [aclnnGtScalar&aclnnInplaceGtScalar](./docs/aclnnGtScalar&aclnnInplaceGtScalar_en.md#aclnninplacegtscalar) APIs |
| aclnn invocation | [test\_aclnn\_inplace\_gt\_tensor](./examples/test_aclnn_inplace_gt_tensor.cpp) | Invokes the greater operator through the [aclnnGtTensor&aclnnInplaceGtTensor](./docs/aclnnGtTensor&aclnnInplaceGtTensor_en.md#aclnninplacegttensor) APIs |
