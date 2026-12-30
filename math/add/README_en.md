# Add

English | [简体中文](./README.md)

## Product Support Status

| Product                                    | Supported |
| :-------------------------------------- | :------: |
| <term>Ascend 960DT products</term> |    √    |
| <term>Ascend 950PR&950DT products</term> |    √    |
| <term>Atlas A3 products</term>           |    √    |
| <term>Atlas A2 products</term>           |    √    |
| <term>Atlas 200I/500 A2 inference products</term>  |    ×    |
| <term>Atlas inference products</term>          |    ×    |
| <term>Atlas training products</term>          |    √    |
| <term>KirinX90 processor series products</term>    |    √    |
| <term>Kirin9030 processor series products</term>   |    √    |

## Function Description

- Operator function: Performs element-wise addition on input tensors `x1` and `x2` (broadcasting is supported) and outputs tensor `y`. The operator itself has no scaling coefficients such as alpha or beta.
- Computation formula:

  $$
  y_i = x_{1,i} + x_{2,i}
  $$

- Interface notes:
  - `aclnnAdd`: Adds two tensors and uses scalar `alpha` to weight `other`. The formula is $out_i = self_i + alpha \times other_i$, and the result is written to output tensor `out`. `aclnnInplaceAdd` has the same computation form and writes the result back to input tensor `selfRef`.
  - `aclnnAdds`: Adds a tensor and a scalar. The formula is $out_i = self_i + alpha \times other$, where `other` is a scalar, and the result is written to output tensor `out`. `aclnnInplaceAdds` has the same computation form and writes the result back to input tensor `selfRef`.
  - `aclnnAddV3`: Adds a scalar and a tensor. The formula is $out_i = self + alpha \times other_i$, where `self` is a scalar, and the result is written to output tensor `out`. `aclnnInplaceAddV3` has the same computation form and writes the result back to input tensor `other`.
- Relation to AddV2: Within the data types supported by both Add and AddV2, the two operators have the same mathematical semantics. The differences are the data types and invocation paths: AddV2 supports only GE graph-mode invocation and provides no aclnn API with the same name. For details, see [AddV2](../add_v2/README_en.md).

## Parameter Description

<table style="table-layout: fixed; width: 880px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 190px">
  <col style="width: 320px">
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
      <td>The input tensor x<sub>1</sub> in the formula.</td>
      <td>BOOL, INT8, INT32, INT64, UINT8, FLOAT16, BFLOAT16, FLOAT32, COMPLEX64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>The input tensor x<sub>2</sub> in the formula.</td>
      <td>Same as x1</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>The output tensor y in the formula.</td>
      <td>Same as x1</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- The table lists the data types supported by the operator kernel. For the data types and type conversion rules supported by the aclnn APIs, see [aclnnAdd and aclnnInplaceAdd](docs/aclnnAdd&aclnnInplaceAdd_en.md).

## Constraint Description

- The STRING data type is not supported. Registering DT\_STRING in the operator IR (add\_proto.h) is only for compatibility with the TensorFlow Add operator. Although the graph-mode (GEIR) invocation path can pass type inference, no corresponding kernel implementation exists, and execution fails at runtime.
- COMPLEX32 is supported only by the kernel implementation of Ascend 950/960DT. Neither the aclnnAdd / aclnnInplaceAdd APIs nor the graph-mode path supports it. Use COMPLEX64 instead.
- KirinX90/Kirin9030 processor series products support the INT8, UINT8, INT32, FLOAT16, and FLOAT32 data types

## Invocation Description

| Invocation Method   | Sample Code                                       | Description                                                                                 |
| ---------- | ---------------------------------------------- | ------------------------------------------------------------------------------------ |
| aclnn API  | [test\_aclnn\_add](./examples/test_aclnn_add.cpp) | Invokes the Add operator through the [aclnnAdd and aclnnInplaceAdd](./docs/aclnnAdd&aclnnInplaceAdd_en.md) APIs. |
| GE graph mode | [test\_geir\_add](./examples/test_geir_add.cpp)   | Invokes the Add operator by building a graph through the [operator IR](./op_graph/add_proto.h). For compilation and verification, see [Compile and Run Samples](../../docs/en/context/compile_and_run_sample.md). |
| aclnn API      | [test\_aclnn\_adds](./examples/test_aclnn_adds.cpp) | Invokes the Add operator through the [aclnnAdds&aclnnInplaceAdds](./docs/aclnnAdds&aclnnInplaceAdds_en.md) APIs. |
