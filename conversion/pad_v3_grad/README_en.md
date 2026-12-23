# PadV3Grad

English | [简体中文](./README.md)

## Product Support Status

| Product                                              | Supported |
|:------------------------------------------------| :------: |
| <term>Ascend 960DT products</term>          |    √     |
| <term>Ascend 950PR&950DT products</term>          |    √     |
| <term>Atlas A3 products</term>    |    √     |
| <term>Atlas A2 products</term>    |    √     |
| <term>Atlas 200I/500 A2 inference products</term>             |    ×     |
| <term>Atlas inference products</term>                       |    √     |
| <term>Atlas training products</term>                       |    √     |

## Function Description

- Operator function:

  Invokes different underlying padgrad operators (pad_v3_grad_replicate/pad_v3_grad_replication/pad_v4_grad/reflection_pad3d_grad) according to different conditions.

## Parameter Description

| Parameter Name | Input/Output/Attribute | Description | Data Type | Data Format |
| :----- | :------------- | :--- | :------- | :------- |
| x | Input | Input tensor whose gradient is to be computed. | BF16, FLOAT16, FLOAT | ND |
| paddings | Input | Padding amount, a 1-D tensor whose length is twice the rank of input `x`. | INT32, INT64 | ND |
| y | Output | Output gradient tensor whose shape satisfies the padding mathematical relationship with `x`, and whose data type is the same as `x`. | BF16, FLOAT16, FLOAT | ND |
| mode | Attribute | Padding mode. Optional values are reflect, edge, constant, symmetric, and circular. The default value is reflect. | STRING | - |
| paddings_contiguous | Attribute | When true, `paddings` is arranged as [[begin0, end0], [begin1, end1], ...]; when false, it is arranged as [[begin0, begin1], ..., [end0, end1], ...]. The default value is true. | BOOL | - |

## Constraints

- The length of `paddings` must be twice the rank of input `x`.
- `mode` determines the underlying operator to be invoked. For details, see "Invocation Description".

## Invocation Description

  | Operator Name | Corresponding README                                                        |Invocation Condition     |
  |--------------|------------------------------------------------------------------------|-------------------------|
  | circular_pad_grad | [circular_pad_grad](../circular_pad_grad/README_en.md) |When the input mode is "circular", the operator circular_pad_grad is invoked.|
  | pad_v4_grad | [pad_v4_grad](../pad_v4_grad/README_en.md) |When the number of dimensions of the input tensor is less than or equal to 4 and the input mode is "reflect", the operator pad_v4_grad is invoked.|
  | pad_v3_grad_replicate | [pad_v3_grad_replicate](../pad_v3_grad_replicate/README_en.md) |When the number of dimensions of the input tensor is less than or equal to 4 and the input mode is "edge", the operator pad_v3_grad_replicate is invoked.|
  | pad_v3_grad_replication | [pad_v3_grad_replication](../pad_v3_grad_replication/README_en.md) |When the number of dimensions of the input tensor is equal to 5 and the input mode is "edge", the operator pad_v3_grad_replication is invoked.|
  | reflection_pad3d_grad | [reflection_pad3d_grad](../reflection_pad3d_grad/README_en.md) |When the number of dimensions of the input tensor is equal to 5 and the input mode is "reflect", the operator reflection_pad3d_grad is invoked.|
