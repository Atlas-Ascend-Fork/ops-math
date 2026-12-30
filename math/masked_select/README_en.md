# MaskedSelect

English | [简体中文](./README.md)

## Function Description

Selects elements from input tensor `x` using the Boolean mask `mask` and returns a one-dimensional tensor `y`. `x` and `mask` support broadcasting, and output elements follow the logical order of the broadcast result.

## Parameter Description

| Parameter | Input/Output | Description | Data Type | Format |
| --- | --- | --- | --- | --- |
| `x` | Input | Input tensor to select from. | FLOAT, FLOAT16, DOUBLE, INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32, UINT64, BOOL, BFLOAT16 | ND |
| `mask` | Input | Boolean selection mask. | BOOL | ND |
| `y` | Output | One-dimensional selected result with the same type as `x`. | Same as `x` | ND |

## Constraints

- The shapes of `x` and `mask` must satisfy broadcasting rules.
- `y` must be one-dimensional.
- The AICPU kernel supports scalar inputs, broadcast inputs, and empty results.

## Invocation

Graph execution uses the existing CANN `MaskedSelect` prototype and the data type inference in `op_graph`. The execution path of `aclnnMaskedSelect` depends on the device model.
