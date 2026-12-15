# Cumprod

English | [简体中文](./README.md)

## Product Support Status

| Product | Whether the AICore implementation in this directory is supported |
| :--- | :---: |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

Atlas A3 and Atlas A2 products continue to use the existing ACLNN AICPU implementation.

## Function Description

- Operator function: computes the cumulative product of the input tensor `x` along the dimension specified by `axis`. The output tensor `y` has the same shape as `x`.
- Computation formula: fix the indices of the other dimensions. When both `exclusive` and `reverse` are `false`, let $i$ be the axis index starting from 0. Then:

$$
y_i = \prod_{j=0}^{i} x_j
$$

Graph mode supports forward and reverse accumulation. In exclusive mode, the current position is not counted, so the first output element along the scan direction is 1. The ACLNN API performs forward inclusive accumulation.

## Parameter Description

The following table describes the parameters of the Ascend 950 AICore graph mode.

| Parameter | Input/Output/Attribute | Description | Data Type | Data Format |
| :--- | :--- | :--- | :--- | :--- |
| `x` | Input | Tensor for which the cumulative product is computed. | FLOAT, FLOAT16, BFLOAT16, INT32, INT8, UINT8 | ND |
| `axis` | Input | Dimension along which the cumulative product is computed. The value range is `[-rank(x), rank(x))`. When `x` is zero-dimensional, the value can only be `0` or `-1`. | INT32, INT64 | ND |
| `exclusive` | Attribute | The default value is `false`, which means the current position is included. When set to `true`, the current position is excluded. | BOOL | - |
| `reverse` | Attribute | The default value is `false`, which means accumulation is performed along increasing indices. When set to `true`, accumulation is performed along decreasing indices. | BOOL | - |
| `y` | Output | Cumulative product result. The shape and data type are the same as those of `x`. | Same as `x` | ND |

## Constraint Description

- The `axis` tensor in graph mode contains only one element. When the input has at least two dimensions, the value of `axis` must be available during the tiling stage.
- On Ascend 950, the ACLNN path uses FLOAT intermediate results for FLOAT16 and BFLOAT16 and converts the results back to the output type after accumulation. Graph mode accumulates using the input data type.

## Invocation Description

| Invocation Method | Sample Code | Description |
| :--- | :--- | :--- |
| aclnn invocation | [test_aclnn_cumprod](./examples/test_aclnn_cumprod.cpp) | Invokes the operator through the [aclnnCumprod / aclnnInplaceCumprod](./docs/aclnnCumprod&aclnnInplaceCumprod_en.md) APIs. |
| aclnn invocation | [test_aclnn_cumprod_aicore](./examples/test_aclnn_cumprod_aicore.cpp) | Invokes `aclnnCumprod` on Ascend 950. |
| Graph mode invocation | [test_geir_cumprod](./examples/test_geir_cumprod.cpp) | Builds a graph using `Cumprod` in the [common operator prototypes](../../common/inc/op_graph/op_math_proto_extend.h). |
