# ReduceVar

## Applicable Products

| Product | Supported |
| ---- | :----:|
| <term>Ascend 960DT products</term>                     |    √     |
| <term>Ascend 950PR&950DT products</term>                     |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term>     |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                     |    ×     |
| <term>Atlas inference products</term>                             |    √     |
| <term>Atlas training products</term>                             |    √     |

> Notes:
>
> - The table lists the overall operator support. This operator provides `aclnnVar`, `aclnnVarCorrection`, and `aclnnVarMean` APIs. `aclnnVarCorrection` supports all products in the table except <term>Atlas 200I/500 A2 inference products</term>, while `aclnnVar` and `aclnnVarMean` do not support <term>Atlas inference products</term>.
> - <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>: The APIs call the ReduceVar operator to perform the computation; <term>Atlas A3 products</term>, <term>Atlas A2 products</term>, <term>Atlas inference products</term>, <term>Atlas training products</term>: The APIs internally combine ReduceMean, Expand, ReduceStdV2Update, and other operators to perform the computation.

## Description

- Operator function: returns the variance computed from the values of the input tensor in the specified dimension and optionally outputs the mean over that dimension.
- Computation formula: Assume that dim is $i$, and the computation is performed on this dimension. $N$ is the total number of elements across all dimensions that participate in the reduction. Take $self_{i}$ and compute the mean value $\bar{x_{i}}$ on this dimension.

  $$
  var = \frac{1}{max(0, N - correction)}\sum_{j=0}^{N-1}(self_{ij}-\bar{x_{i}})^2
  $$

  `correction` is the Bessel correction factor: when `correction = 0`, the denominator is $N$ (biased estimate); when `correction = 1`, the denominator is $N-1$ (unbiased estimate). The `aclnnVar` API uses the boolean parameter `unbiased`: `unbiased = true` is equivalent to `correction = 1`, and `unbiased = false` is equivalent to `correction = 0`. The `aclnnVarCorrection` and `aclnnVarMean` APIs use `correction` directly.
  When `keepdim = true`, the dimension is retained after the reduction, and the value of this dimension in the output shape is 1. When `keepdim = false`, the dimension is not retained.
  When dim is nullptr or [], the computation is performed on all dimensions.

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
    </tr></thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>Input</td>
      <td>Input tensor for the ReduceVar computation, which is $self_{ij}$ in the formula.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dim</td>
      <td>Optional attribute</td>
      <td>List of dimensions that participate in the Reduce computation, which is $i$ in the formula. The value range is [-x.dim(), x.dim()-1], and the values must be unique. When `x` is 0-dimensional (a scalar), it is treated as 1-dimensional, and the value range of `dim` is [-1, 0]. If it is nullptr or an empty list, all dimensions are reduced. The default value is empty.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>correction</td>
      <td>Optional attribute</td>
      <td>Bessel correction factor, which is $correction$ in the formula. The value is an INT64 integer and may be negative. For details, see the Constraint Description section. The default value is 1.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>keepdim</td>
      <td>Optional attribute</td>
      <td>Specifies whether to retain the reduced dimensions of the input tensor in the output tensor. The default value is false.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>is_mean_out</td>
      <td>Optional attribute</td>
      <td>Specifies whether to output the mean. The default value is true.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>var</td>
      <td>Output</td>
      <td>Variance output of the ReduceVar computation, which is var in the formula.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mean</td>
      <td>Output</td>
      <td>Mean output of the ReduceVar computation, which is $\bar{x_{i}}$ in the formula.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- Atlas training products and Atlas inference products: BFLOAT16 is not supported.

## Constraints

- For a negative `correction`, $N-correction$ is used in the formula. When $N=1$ and `correction≥1`, the output is NaN; when $N>1$ and `correction≥N`, the current implementation directly outputs +Inf.
- When input `x` is an empty tensor (`numel==0`), the output is filled with NaN.
- The output data type can differ from input `x`, but both must be within the supported data type range. The computation result is converted to the output data type.

## Invocation Description

| Invocation Method | Invocation Sample                                                                   | Description                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn invocation | [test_aclnn_var](./examples/test_aclnn_var.cpp) | Invokes the ReduceVar operator through the [aclnnVar](./docs/aclnnVar_en.md) API. |
| aclnn invocation | - | Invokes the ReduceVar operator through the [aclnnVarCorrection](./docs/aclnnVarCorrection_en.md) API. |
| aclnn invocation | [test_aclnn_var_mean](./examples/test_aclnn_var_mean.cpp) | Invokes the ReduceVar operator through the [aclnnVarMean](./docs/aclnnVarMean_en.md) API. |
