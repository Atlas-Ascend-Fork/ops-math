# FillDiagonal

## Function

Replaces the main diagonal of `x` with `fill_value` and leaves all other elements unchanged. The output `y` has the same shape and data type as `x`.

## Parameters

| Parameter | Type | Description |
| --- | --- | --- |
| x | Input | ND tensor of rank two or higher. Supported data types are FLOAT16, FLOAT, DOUBLE, INT8, INT16, INT32, INT64, UINT8, BOOL, and BFLOAT16. |
| fill_value | Required attribute | FLOAT value to write to the diagonal. |
| wrap | Optional attribute | BOOL, defaults to false. For a matrix with more rows than columns plus one, setting this to true continues filling from the first column after skipping one row. |
| y | Output | Resulting ND tensor. |

## Constraints

For tensors of rank greater than two, all dimensions must have equal length and `wrap` has no effect.

## Example

Depending on the product, [aclnnInplaceFillDiagonal](../fill_diagonal_v2/docs/aclnnInplaceFillDiagonal_en.md) calls the AI CPU implementation of FillDiagonal or the AI Core implementation of [FillDiagonalV2](../fill_diagonal_v2/README_en.md). See the API documentation for supported products.

See the [API example](../fill_diagonal_v2/examples/test_aclnn_fill_diagonal_v2.cpp).
