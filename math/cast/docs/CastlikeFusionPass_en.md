# CastlikeFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:43:48.319Z pushedAt=2026-11-25T07:56:49.815Z nl=2 -->

## Fusion Pattern

This fusion replaces the CastLike operator in the figure with a Cast operator. The input of CastLike is x (the tensor to be converted) and y (the target type reference tensor), and the output is output. During fusion, the target type dst_type is extracted from the data type of y. CastLike is replaced with a Cast operator that receives only x as input and carries the dst_type attribute. The output shape is identical to that of x. The figure structures before and after fusion are as follows.

![CastlikeFusionPass](../../../docs/en/figures/CastlikeFusionPass.png)

## Constraints

- Structural constraints:
  - A CastLike operator exists in the figure, with input x and y and output output.
  - y is a type reference tensor. It is used only to deduce the target type and is no longer used after fusion.
- Data type constraints:
  - x supports FLOAT16, FLOAT, DOUBLE, INT8, UINT8, INT16, UINT16, INT32, UINT32, INT64, UINT64, BOOL, COMPLEX32, COMPLEX64, COMPLEX128, BFLOAT16, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E2M1, FLOAT4_E1M2.
  - The data type of y is the conversion target type dst_type, which must be an output type supported by the Cast operator.
- Data format and shape constraints:
  - The input data format is ND.
  - The shape of x is 0D\~8D. After replacement, the output shape of Cast is identical to that of x.

## Applicable Products

<!-- npu="960" id2 -->
Ascend 960DT products
<!-- end id2 -->
<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->
