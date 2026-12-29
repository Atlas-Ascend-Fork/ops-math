# ConcatToConcatDPrepareFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-17T01:32:50.950Z pushedAt=2026-12-23T09:12:56.467Z nl=2 -->

## Description

This fusion pattern is executed in the kBeforeInferShape phase before graph shape inference (infershape). It shares the rewrite logic with [ConcatToConcatDFusionPass](ConcatToConcatDFusionPass_en.md). It matches only the Concat operator and rewrites it to the ConcatD operator:

- `concat_dim` is moved from the 0th input (a constant) to the `concat_dim` attribute of ConcatD.
- Data inputs are connected to ConcatD inputs in a one-to-one manner. Empty tensor inputs whose shape contains a 0 dimension are pruned during the rewrite. When there are more than 512 data inputs, they are split into a multi-level ConcatD tree.
- After replacement, the dtype, shape, and format of the ConcatD output remain consistent with those of the original operator output.

The graph structures before and after fusion are as follows:

![](../../../docs/en/figures/ConcatToConcatDPrepareFusionPass_1.png)

The execution sequence of this fusion pattern in the graph build pipeline is shown in the following figure:

![](../../../docs/en/figures/ConcatToConcatDPrepareFusionPass_2.png)

The ConcatV2 and ConcatV2D operators are not within the scope of this fusion pattern. They are rewritten by [ConcatToConcatDFusionPass](ConcatToConcatDFusionPass_en.md).

## Constraints

- Structural constraints:
  - The graph contains a Concat operator. `concat_dim` is the 0th input and must be a constant, with a data type of int32 or int64.
  - The data type of the data input must be within the scope supported by ConcatD (bfloat16, float16, float32, float64, int8/int16/int32/int64, uint8/uint16/uint32/uint64, bool, complex64, hifloat8, float8 series, float4 series).
- Other constraints are consistent with those of ConcatToConcatDFusionPass.

## Applicable Products

<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->
