# ConcatToConcatDPrepareFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-04T00:00:00.000Z pushedAt=2026-12-04T00:00:00.000Z nl=2 -->

## Fusion Pattern

This fusion rule is executed in the kBeforeInferShape phase before graph shape inference (infershape). It shares the rewriting logic with [ConcatToConcatDFusionPass](ConcatToConcatDFusionPass_en.md) and matches only the Concat operator, rewriting it into the ConcatD operator:

- `concat_dim` is moved from the 0th input (constant) into the `concat_dim` attribute of ConcatD.
- Data inputs are connected to the ConcatD inputs in a one-to-one manner. Empty tensor inputs whose shape contains a 0 dimension are pruned during rewriting. When the number of data inputs exceeds 512, they are split into a multi-level ConcatD tree.
- After rewriting, the dtype, shape, and format of the ConcatD output remain consistent with those of the original operator output.

The graph structures before and after fusion are as follows:

![ConcatToConcatDPrepareFusionPass](../../../docs/en/figures/ConcatToConcatDPrepareFusionPass_1.png)

The execution timing of this fusion rule in the graph compilation pipeline is as follows:

![ConcatToConcatDPrepareFusionPass](../../../docs/en/figures/ConcatToConcatDPrepareFusionPass_2.png)

The ConcatV2 and ConcatV2D operators are not processed by this fusion rule. They are rewritten by [ConcatToConcatDFusionPass](ConcatToConcatDFusionPass_en.md).

## Constraints

- Structural constraints:
  - The graph contains a Concat operator. `concat_dim` is the 0th input and must be a constant of data type int32 or int64.
  - The data type of data inputs must be within the range supported by ConcatD (bfloat16, float16, float32, float64, int8/int16/int32/int64, uint8/uint16/uint32/uint64, bool, complex64, hifloat8, float8 series, and float4 series).
- Other constraints are the same as those of ConcatToConcatDFusionPass.

## Applicable Products

<!-- npu="950" id1 -->
<term>Ascend 950PR&950DT products</term>
<!-- end id1 -->
