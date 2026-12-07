# ConcatToConcatDFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:38:09.023Z pushedAt=2026-11-25T07:56:49.751Z nl=2 -->

## Fusion Pattern

This fusion replaces the Concat, ConcatV2, and ConcatV2D operators in the graph with the ConcatD operator. The source of `concat_dim` varies by operator type:

- Concat operator: `concat_dim` is read from the 0th input (constant).
- ConcatV2 operator: `concat_dim` is read from the last input (constant).
- ConcatV2D operator: `concat_dim` is read from the `concat_dim` attribute.

The graph structures before and after fusion are as follows:

![ConcatToConcatDFusionPass](../../../docs/en/figures/ConcatToConcatDFusionPass.png)

After replacement, the dtype, shape, and format of the ConcatD output remain consistent with those of the original operator output.

## Constraints

- The graph contains Concat/ConcatV2/ConcatV2D operators.
- The `concat_dim` input of the Concat/ConcatV2 operator must be a constant of data type int32 or int64. The ConcatV2D operator must carry the `concat_dim` attribute.

## Applicable Products

<!-- npu="950" id2 -->
<term>Ascend 950PR&950DT products</term>
<!-- end id2 -->
