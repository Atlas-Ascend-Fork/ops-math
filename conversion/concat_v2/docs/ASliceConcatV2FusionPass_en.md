# ASliceConcatV2FusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-04T00:00:00.000Z pushedAt=2026-12-04T00:00:00.000Z nl=2 -->

## Fusion Pattern

### Fusion Pattern One

Deletes ConcatV2 and the two Slice operators from the graph, and directly connects the two data inputs of ConcatV2 to the downstream nodes of the corresponding Slice operators (the nodes that take the output of the Slice as input). This fusion pattern identifies the redundant "concatenate-then-slice" structure: after ConcatV2 concatenates x0 and x1 along a dimension, the two Slice operators split them back into the original inputs, as shown in the following figures.

**Scenario One**: After x0 and x1 are concatenated by ConcatV2, Slice0 slices out the head region (all-zero offsets), and Slice1 slices out the tail region. The outputs of the two Slice operators correspond to the original data of x0 and x1, respectively.

![ASliceConcatV2FusionPass](../../../docs/en/figures/ASliceConcatV2FusionPass_1.png)

**Scenario Two**: The connection order of the two Slice operators and ConcatV2 is reversed. The connection order of the Slice operators does not affect the fusion result. The fusion rule determines the head/tail correspondence by the values of `offsets` instead of the arrangement order of the two Slice operators in the graph.

![ASliceConcatV2FusionPass](../../../docs/en/figures/ASliceConcatV2FusionPass_2.png)

## Constraints

- The `concat_dim` input of ConcatV2 must be a constant (evaluable at compile time).
- The output of ConcatV2 must simultaneously serve as the input of two different `Slice` operators.
- The `offsets` and `size` inputs of the two Slice operators must be constant tensors.
- Of the two Slice operators, exactly one must have all-zero `offsets` (the head Slice, corresponding to ConcatV2 input 0), and the other must have non-all-zero `offsets` (the tail Slice, corresponding to ConcatV2 input 1).
- The output shape of the head Slice must be consistent with the shape of ConcatV2 input 0.
- The output shape of the tail Slice must be consistent with the shape of ConcatV2 input 1.
- The `offsets` of the tail Slice plus its output shape (dimension by dimension) must equal the output shape of ConcatV2 (the tail exactly reaches the end of the concatenation result).

## Applicable Products

<!-- npu="950" id1 -->
<term>Ascend 950PR&950DT products</term>
<!-- end id1 -->
