# ASliceConcatV2FusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-17T01:32:39.180Z pushedAt=2026-12-23T09:12:56.460Z nl=2 -->

## Description

### Description 1

Deletes ConcatV2 and the two Slices from the graph, and directly connects the two data inputs of ConcatV2 to the downstream nodes of the corresponding Slice (the nodes that take the output of that Slice as input). This fusion pattern identifies the redundant concat-then-split structure: After ConcatV2 concatenates x0 and x1 along a dimension, the two Slices split them back into the original inputs. See the following figure.

**Use Case 1**: After x0 and x1 are concatenated by ConcatV2, Slice0 cuts out the head region (all-zero offsets), and Slice1 cuts out the tail region. The outputs of the two Slices correspond to the original data of x0 and x1, respectively.

![](../../../docs/en/figures/ASliceConcatV2FusionPass_1.png)

**Use Case 2**: The connection order of the two Slices and ConcatV2 is reversed. The connection order of the Slices does not affect the fusion result. The fusion pattern determines the head/tail correspondence by the offsets values, not by the order of the two Slices in the graph.

![](../../../docs/en/figures/ASliceConcatV2FusionPass_2.png)

## Constraints

- The `concat_dim` input of ConcatV2 must be a constant (evaluable at compile-time).
- The output of ConcatV2 must be the input of two different `Slice` operators at the same time.
- The `offsets` and `size` inputs of the two Slices must be constant tensors.
- Exactly one of the two Slices must have all-zero `offsets` (the head Slice, corresponding to ConcatV2 input 0), and the other must have non-all-zero `offsets` (the tail Slice, corresponding to ConcatV2 input 1).
- The output shape of the head Slice must be consistent with the shape of ConcatV2 input 0.
- The output shape of the tail Slice must be consistent with the shape of ConcatV2 input 1.
- The `offsets` of the tail Slice added to the output shape dimension by dimension must equal the output shape of ConcatV2 (the tail exactly appends to the end of the concatenation result).

## Applicable Products

<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->
