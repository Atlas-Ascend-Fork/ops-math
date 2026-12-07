# MulAddNPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:44:22.409Z pushedAt=2026-11-25T07:56:49.824Z nl=2 -->

## Fusion Pattern

This fusion replaces the `Mul` and `AddN` in the graph with a fused operator. It is divided into two scenarios based on the number of inputs of `AddN`.

**Scenario 1: `AddN` has two inputs**

The 0th input of `AddN` comes from `Mul`, and the 1st input is `x2`. One input of `Mul` is a scalar or a tensor `x3` with shape `[1]`, and the other input is `x1`. After replacement, `FusedMulAddN` computes `y = x1 * x3[0] + x2`.

![AddN two-input fusion mode](./figures/mul_addn_fusion_pass_1.svg)

**Scenario 2: `AddN` when the number of Mul nodes is greater than 2**

Each input of `AddN` comes from a `Mul`. After replacement, the 0th inputs of all `Mul` nodes form the `x1` list in the input order of `AddN`, and the 1st inputs form the `x2` list. They are passed to `MulAddn`, whose attribute `N` is the number of inputs of `AddN`.

![AddN multi-input fusion mode](./figures/mul_addn_fusion_pass_2.svg)

The computation relationship is `y = sum(x1[i] * x2[i])`, where `i` ranges from 0 to `N - 1`.

## Constraints

- Version constraint: The compilation and runtime GE compiler version threshold for the open-source fusion rule is 9.0.0.
- Structure constraint: Each matched `Mul` has two inputs, and its output is consumed only by this `AddN`. The `_stream_label` of `Mul` and `AddN` must be the same, and is treated as an empty string when absent.
- Scenario 1: `Mul` must be connected to the 0th input of `AddN`. At least one input of `Mul` must be a 0-dimensional scalar or a tensor with shape `[1]`. When both inputs satisfy this, the 0th input is preferentially selected as `x3`. This branch does not additionally validate the data type and format. The actual supported range is subject to the `FusedMulAddN` operator.
- Scenario 2: The 3 to 16 inputs of `AddN` must all come from `Mul`. The data type of the two inputs of each `Mul` and the 0th input of `AddN` must be `FLOAT`, `FLOAT16`, or `BFLOAT16`, and the data format must be `ND`. The two inputs of each `Mul` are both 3-dimensional. The 3rd dimension of the 0th input is 1, the 2nd dimension of the 1st input is 1, and the 3rd dimension is not greater than 2040. Other shape and data type constraints follow the requirements of the `MulAddn` operator.

## Applicable Products

<!-- npu="950" id1 -->
<term>Ascend 950PR&950DT products</term>: Supports scenario 1.
<!-- end id1 -->

<!-- npu="A3" id2 -->
<term>Atlas A2 products</term> & <term>Atlas A3 products</term>: Support scenario 1 and scenario 2.
<!-- end id2 -->
