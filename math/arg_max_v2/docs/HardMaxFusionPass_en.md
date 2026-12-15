# HardMaxPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:43:06.476Z pushedAt=2026-11-25T07:56:49.807Z nl=2 -->

## Fusion Pattern

This fusion replaces the `HardMax` operator in the graph with `ArgMaxD` or `ArgMaxV2`, and `OneHot` or `OneHotD`. It first computes the maximum value index along `axis`, then expands the index into a one-hot tensor. The output shape and data type are consistent with the input, where the selected position has a value of 1 and the remaining positions have a value of 0.

![HardMax fusion mode](./figures/hard_max_fusion_pass.svg)

- The choice between `ArgMaxD` and `ArgMaxV2` depends on the runtime support query for `ArgMaxD`: `ArgMaxD` is used when supported, and `ArgMaxV2` is used when unsupported or when the query fails.
- `OneHot` is used on Ascend 950PR&950DT and Ascend 960DT, and `OneHotD` is used in other cases. `depth` takes the dimension of the input shape at `axis`, and `on_value` and `off_value` are 1 and 0 respectively, consistent with the input type.

## Constraints

- Version constraint: the compilation and runtime GE compiler version threshold for the open-source fusion rule is 9.0.0.
- Data type constraint: the `HardMax` input supports only `FLOAT16` and `FLOAT`.
- Attribute constraint: `HardMax` must carry the `axis` attribute, whose value range is `[-rank, rank)`, where `rank` is the input dimension count. Negative values are converted to non-negative axes by adding `rank`.
- Shape and format constraint: `depth` is obtained from the `axis` dimension of the input shape. The replacement graph must also satisfy the shape, format, and deduction constraints of the selected `ArgMaxD`/`ArgMaxV2` and `OneHot`/`OneHotD` operators.

## Applicable Products

<!-- npu="950,960" id1 -->
Ascend 950PR&950DT products, Ascend 960DT products
<!-- end id1 -->

<!-- npu="A3" id2 -->
Atlas A2 products & Atlas A3 products
<!-- end id2 -->
