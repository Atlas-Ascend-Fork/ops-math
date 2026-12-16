# TransposeEmptyPermFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:40:10.431Z pushedAt=2026-11-25T07:56:49.774Z nl=2 -->

## Fusion Pattern

This fusion completes the default reverse-order semantics when the ONNX `Transpose` operator does not carry the `perm` attribute. It rewrites a `Transpose` node whose `perm` input is an empty Const in the graph into a `Transpose` node that carries a complete reverse perm (`perm = [rank-1, ..., 0]`, where rank is the number of dimensions of the data input `x`).

The `perm` attribute of ONNX `Transpose` is optional. When it is not provided, the input dimensions are reversed by default. The ONNX plugin cannot generate a reverse perm during parsing (when the input rank is unknown), so it keeps an empty perm Const (shape `{0}`) as a placeholder. The `TransposeInferShape` phase derives the output shape according to the reverse-order rule. This fusion runs after InferShape (when the rank is known) and replaces the empty perm Const with an independent Const node that carries the reverse perm, ensuring that downstream Tiling/Kernel can consume the complete perm.

The graph structures before and after fusion are as follows:

```mermaid
graph LR
    subgraph Before["before fusion"]
        x0["x"] --> T0["Transpose"]
        C0["Const(perm=[], shape={0})"] --> T0
        T0 --> y0["y"]
    end
    subgraph After["after fusion"]
        x1["x"] --> T1["Transpose"]
        C1["Const(perm=[rank-1, ..., 0], shape={rank})"] --> T1
        T1 --> y1["y"]
    end
    Before -. "TransposeEmptyPermFusionPass" .-> After
```

After the replacement, the `Transpose` node itself remains unchanged. Only the producer of its `perm` input changes from the empty Const to a new Const that carries the reverse perm. The new Const has a perm value of `[rank-1, ..., 0]` and a shape of `{rank}`, and its data type is the same as the original perm Const, which is INT32 or INT64. The original empty Const will be deleted after losing all consumers. The shape and dtype of `x` and the output shape remain unchanged.

## Constraints

- Structural constraints:
  - A `Transpose` node exists in the graph, with inputs `x` (data) and `perm` (Const), and output `y`.
  - The `perm` input must come from a `Const`/`Constant` node, and the shape of its value must be empty (shape size 0), indicating that ONNX does not provide perm.
  - The number of dimensions (rank) of `x` must be known and not less than 1. Skip the node when the rank is unknown or the input is a scalar.
- Data type constraints:
  - The data type of `perm` must be INT32 or INT64. For other data types, print a warning and skip.
  - The reverse perm maintains the same data type as the original `perm` Const.
- Other notes:
  - A `Transpose` node that explicitly provides a non-empty perm is not affected.
  - For an empty perm Const shared by multiple `Transpose` nodes, each `Transpose` obtains an independent reverse perm Const. The original shared Const will be deleted when it is no longer referenced by any consumer.

## Applicable Products

<!-- npu="960" id7 -->
Ascend 960DT products
<!-- end id7 -->
<!-- npu="950" id6 -->
Ascend 950PR&950DT products
<!-- end id6 -->
