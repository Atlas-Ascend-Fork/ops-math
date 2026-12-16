# Bias

English | [简体中文](./README.md)

## Product Support Status

| Product | Supported |
| ---- | :----: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | √ |
| <term>Atlas inference products</term> | √ |
| <term>Atlas training products</term> | √ |

## Function Description

- Operator function: Bias derives the logical broadcast shape of `bias` according to `axis`, `num_axes`, and `bias_from_blob`, and computes `y = x + broadcast(bias)`.

The computation formula is as follows:

$$
y_i = x_i + bias_i
$$

The derivation rules of `broadcast(bias)` are as follows:

- If `axis < 0`, execute `axis += rank(x)` first.
- If `bias_from_blob = true` and `num_axes = -1`, `broadcast_shape = [1] * axis + shape(bias)`.
- If `bias_from_blob = true` and `num_axes = 0`, `broadcast_shape = [1] * rank(x)`.
- If `bias_from_blob = true` and `num_axes > 0`, `broadcast_shape = [1] * axis + shape(bias) + [1] * (rank(x) - axis - num_axes)`.
- If `bias_from_blob = false` and `bias` contains a single element, `broadcast_shape = [1] * rank(x)`.
- For other scenarios where `bias_from_blob = false`, `broadcast_shape = [1] * axis + shape(bias) + [1] * (rank(x) - axis - rank(bias))`.

## Parameter Description

<table style="table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 380px">
  <col style="width: 250px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter Name</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Data Format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>Input</td>
      <td>Input tensor for the Bias computation.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND, NC1HWC0</td>
    </tr>
    <tr>
      <td>bias</td>
      <td>Input</td>
      <td>Bias tensor that is broadcast according to the attributes and then added to x.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND, NC1HWC0</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>Attribute</td>
      <td>Starting alignment axis of the logical shape of bias. The default value is 1.</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>num_axes</td>
      <td>Attribute</td>
      <td>Number of axes covered by bias. The default value is 1; -1, 0, and positive integers are supported.</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>bias_from_blob</td>
      <td>Attribute</td>
      <td>Whether to derive the logical broadcast shape according to the blob bias rules. The default value is true.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output tensor, whose shape and data type follow those of x.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND, NC1HWC0</td>
    </tr>
  </tbody></table>

## Constraint Description

- The ND and NC1HWC0 data formats are supported (NC1HWC0 is supported for 4D inputs), as well as inputs and outputs of the same data type among FLOAT, FLOAT16, and BFLOAT16; mixed data types are not supported.
- After attribute-based derivation, each dimension of `bias` must be 1, or the same as the corresponding dimension of `x`.
- `x` supports 0 to 8 dimensions, and the rank of `bias` must not exceed the rank of `x`.
- Dynamic shape is supported: a dimension of -1 in `x` or `bias` means the dimension is unknown, and -2 means the rank is unknown. During shape inference, -1 and -2 are propagated as-is and the output shape equals the shape of `x`; `bias` and `x` are not compared dimension by dimension on unknown dimensions, and the actual values are validated at the tiling stage with the concrete shapes.

### Exception Validation

| Violated Condition | Validation Stage | Error Behavior |
| :----------------- | :--------------- | :------------- |
| Required input `x`, `bias` or output `y` is missing | Host shape / dtype inference | Returns `GRAPH_FAILED` and logs a null pointer error |
| The data type of `x` is not FLOAT, FLOAT16 or BFLOAT16 | Host dtype inference; Host Tiling | Returns `GRAPH_FAILED`, reported as `EZ0019` with a dtype validation log |
| The data types of `x` and `bias` differ | Host dtype inference; Host Tiling | Returns `GRAPH_FAILED`, reported as `EZ0021` with a dtype validation log |
| The rank of `x` is greater than 8 | Host shape inference; Host Tiling | Returns `GRAPH_FAILED`, reported as `EZ0011` with a dimension validation log |
| `axis` is not within `[-rank(x), rank(x)-1]` | Host shape inference; Host Tiling | Returns `GRAPH_FAILED`, reported as `EZ0024` with an attribute validation log |
| `num_axes` is less than -1 | Host shape inference; Host Tiling | Returns `GRAPH_FAILED`, reported as `EZ0024` with an attribute validation log |
| `axis + num_axes` exceeds `rank(x)` | Host shape inference; Host Tiling | Returns `GRAPH_FAILED`, reported as `EZ0024` with an attribute validation log |
| The rank of `bias` does not match the result derived from `axis`, `num_axes` and `bias_from_blob` | Host shape inference; Host Tiling | Returns `GRAPH_FAILED`, reported as `EZ0011` with a shape validation log |
| After attribute-based broadcasting, a dimension of `bias` is neither 1 nor equal to the corresponding dimension of `x` | Host shape inference; Host Tiling | Returns `GRAPH_FAILED`, reported as `EZ0009` with a shape validation log |

> Note: When `x` or `bias` contains -1 (unknown dimension) or -2 (unknown rank), Host shape inference skips the shape and attribute checks above, and they are performed at the Host Tiling stage with the concrete shapes. Error codes are wrapped by the graph compilation or runtime framework; some integration paths may only return `GRAPH_FAILED` and keep the detailed log.

## Invocation Description

| Invocation Method | Invocation Sample | Description |
| ---- | ---- | ---- |
| Graph-mode invocation | [test_geir_bias](./examples/test_geir_bias.cpp) | Invokes the Bias operator by building a graph through the [operator IR](./op_graph/bias_proto.h). |
