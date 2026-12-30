# MaskedFillRange

English | [简体中文](./README.md)

## Product Support Status

| Product | Supported |
| :--- | :-------: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

- Ascend 960DT products, Ascend 950PR&950DT products: Use the PyPTO implementation provided by this repository. The parameter constraints, empty tensor behavior, and examples below apply to this implementation.
- Atlas A3 products, Atlas A2 products: Supported by the built-in CANN operator library. Their constraints depend on the installed CANN version.

## Function Description

- The output `y` starts as a copy of `x`. In round `i`, the operator sets elements in the half-open intervals specified by `start` and `end` to `value[i]`. If intervals overlap, the last round that covers an element determines its value. Elements outside all intervals retain their original values.

- The first dimension of `start` and `end` gives the number of rounds (`rounds`), and the second gives the number of intervals per round (`B`). In round `i` (`0 ≤ i < rounds`), column `b` specifies the interval `[s, e)`, where `s = start[i, b]` and `e = end[i, b]`. The normalized axis `a` is `axis + dim(x)` if `axis < 0` and `axis` otherwise.

  - For 1-D and 2-D inputs and for 3-D inputs with `a = 2`, the operator clips the interval to `[0, D)` and fills along the last dimension.

    $$
    y[..., k] =
    \begin{cases}
    value[i], & \max(s, 0) \le k < \min(e, D)\\
    y[..., k], & \text{otherwise}
    \end{cases}
    $$

  - For 3-D inputs with `a = 0`, the operator fills the entire plane when the batch index `n` falls in `[s, e)`.

    $$
    y[n, :, :] =
    \begin{cases}
    value[i], & s \le n < e\\
    y[n, :, :], & \text{otherwise}
    \end{cases}
    $$

  - For 3-D inputs with `a = 1`, the operator fills the entire row when the channel index `c` falls in `[s, e)`.

    $$
    y[n, c, :] =
    \begin{cases}
    value[i], & s \le c < e\\
    y[n, c, :], & \text{otherwise}
    \end{cases}
    $$

| Shape of `x` | `a` | Column index `b` | Fill condition | Elements set to `value[i]` |
| --- | --- | --- | --- | --- |
| `(D,)` | 0 | 0 | `max(s, 0) ≤ k < min(e, D)` | `y[k]` |
| `(N, D)` | 0 or 1 | Row index `n` | `max(s, 0) ≤ k < min(e, D)` | `y[n, k]` |
| `(N, C, D)` | 0 | Batch index `n` | `s ≤ n < e` | `y[n, :, :]` |
| `(N, C, D)` | 1 | Batch index `n` | `s ≤ c < e` | `y[n, c, :]` |
| `(N, C, D)` | 2 | Batch index `n` | `max(s, 0) ≤ k < min(e, D)` | `y[n, :, k]` |

For 1-D inputs, only column 0 is used. For 2-D inputs, filling always applies to the last dimension. For 3-D inputs, all rows in the same batch share one interval. If `B < N`, rows or batches with `n ≥ B` retain their original values. If `B > N`, extra intervals are ignored.

## Parameter Description

<table style="table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 110px">
  <col style="width: 170px">
  <col style="width: 412px">
  <col style="width: 213px">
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
      <td>Input tensor of shape (D,), (N, D), or (N, C, D). It can be empty.</td>
      <td>FLOAT16, FLOAT, INT8, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>start</td>
      <td>Input</td>
      <td>Inclusive start indices of shape (rounds, B). Must be non-empty.</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>end</td>
      <td>Input</td>
      <td>Exclusive end indices. Must be non-empty and have the same shape as start.</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>value</td>
      <td>Input</td>
      <td>One fill value per round. Must be non-empty, have shape (rounds,), and match the data type of x.</td>
      <td>FLOAT16, FLOAT, INT8, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Has the same shape and data type as x. If x is empty, y is also empty.</td>
      <td>FLOAT16, FLOAT, INT8, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>Attribute</td>
      <td>Fill axis in [-dim(x), dim(x)), where negative values count backward from the last dimension. For 2-D inputs, filling always applies to the last dimension.</td>
      <td>INT</td>
      <td>-</td>
    </tr>
  </tbody></table>

## Constraint Description

- Input and output tensors can be non-contiguous.
- The input x can contain at most 1024 × 1024 × 1024 elements.
- Of the four inputs, only x can be empty. If any dimension of x has size 0, the operator skips filling and returns an empty tensor y with the same shape and data type as x. The following constraints still apply.
- Both rounds and B must be positive, and the product rounds × B must fit in INT64.
- rounds ≤ 128, and rounds × effective batch count ≤ 128. The effective batch count is 1 for 1-D inputs and min(B, N) for 2-D and 3-D inputs. When N = 0, use 1 for the capacity check.

## Invocation Description

| Invocation Method | Sample Code | Description |
| --- | --- | --- |
| GE graph mode | [test_geir_masked_fill_range](examples/test_geir_masked_fill_range.cpp) | Build a graph using the [operator IR](op_graph/masked_fill_range_proto.h) to invoke MaskedFillRange. |

In the example, x has shape (4, 8), all its elements are 1, and axis = -1. Both rounds set the elements at indices in [2, 6) of each row to 10. Each row of y is therefore [1, 1, 10, 10, 10, 10, 1, 1].

If the shapes of x and y are changed to (0, 8) and all other parameters stay the same, the output y is empty. The shapes of start and end remain (2, 4), and the shape of value remains (2,).
