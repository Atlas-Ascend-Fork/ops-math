# DynamicStitch

English | [简体中文](./README.md)

## Product Support Status

| Product | Supported |
| ---- | :----: |
| Ascend 950PR&950DT products | √ |
| Atlas A3 training products | √ |
| Atlas A2 products | √ |

Ascend 950PR/950DT supports AI Core execution. For the AI CPU execution path on Atlas A2 and Atlas A3 training products, see the [operator IR](./op_graph/dynamic_stitch_proto.h).

## Function Description

- Operator function: writes each input slice to the output row specified by its index.
- Example: for `indices = [[1], [0]]` and `x = [[[1, 2]], [[3, 4]]]`, the output is `y = [[3, 4], [1, 2]]`.

## Parameter Description

The table lists the parameters supported by the Ascend 950 AI Core implementation.

<table>
  <thead>
    <tr>
      <th>Parameter Name</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Data Format</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>indices</td>
      <td>Dynamic input</td>
      <td>List of N tensors containing nonnegative indices.</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>Dynamic input</td>
      <td>List of N tensors of the same data type, paired with the tensors in indices.</td>
      <td>INT8, UINT8, INT16, UINT16, INT32, UINT32, INT64, UINT64, BOOL, FLOAT16, BF16, FLOAT, DOUBLE, COMPLEX64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Tensor containing the slices at their indexed rows.</td>
      <td>Same as x</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>N</td>
      <td>Optional attribute</td>
      <td>Number of input tensor pairs. Defaults to 1.</td>
      <td>INT</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## Constraint Description

- For each pair, `x[i].shape = indices[i].shape + suffix`, where `+` denotes shape concatenation. All pairs must share the same trailing shape, `suffix`.
- The output shape is `[max(indices) + 1] + suffix`. If all index tensors are empty, the output shape is `[0] + suffix`. Values in output rows that no index selects are unspecified.
- The AI Core platforms registered in the [operator definition](./op_host/dynamic_stitch_def.cpp) support 1 to 64 input pairs.

## Invocation Description

| Invocation Method | Sample Code | Description |
| --- | --- | --- |
| Graph-mode invocation | [test_geir_dynamic_stitch](./examples/test_geir_dynamic_stitch.cpp) | Registers dynamic inputs through the [operator IR](./op_graph/dynamic_stitch_proto.h) and executes the graph. |
