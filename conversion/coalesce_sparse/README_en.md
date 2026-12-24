# CoalesceSparse

English | [简体中文](./README.md)

## Product Support Status

| Product                                              | Supported |
|:------------------------------------------------| :------: |
| <term>Ascend 960DT products</term>                |    √     |
| <term>Ascend 950PR&950DT products</term>          |    √     |
| <term>Atlas A3 products</term>    |    √     |
| <term>Atlas A2 products</term>    |    √     |
| <term>Atlas 200I/500 A2 inference products</term>             |    ×     |
| <term>Atlas inference products</term>                       |    ×     |
| <term>Atlas training products</term>                       |    ×     |

## Function Description

- Operator function: accumulates and sums the values of the same coordinate points, thereby reducing the memory size of the Coo_Tensor.

## Parameter Description

<table style="table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 140px">
  <col style="width: 140px">
  <col style="width: 180px">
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
      <td>unique_len</td>
      <td>Input</td>
      <td>A one-dimensional tensor after deduplication, with rank 1. Dim 0 is U, the number of groups after deduplication. The tensor values are unused.</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>unique_indices</td>
      <td>Input</td>
      <td>A one-dimensional mapping array with rank 1 and the same length as the original entry count n. Item i is the output group id of original entry i, and the value range is [0, U). Duplicate entries may share a group id. For example, if entries 0 and 2 share coordinates, unique_indices may be [0, 1, 0].</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>Input</td>
      <td>Index array with rank 2 and shape [n, m]. n is the original entry count and m is the coordinate length of each entry.</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>values</td>
      <td>Input</td>
      <td>Element values of each coordinate. Dim 0 equals n. The remaining dimensions are the value shape of one coordinate. When values is one-dimensional, each coordinate maps to a scalar.</td>
      <td>INT32, FLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>new_indices</td>
      <td>Output</td>
      <td>Merged index array with rank 2 and shape [U, m].</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>new_values</td>
      <td>Output</td>
      <td>Merged element values. Dim 0 is U, and the remaining dimensions match values. The tensor must be zeroed before invocation.</td>
      <td>INT32, FLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraint Description

- The operator can be called only from the PyTorch side. To use the aclnn API, you need to manually construct the unique_indices input parameter and ensure that the new_values tensor has been set to all zeros before the kernel is invoked.
- The indices value after re-indexing cannot exceed the upper limit of int32.
- The caller must ensure that `new_indices` and `new_values` have enough storage for all results after deduplication.

## Invocation Description

| Invocation Method  | Sample Code                                                     | Description                                                         |
| --------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| aclnn invocation | [test_aclnn_coalesce_sparse](./examples/test_aclnn_coalesce_sparse.cpp)   | Invokes the CoalesceSparse operator through the aclnnCoalesceSparse API. |
| Graph mode | [test_geir_coalesce_sparse](examples/test_geir_coalesce_sparse.cpp) | Invokes the CoalesceSparse operator by constructing a graph through the [operator IR](op_graph/coalesce_sparse_proto.h). |
