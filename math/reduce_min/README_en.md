# ReduceMin

English | [简体中文](./README.md)

## Product Support Status

| Product | Supported |
| :--- | :---: |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | √ |
| <term>Atlas training products</term> | √ |

- <term>Atlas inference products</term>: aclnnAminmaxDim and aclnnAminmaxAll are not supported.

## Function Description

- Operator function: computes the minimum value of each slice along the given dimensions, the minimum and maximum along the given or all dimensions, or the minimum of all elements.

For API parameters, data types, and product support, see [aclnnAmin_en](./docs/aclnnAmin_en.md), [aclnnAminmax_en](./docs/aclnnAminmax_en.md), [aclnnAminmaxAll_en](./docs/aclnnAminmaxAll_en.md), [aclnnAminmaxDim_en](./docs/aclnnAminmaxDim_en.md), and [aclnnMin_en](./docs/aclnnMin_en.md).

## Parameter Description

<table style="table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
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
      <td>self</td>
      <td>Input</td>
      <td>Input tensor.</td>
      <td>FLOAT, BFLOAT16, FLOAT16, DOUBLE, INT8, INT16, INT32, INT64, UINT8, BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dim</td>
      <td>Input</td>
      <td>Specifies the reduce dimensions. It is used by aclnnAmin, aclnnAminmax, and aclnnAminmaxDim.</td>
      <td>INT32, INT64 (INT64 for aclnnAminmaxDim)</td>
      <td>-</td>
    </tr>
    <tr>
      <td>keepDim</td>
      <td>Input</td>
      <td>Specifies whether to retain the reduced dimensions. It is used by aclnnAmin, aclnnAminmax, and aclnnAminmaxDim.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>Output</td>
      <td>Output tensor of the minimum values. It is used by aclnnAmin and aclnnMin.</td>
      <td>FLOAT, BFLOAT16, FLOAT16, DOUBLE, INT8, INT16, INT32, INT64, UINT8, BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>minOut</td>
      <td>Output</td>
      <td>Output tensor of the minimum values. It is used by aclnnAminmax, aclnnAminmaxDim, and aclnnAminmaxAll.</td>
      <td>FLOAT, BFLOAT16, FLOAT16, DOUBLE, INT8, INT16, INT32, INT64, UINT8, BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>maxOut</td>
      <td>Output</td>
      <td>Output tensor of the maximum values. It is used by aclnnAminmax, aclnnAminmaxDim, and aclnnAminmaxAll.</td>
      <td>FLOAT, BFLOAT16, FLOAT16, DOUBLE, INT8, INT16, INT32, INT64, UINT8, BOOL</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Deliverables

| Deliverable | Location |
| :--- | :--- |
| aclnn API | [aclnn_amin.h](./op_api/aclnn_amin.h), [aclnn_amin.cpp](./op_api/aclnn_amin.cpp), [aclnn_aminmax.h](./op_api/aclnn_aminmax.h), [aclnn_aminmax.cpp](./op_api/aclnn_aminmax.cpp), [aclnn_aminmax_all.h](./op_api/aclnn_aminmax_all.h), [aclnn_aminmax_all.cpp](./op_api/aclnn_aminmax_all.cpp), [aclnn_aminmax_dim.h](./op_api/aclnn_aminmax_dim.h), [aclnn_aminmax_dim.cpp](./op_api/aclnn_aminmax_dim.cpp), [aclnn_min.h](./op_api/aclnn_min.h), [aclnn_min.cpp](./op_api/aclnn_min.cpp), with shared implementation [reduce_min.h](./op_api/reduce_min.h), [reduce_min.cpp](./op_api/reduce_min.cpp) |
| Ascend C implementation | [reduce_min_apt.cpp](./op_kernel/reduce_min_apt.cpp) (arch35, depends on [reduce_min_dag.h](./op_kernel/arch35/reduce_min_dag.h), [reduce_min_tiling_key.h](./op_kernel/arch35/reduce_min_tiling_key.h)) |
| Operator prototype | [reduce_min_proto.h](./op_graph/reduce_min_proto.h), [reduce_min_graph_infer.cpp](./op_graph/reduce_min_graph_infer.cpp) |
| API documentation | [aclnnAmin_en.md](./docs/aclnnAmin_en.md), [aclnnAminmax_en.md](./docs/aclnnAminmax_en.md), [aclnnAminmaxAll_en.md](./docs/aclnnAminmaxAll_en.md), [aclnnAminmaxDim_en.md](./docs/aclnnAminmaxDim_en.md), [aclnnMin_en.md](./docs/aclnnMin_en.md) |

## Constraint Description

None

## Invocation Description

| Invocation Method | Invocation Sample | Description |
| :--- | :--- | :--- |
| aclnn invocation | [test_aclnn_amin](./examples/test_aclnn_amin.cpp) | Invokes the ReduceMin operator through the [aclnnAmin](./docs/aclnnAmin_en.md) API. |
| aclnn invocation | [test_aclnn_aminmax](./examples/test_aclnn_aminmax.cpp) | Invokes the ReduceMin operator through the [aclnnAminmax](./docs/aclnnAminmax_en.md) API. |
| aclnn invocation | [test_aclnn_aminmax_all](./examples/test_aclnn_aminmax_all.cpp) | Invokes the ReduceMin operator through the [aclnnAminmaxAll](./docs/aclnnAminmaxAll_en.md) API. |
| aclnn invocation | [test_aclnn_aminmax_dim](./examples/test_aclnn_aminmax_dim.cpp) | Invokes the ReduceMin operator through the [aclnnAminmaxDim](./docs/aclnnAminmaxDim_en.md) API. |
| aclnn invocation | [test_aclnn_min](./examples/test_aclnn_min.cpp) | Invokes the ReduceMin operator through the [aclnnMin](./docs/aclnnMin_en.md) API. |
| Graph-mode invocation | - | Invokes the ReduceMin operator by building a graph through the [operator IR](./op_graph/reduce_min_proto.h). |
