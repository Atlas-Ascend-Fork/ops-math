# Roll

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

## Function Description

- Operator function: rolls the elements of the input tensor along the given dimensions by the given shifts.

For API parameters, data types, and product support, see [aclnnRoll_en](./docs/aclnnRoll_en.md).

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
      <td>x</td>
      <td>Input</td>
      <td>Raw input data.</td>
      <td>BFLOAT16, FLOAT16, FLOAT32, INT8, UINT8, INT32, INT64, UINT32, BOOL, INT16, COMPLEX64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>shifts</td>
      <td>Input</td>
      <td>Specifies the number of positions to roll along each dimension.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dims</td>
      <td>Input</td>
      <td>Specifies the dimensions along which to roll.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>Output</td>
      <td>Output data after rolling.</td>
      <td>BFLOAT16, FLOAT16, FLOAT32, INT8, UINT8, INT32, INT64, UINT32, BOOL, INT16, COMPLEX64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Ascend 950PR&950DT products</term>: x and out do not support INT16.

## Deliverables

| Deliverable | Location |
| :--- | :--- |
| aclnn API | [aclnn_roll.h](./op_api/aclnn_roll.h), [aclnn_roll.cpp](./op_api/aclnn_roll.cpp), with shared implementation [roll.h](./op_api/roll.h), [roll.cpp](./op_api/roll.cpp) |
| Ascend C implementation | [roll_apt.cpp](./op_kernel/roll_apt.cpp) (arch35, depends on [roll_struct.h](./op_kernel/arch35/roll_struct.h), [roll_simd.h](./op_kernel/arch35/roll_simd.h), [roll_simt.h](./op_kernel/arch35/roll_simt.h), [roll_gather_simd.h](./op_kernel/arch35/roll_gather_simd.h), [roll_hsplit.h](./op_kernel/arch35/roll_hsplit.h), [roll_unaligned_simd.h](./op_kernel/arch35/roll_unaligned_simd.h)) |
| Operator prototype | [roll_proto.h](./op_graph/roll_proto.h), [roll_graph_infer.cpp](./op_graph/roll_graph_infer.cpp) |
| API documentation | [aclnnRoll_en.md](./docs/aclnnRoll_en.md) |

## Constraint Description

None

## Invocation Description

| Invocation Method | Invocation Sample | Description |
| :--- | :--- | :--- |
| aclnn invocation | [test_aclnn_roll](./examples/test_aclnn_roll.cpp) | Invokes the Roll operator through the [aclnnRoll](./docs/aclnnRoll_en.md) API. |
| Graph-mode invocation | - | Invokes the Roll operator by building a graph through the [operator IR](./op_graph/roll_proto.h). |
