# ReduceMax

English | [简体中文](./README.md)

## Applicable Products

| Product | Supported |
| :--- | :---: |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | √ |
| <term>Atlas training products</term> | √ |

## Function Description

- Operator function: computes the maximum value of each slice along the given dimensions, the maximum of all elements, or the maximum over values in the same channel.

For API parameters, data types, and product support, see [aclnnAmax_en](./docs/aclnnAmax_en.md), [aclnnGlobalMaxPool_en](./docs/aclnnGlobalMaxPool_en.md), [aclnnMax_en](./docs/aclnnMax_en.md), and [aclnnMaxV2_en](./docs/aclnnMaxV2_en.md).

## Parameters

| Parameter | Input/Output/Attribute | Description | Data Type | Data Format |
| :--- | :--- | :--- | :--- | :--- |
| self | Input | Input tensor. Only FLOAT, FLOAT16, and DOUBLE are supported by aclnnGlobalMaxPool; the other APIs support all the data types listed in this column. | FLOAT, FLOAT16, DOUBLE, INT8, INT16, INT32, INT64, UINT8, BOOL, BFLOAT16 | ND, NCHW, NCDHW (NCHW and NCDHW are supported only by aclnnGlobalMaxPool) |
| dim | Input | Reduction axes of aclnnAmax. An empty array indicates that all axes are reduced. | INT64 | - |
| keepDim | Input | Whether the reduce axis dimension is retained in aclnnAmax. | BOOL | - |
| dims | Input | Reduction axes of aclnnMaxV2. | INT64 | - |
| keepDims | Input | Whether the reduce axis dimension is retained in aclnnMaxV2. | BOOL | - |
| noopWithEmptyDims | Input | Behavior when dims is an empty array in aclnnMaxV2: when it is true, no reduction is performed; when it is false, all axes are reduced. | BOOL | - |
| out | Output | Output tensor, with the same data type as self. For aclnnGlobalMaxPool, the first two dimensions of out are the same as those of self and the other dimensions are all 1. For aclnnMax, out contains exactly one element. | FLOAT, FLOAT16, DOUBLE, INT8, INT16, INT32, INT64, UINT8, BOOL, BFLOAT16 | ND, NCHW, NCDHW (NCHW and NCDHW are supported only by aclnnGlobalMaxPool) |
| workspaceSize | Output | Returns the workspace size that needs to be requested on the Device. | - | - |
| executor | Output | Returns the op executor, which contains the operator computation flow. | - | - |

## Constraints

- Deterministic computation: aclnnAmax, aclnnGlobalMaxPool, aclnnMax, and aclnnMaxV2 default to deterministic implementations.
- <term>Atlas A2 products</term>, <term>Atlas A3 products</term>, and <term>Ascend 950PR&950DT products</term>: aclnnAmax, aclnnMax, and aclnnMaxV2 support the BFLOAT16 data type. <term>Atlas inference products</term> and <term>Atlas training products</term>: aclnnAmax, aclnnMax, and aclnnMaxV2 do not support the BFLOAT16 data type.
- aclnnGlobalMaxPool supports only the FLOAT, FLOAT16, and DOUBLE data types, and self and out must have the same data type and data format.
- aclnnAmax and aclnnMaxV2: the reduction axes must be non-zero in length. When the length is 0, aclnnAmax returns `ACLNN_ERR_PARAM_INVALID` (except when `dim` is an empty array, in which case the API returns success without writing to `out`); aclnnMaxV2 returns `ACLNN_ERR_PARAM_INVALID` when `dims` is not empty, and returns no error code and does not write to `out` when `dims` is empty and `noopWithEmptyDims` is `false`.
- aclnnMax: when self is an empty tensor, the API returns `ACLNN_ERR_PARAM_INVALID`. The data type of out must be the same as that of self. The API does not validate this consistency, and the computation result is incorrect when they are inconsistent.

## Deliverables

| Deliverable | Location |
| :--- | :--- |
| aclnn API | [aclnn_amax.h](./op_api/aclnn_amax.h), [aclnn_amax.cpp](./op_api/aclnn_amax.cpp), [aclnn_global_max_pool.h](./op_api/aclnn_global_max_pool.h), [aclnn_global_max_pool.cpp](./op_api/aclnn_global_max_pool.cpp), [aclnn_max.h](./op_api/aclnn_max.h), [aclnn_max.cpp](./op_api/aclnn_max.cpp), [aclnn_max_v2.h](./op_api/aclnn_max_v2.h), [aclnn_max_v2.cpp](./op_api/aclnn_max_v2.cpp), with shared implementation [reduce_max.h](./op_api/reduce_max.h), [reduce_max.cpp](./op_api/reduce_max.cpp) |
| Ascend C implementation | [reduce_max_apt.cpp](./op_kernel/reduce_max_apt.cpp) (arch35, depends on [reduce_max_dag.h](./op_kernel/arch35/reduce_max_dag.h), [reduce_max_tiling_key.h](./op_kernel/arch35/reduce_max_tiling_key.h)) |
| Operator prototype | [reduce_max_proto.h](./op_graph/reduce_max_proto.h), [reduce_max_graph_infer.cpp](./op_graph/reduce_max_graph_infer.cpp) |
| API documentation | [aclnnAmax_en.md](./docs/aclnnAmax_en.md), [aclnnGlobalMaxPool_en.md](./docs/aclnnGlobalMaxPool_en.md), [aclnnMax_en.md](./docs/aclnnMax_en.md), [aclnnMaxV2_en.md](./docs/aclnnMaxV2_en.md) |

## Invocation Description

| Invocation Method | Invocation Sample | Description |
| :--- | :--- | :--- |
| aclnn invocation | [test_aclnn_amax](./examples/test_aclnn_amax.cpp) | Invokes the ReduceMax operator through the [aclnnAmax](./docs/aclnnAmax_en.md) API. |
| aclnn invocation | [test_aclnn_global_max_pool](./examples/test_aclnn_global_max_pool.cpp) | Invokes the ReduceMax operator through the [aclnnGlobalMaxPool](./docs/aclnnGlobalMaxPool_en.md) API. |
| aclnn invocation | [test_aclnn_max](./examples/test_aclnn_max.cpp) | Invokes the ReduceMax operator through the [aclnnMax](./docs/aclnnMax_en.md) API. |
| aclnn invocation | [test_aclnn_max_v2](./examples/test_aclnn_max_v2.cpp) | Invokes the ReduceMax operator through the [aclnnMaxV2](./docs/aclnnMaxV2_en.md) API. |
| Graph-mode invocation | - | Invokes the ReduceMax operator by building a graph through the [operator IR](./op_graph/reduce_max_proto.h). |
