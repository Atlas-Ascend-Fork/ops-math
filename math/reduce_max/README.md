# ReduceMax

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | √ |
| <term>Atlas训练系列产品</term> | √ |

## 功能说明

- 算子功能：求取输入张量在指定维度上每个切片的最大值、所有元素中的最大值，或同一通道中的最大值。

接口参数、数据类型及产品支持情况详见[aclnnAmax](./docs/aclnnAmax.md)、[aclnnGlobalMaxPool](./docs/aclnnGlobalMaxPool.md)、[aclnnMax](./docs/aclnnMax.md)、[aclnnMaxV2](./docs/aclnnMaxV2.md)。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| self | 输入 | 输入张量。aclnnGlobalMaxPool仅支持FLOAT、FLOAT16、DOUBLE，其余接口支持本列列出的全部数据类型。 | FLOAT、FLOAT16、DOUBLE、INT8、INT16、INT32、INT64、UINT8、BOOL、BFLOAT16 | ND、NCHW、NCDHW（NCHW、NCDHW仅aclnnGlobalMaxPool支持） |
| dim | 输入 | aclnnAmax的归约轴，为空数组时表示对所有轴归约。 | INT32、INT64 | - |
| keepDim | 输入 | aclnnAmax中reduce轴的维度是否保留。 | BOOL | - |
| dims | 输入 | aclnnMaxV2的归约轴。 | INT32、INT64 | - |
| keepDims | 输入 | aclnnMaxV2中reduce轴的维度是否保留。 | BOOL | - |
| noopWithEmptyDims | 输入 | aclnnMaxV2中dims为空数组时的行为：为true时不进行归约，为false时对所有轴归约。 | BOOL | - |
| out | 输出 | 输出张量，数据类型与self一致。aclnnGlobalMaxPool的out前两维与self相同，其他维度均为1；aclnnMax的out元素个数为1。 | FLOAT、FLOAT16、DOUBLE、INT8、INT16、INT32、INT64、UINT8、BOOL、BFLOAT16 | ND、NCHW、NCDHW（NCHW、NCDHW仅aclnnGlobalMaxPool支持） |
| workspaceSize | 输出 | 返回需要在Device侧申请的workspace大小。 | - | - |
| executor | 输出 | 返回op执行器，包含了算子计算流程。 | - | - |

## 约束说明

- 确定性计算：aclnnAmax、aclnnGlobalMaxPool、aclnnMax、aclnnMaxV2默认确定性实现。
- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>、<term>Ascend 950PR&950DT系列产品</term>：aclnnAmax、aclnnMax、aclnnMaxV2支持BFLOAT16数据类型。<term>Atlas推理系列产品</term>、<term>Atlas训练系列产品</term>：aclnnAmax、aclnnMax、aclnnMaxV2不支持BFLOAT16数据类型。
- aclnnGlobalMaxPool仅支持FLOAT、FLOAT16、DOUBLE数据类型，self和out的数据类型、数据格式需要一致。
- aclnnAmax、aclnnMaxV2：被归约轴的长度需要非0，为0时aclnnAmax返回`ACLNN_ERR_PARAM_INVALID`；aclnnMaxV2在`dims`非空时返回`ACLNN_ERR_PARAM_INVALID`，在`dims`为空且`noopWithEmptyDims`为`false`时接口不返回错误码，也不写入`out`。
- aclnnMax：self为空Tensor时，接口返回`ACLNN_ERR_PARAM_INVALID`。out的数据类型需要与self一致，接口不校验两者是否一致，不一致时计算结果不正确。

## 交付件

| 交付件 | 位置 |
| :--- | :--- |
| aclnn接口 | [aclnn_amax.h](./op_api/aclnn_amax.h)、[aclnn_amax.cpp](./op_api/aclnn_amax.cpp)、[aclnn_global_max_pool.h](./op_api/aclnn_global_max_pool.h)、[aclnn_global_max_pool.cpp](./op_api/aclnn_global_max_pool.cpp)、[aclnn_max.h](./op_api/aclnn_max.h)、[aclnn_max.cpp](./op_api/aclnn_max.cpp)、[aclnn_max_v2.h](./op_api/aclnn_max_v2.h)、[aclnn_max_v2.cpp](./op_api/aclnn_max_v2.cpp)，共享实现[reduce_max.h](./op_api/reduce_max.h)、[reduce_max.cpp](./op_api/reduce_max.cpp) |
| Ascend C实现 | [reduce_max_apt.cpp](./op_kernel/reduce_max_apt.cpp)（arch35，依赖[reduce_max_dag.h](./op_kernel/arch35/reduce_max_dag.h)、[reduce_max_tiling_key.h](./op_kernel/arch35/reduce_max_tiling_key.h)） |
| 算子原型 | [reduce_max_proto.h](./op_graph/reduce_max_proto.h)、[reduce_max_graph_infer.cpp](./op_graph/reduce_max_graph_infer.cpp) |
| 接口文档 | [aclnnAmax.md](./docs/aclnnAmax.md)、[aclnnGlobalMaxPool.md](./docs/aclnnGlobalMaxPool.md)、[aclnnMax.md](./docs/aclnnMax.md)、[aclnnMaxV2.md](./docs/aclnnMaxV2.md) |

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :--- | :--- | :--- |
| aclnn调用 | [test_aclnn_amax](./examples/test_aclnn_amax.cpp) | 通过[aclnnAmax](./docs/aclnnAmax.md)接口方式调用ReduceMax算子。 |
| aclnn调用 | [test_aclnn_global_max_pool](./examples/test_aclnn_global_max_pool.cpp) | 通过[aclnnGlobalMaxPool](./docs/aclnnGlobalMaxPool.md)接口方式调用ReduceMax算子。 |
| aclnn调用 | [test_aclnn_max](./examples/test_aclnn_max.cpp) | 通过[aclnnMax](./docs/aclnnMax.md)接口方式调用ReduceMax算子。 |
| aclnn调用 | [test_aclnn_max_v2](./examples/test_aclnn_max_v2.cpp) | 通过[aclnnMaxV2](./docs/aclnnMaxV2.md)接口方式调用ReduceMax算子。 |
| 图模式调用 | - | 通过[算子IR](./op_graph/reduce_max_proto.h)构图方式调用ReduceMax算子。 |
