# LogicalNot

## 产品支持情况

| 产品                                              | 是否支持 |
|:------------------------------------------------| :------: |
| <term>Ascend 960DT系列产品</term>                |    √     |
| <term>Ascend 950PR&950DT系列产品</term>          |    √     |
| <term>Atlas A3系列产品</term>    |    √     |
| <term>Atlas A2系列产品</term>    |    √     |
| <term>Atlas 200I/500 A2推理产品</term>             |    ×     |
| <term>Atlas推理系列产品</term>                       |    √     |
| <term>Atlas训练系列产品</term>                       |    √     |

## 功能说明

- 算子功能：计算输入Tensor的逐元素逻辑非，零视为False，非零视为True。

- 计算公式：

  $$
  out[i]=
  \begin{cases}
  1, & \text{if } self[i]=0 \\
  0, & \text{if } self[i] \ne 0
  \end{cases}
  $$

接口参数、数据类型及产品支持情况详见[aclnnLogicalNot&aclnnInplaceLogicalNot](./docs/aclnnLogicalNot&aclnnInplaceLogicalNot.md)。

## 交付件

| 交付件 | 位置 |
| :--- | :--- |
| aclnn接口 | [aclnn_logical_not.h](./op_api/aclnn_logical_not.h)、[aclnn_logical_not.cpp](./op_api/aclnn_logical_not.cpp) |
| AscendC实现 | [logical_not_apt.cpp](./op_kernel/logical_not_apt.cpp)（arch35，依赖[logical_not_dag.h](./op_kernel/arch35/logical_not_dag.h)） |
| 算子原型 | [logical_not_proto.h](./op_graph/logical_not_proto.h) |
| 接口文档 | [aclnnLogicalNot&aclnnInplaceLogicalNot.md](./docs/aclnnLogicalNot&aclnnInplaceLogicalNot.md) |

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :--- | :--- | :--- |
| aclnn调用 | [test_aclnn_logical_not](./examples/test_aclnn_logical_not.cpp) | 通过aclnnLogicalNot或aclnnInplaceLogicalNot接口调用LogicalNot算子。 |
| 图模式调用 | [test_geir_logical_not](./examples/test_geir_logical_not.cpp) | 通过[算子IR](./op_graph/logical_not_proto.h)构图方式调用LogicalNot算子。 |
