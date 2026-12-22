# ReduceMin

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | √ |
| <term>Atlas训练系列产品</term> | √ |

- <term>Atlas推理系列产品</term>：不支持aclnnAminmaxDim、aclnnAminmaxAll。

## 功能说明

- 算子功能：求取输入张量在指定维度上每个切片的最小值，或在指定维度、所有维度上同时返回最小值与最大值，或返回所有元素中的最小值。

接口参数、数据类型及产品支持情况详见[aclnnAmin](./docs/aclnnAmin.md)、[aclnnAminmax](./docs/aclnnAminmax.md)、[aclnnAminmaxAll](./docs/aclnnAminmaxAll.md)、[aclnnAminmaxDim](./docs/aclnnAminmaxDim.md)、[aclnnMin](./docs/aclnnMin.md)。

## 参数说明

<table style="table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>self</td>
      <td>输入</td>
      <td>输入张量。</td>
      <td>FLOAT、BFLOAT16、FLOAT16、DOUBLE、INT8、INT16、INT32、INT64、UINT8、BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dim</td>
      <td>输入</td>
      <td>指定归约维度，用于aclnnAmin、aclnnAminmax、aclnnAminmaxDim。</td>
      <td>INT32、INT64（aclnnAminmaxDim为INT64）</td>
      <td>-</td>
    </tr>
    <tr>
      <td>keepDim</td>
      <td>输入</td>
      <td>指定是否保留归约维度，用于aclnnAmin、aclnnAminmax、aclnnAminmaxDim。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>最小值输出张量，用于aclnnAmin、aclnnMin。</td>
      <td>FLOAT、BFLOAT16、FLOAT16、DOUBLE、INT8、INT16、INT32、INT64、UINT8、BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>minOut</td>
      <td>输出</td>
      <td>最小值输出张量，用于aclnnAminmax、aclnnAminmaxDim、aclnnAminmaxAll。</td>
      <td>FLOAT、BFLOAT16、FLOAT16、DOUBLE、INT8、INT16、INT32、INT64、UINT8、BOOL</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>maxOut</td>
      <td>输出</td>
      <td>最大值输出张量，用于aclnnAminmax、aclnnAminmaxDim、aclnnAminmaxAll。</td>
      <td>FLOAT、BFLOAT16、FLOAT16、DOUBLE、INT8、INT16、INT32、INT64、UINT8、BOOL</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 交付件

| 交付件 | 位置 |
| :--- | :--- |
| aclnn接口 | [aclnn_amin.h](./op_api/aclnn_amin.h)、[aclnn_amin.cpp](./op_api/aclnn_amin.cpp)、[aclnn_aminmax.h](./op_api/aclnn_aminmax.h)、[aclnn_aminmax.cpp](./op_api/aclnn_aminmax.cpp)、[aclnn_aminmax_all.h](./op_api/aclnn_aminmax_all.h)、[aclnn_aminmax_all.cpp](./op_api/aclnn_aminmax_all.cpp)、[aclnn_aminmax_dim.h](./op_api/aclnn_aminmax_dim.h)、[aclnn_aminmax_dim.cpp](./op_api/aclnn_aminmax_dim.cpp)、[aclnn_min.h](./op_api/aclnn_min.h)、[aclnn_min.cpp](./op_api/aclnn_min.cpp)，共享实现[reduce_min.h](./op_api/reduce_min.h)、[reduce_min.cpp](./op_api/reduce_min.cpp) |
| AscendC实现 | [reduce_min_apt.cpp](./op_kernel/reduce_min_apt.cpp)（arch35，依赖[reduce_min_dag.h](./op_kernel/arch35/reduce_min_dag.h)、[reduce_min_tiling_key.h](./op_kernel/arch35/reduce_min_tiling_key.h)） |
| 算子原型 | [reduce_min_proto.h](./op_graph/reduce_min_proto.h)、[reduce_min_graph_infer.cpp](./op_graph/reduce_min_graph_infer.cpp) |
| 接口文档 | [aclnnAmin.md](./docs/aclnnAmin.md)、[aclnnAminmax.md](./docs/aclnnAminmax.md)、[aclnnAminmaxAll.md](./docs/aclnnAminmaxAll.md)、[aclnnAminmaxDim.md](./docs/aclnnAminmaxDim.md)、[aclnnMin.md](./docs/aclnnMin.md) |

## 约束说明

无

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| aclnn调用 | [test_aclnn_amin](./examples/test_aclnn_amin.cpp) | 通过[aclnnAmin](./docs/aclnnAmin.md)接口方式调用ReduceMin算子。 |
| aclnn调用 | [test_aclnn_aminmax](./examples/test_aclnn_aminmax.cpp) | 通过[aclnnAminmax](./docs/aclnnAminmax.md)接口方式调用ReduceMin算子。 |
| aclnn调用 | [test_aclnn_aminmax_all](./examples/test_aclnn_aminmax_all.cpp) | 通过[aclnnAminmaxAll](./docs/aclnnAminmaxAll.md)接口方式调用ReduceMin算子。 |
| aclnn调用 | [test_aclnn_aminmax_dim](./examples/test_aclnn_aminmax_dim.cpp) | 通过[aclnnAminmaxDim](./docs/aclnnAminmaxDim.md)接口方式调用ReduceMin算子。 |
| aclnn调用 | [test_aclnn_min](./examples/test_aclnn_min.cpp) | 通过[aclnnMin](./docs/aclnnMin.md)接口方式调用ReduceMin算子。 |
| 图模式调用 | - | 通过[算子IR](./op_graph/reduce_min_proto.h)构图方式调用ReduceMin算子。 |
