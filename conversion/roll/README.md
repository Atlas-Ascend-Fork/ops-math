# Roll

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | √ |
| <term>Atlas训练系列产品</term> | √ |

## 功能说明

- 算子功能：沿给定维度按给定的移位量循环移动Tensor中的元素。

接口参数、数据类型及产品支持情况详见[aclnnRoll](./docs/aclnnRoll.md)。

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
      <td>x</td>
      <td>输入</td>
      <td>输入的原始数据。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32、INT8、UINT8、INT32、INT64、UINT32、BOOL、INT16、COMPLEX64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>shifts</td>
      <td>输入</td>
      <td>指定每个维度上要滚动的步数。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dims</td>
      <td>输入</td>
      <td>指定要滚动的维度。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>滚动处理后的输出数据。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32、INT8、UINT8、INT32、INT64、UINT32、BOOL、INT16、COMPLEX64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Ascend 950PR&950DT系列产品</term>：x、out不支持INT16。

## 交付件

| 交付件 | 位置 |
| :--- | :--- |
| aclnn接口 | [aclnn_roll.h](./op_api/aclnn_roll.h)、[aclnn_roll.cpp](./op_api/aclnn_roll.cpp)，共享实现[roll.h](./op_api/roll.h)、[roll.cpp](./op_api/roll.cpp) |
| AscendC实现 | [roll_apt.cpp](./op_kernel/roll_apt.cpp)（arch35，依赖[roll_struct.h](./op_kernel/arch35/roll_struct.h)、[roll_simd.h](./op_kernel/arch35/roll_simd.h)、[roll_simt.h](./op_kernel/arch35/roll_simt.h)、[roll_gather_simd.h](./op_kernel/arch35/roll_gather_simd.h)、[roll_hsplit.h](./op_kernel/arch35/roll_hsplit.h)、[roll_unaligned_simd.h](./op_kernel/arch35/roll_unaligned_simd.h)） |
| 算子原型 | [roll_proto.h](./op_graph/roll_proto.h)、[roll_graph_infer.cpp](./op_graph/roll_graph_infer.cpp) |
| 接口文档 | [aclnnRoll.md](./docs/aclnnRoll.md) |

## 约束说明

无

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| aclnn调用 | [test_aclnn_roll](./examples/test_aclnn_roll.cpp) | 通过[aclnnRoll](./docs/aclnnRoll.md)接口方式调用Roll算子。 |
| 图模式调用 | - | 通过[算子IR](./op_graph/roll_proto.h)构图方式调用Roll算子。 |
