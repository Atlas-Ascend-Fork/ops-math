# FloorDiv

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                                   |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    √     |
| <term>Atlas训练系列产品</term>                              |    √     |

## 功能说明

- 算子功能：完成除法计算，对结果向下取整。
- 计算公式：

  $$
  y_i = \mathrm{floor}(\frac{x1_i}{x2_i})
  $$

## 参数说明

下表列出<term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>的AICore参数。aclnn接口支持的数据类型见对应的接口文档。

<table style="table-layout: fixed; width: 820px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 190px">
  <col style="width: 260px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x1</td>
      <td>输入</td>
      <td>被除数x1。</td>
      <td>FLOAT16、BFLOAT16、FLOAT、INT32、INT64、INT8、UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>除数x2。</td>
      <td>FLOAT16、BFLOAT16、FLOAT、INT32、INT64、INT8、UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>向下取整后的商y。</td>
      <td>FLOAT16、BFLOAT16、FLOAT、INT32、INT64、INT8、UINT8</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- GE图模式下支持动态shape，`-1`表示未知维度，`[-2]`表示未知rank。
- 其他产品的参数类型请参见[算子IR](./op_graph/floor_div_proto.h)和对应接口文档。
- <term>Atlas训练系列产品</term>：不支持BFLOAT16。

## 约束说明

- 在上述AICore实现中，x1、x2和y的数据类型必须一致。
- x1和x2的shape需满足[广播规则](../../docs/zh/context/broadcast_relationship.md)。
- <term>Ascend 950PR&950DT系列产品</term>的AICore支持非连续输入。直接调用Host Tiling时，输入张量各维长度须大于0。

## 调用说明

| 调用方式   | 样例代码                                       | 说明                                                                                 |
| ---------- | ---------------------------------------------- | ------------------------------------------------------------------------------------ |
| aclnn API  | [test\_aclnn\_floor\_divide](./examples/test_aclnn_floor_divide.cpp) <br> [test\_aclnn\_inplace\_floor\_divide](./examples/test_aclnn_inplace_floor_divide.cpp) | 通过[aclnnFloorDivide&aclnnInplaceFloorDivide](./docs/aclnnFloorDivide&aclnnInplaceFloorDivide.md)接口方式调用FloorDiv算子。 |
| aclnn API | [test\_aclnn\_floor\_divides](./examples/test_aclnn_floor_divides.cpp) <br> [test\_aclnn\_inplace\_floor\_divides](./examples/test_aclnn_inplace_floor_divides.cpp) | 通过[aclnnFloorDivides&aclnnInplaceFloorDivides](./docs/aclnnFloorDivides&aclnnInplaceFloorDivides.md)接口方式调用FloorDiv算子。 |
| GE图模式 | [test\_geir\_floor\_div](./examples/test_geir_floor_div.cpp)   | 通过[算子IR](./op_graph/floor_div_proto.h)构图方式调用FloorDiv算子，参见[算子调用](../../docs/zh/invocation/quick_op_invocation.md)完成编译和验证。 |
