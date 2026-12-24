# LogicalOr

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                             |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    √     |
| <term>Atlas训练系列产品</term>                              |    √     |

## 功能说明

算子功能：完成给定输入张量元素的逻辑或运算。当两个输入张量为非bool类型时，0被视为False，非0被视为True。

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
    </tr></thead>
  <tbody>
    <tr>
      <td>self</td>
      <td>输入</td>
      <td>待进行logical_or计算的入参。shape需要与other满足<a href="../../docs/zh/context/broadcast_relationship.md" target="_blank">broadcast关系</a>。</td>
      <td>BOOL、INT8、UINT8、INT16、INT32、INT64、FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>other</td>
      <td>输入</td>
      <td>待进行logical_or计算的入参。shape需要与self满足<a href="../../docs/zh/context/broadcast_relationship.md" target="_blank">broadcast关系</a>。</td>
      <td>BOOL、INT8、UINT8、INT16、INT32、INT64、FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>待进行logical_or计算的出参。shape与self、other广播之后的shape一致。</td>
      <td>BOOL</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Ascend 960DT系列产品</term>：支持所有数据类型（BOOL、INT8、UINT8、INT16、INT32、INT64、FLOAT16、BFLOAT16、FLOAT）。
- <term>Ascend 950PR&950DT系列产品</term>：支持所有数据类型（BOOL、INT8、UINT8、INT16、INT32、INT64、FLOAT16、BFLOAT16、FLOAT）。

- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>、<term>Atlas推理系列产品</term>、<term>Atlas训练系列产品</term>：
  - self和other数据类型仅支持BOOL。

## 约束说明

- 参数对应关系：本文档参数表中的 self / other / out 对应算子IR（GE图模式）的 x1 / x2 / y。
- 支持动态shape与动态rank。

## 调用说明

| 调用方式 | 样例代码                                                                   | 说明                                                 |
|--------------|------------------------------------------------------------------------|----------------------------------------------------|
| aclnn调用 | [test_aclnn_logical_or](./examples/test_aclnn_logical_or.cpp) | 通过[aclnnLogicalOr](./docs/aclnnLogicalOr&aclnnInplaceLogicalOr.md)接口方式调用LogicalOr算子。 |
| aclnn调用 | [test_aclnn_inplace_logical_or](./examples/test_aclnn_inplace_logical_or.cpp) | 通过[aclnnInplaceLogicalOr](./docs/aclnnLogicalOr&aclnnInplaceLogicalOr.md)接口方式调用LogicalOr算子。       |
| 图模式调用 | - | 通过[算子IR](./op_graph/logical_or_proto.h)构图方式调用LogicalOr算子。 |
