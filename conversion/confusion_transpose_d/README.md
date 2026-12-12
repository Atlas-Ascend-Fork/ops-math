# ConfusionTransposeD

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
| <term>Ascend 960DT系列产品</term> | √ |
|<term>Ascend 950PR&950DT系列产品</term>|√|

## 功能说明

- 算子功能：融合reshape和transpose运算。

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
      <td>x</td>
      <td>输入</td>
      <td>输入张量。</td>
      <td>INT8、INT16、 INT32、 INT64、UINT8、UINT16、UINT32、UINT64、FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输出张量。</td>
      <td>与输入x保持一致。</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>perm</td>
      <td>属性</td>
      <td>转置后每根轴对应的转置前轴索引。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>shape</td>
      <td>属性</td>
      <td>reshape后的shape大小。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>transpose_first</td>
      <td>属性</td>
      <td>判断是否先执行transpose操作。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入和输出张量的秩、shape属性的长度均为1至8。
- perm中的元素必须唯一，取值范围为[0, len(perm) - 1]。transpose_first为true时，perm的长度必须等于x的秩。为false时，必须等于shape的长度。
- shape各维的乘积必须等于x的元素数。transpose_first为true时，输出形状为shape。为false时，输出形状为按perm重排后的shape。

## 调用说明

| 调用方式 | 样例代码                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn API | [test_aclnn_confusion_transpose.cpp](examples/arch35/test_aclnn_confusion_transpose.cpp) | 通过[aclnnConfusionTranspose](./docs/aclnnConfusionTranspose.md)接口方式调用ConfusionTransposeD算子。 |
| GE图模式 | - | 参见[ConfusionTransposeD的IR定义](op_graph/confusion_transpose_d_proto.h)。 |
