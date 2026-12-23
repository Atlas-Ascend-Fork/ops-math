# Sub

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                             |     √      |
| <term>Ascend 950PR&950DT系列产品</term>                             |     √      |
| <term>Atlas A3系列产品</term>     |    √       |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    √     |
| <term>Atlas推理系列产品</term>                             |   √     |
| <term>Atlas训练系列产品</term>                              |   √     |

## 功能说明

* 算子功能：完成减法计算。
* 计算公式：

  $$
  y_{i} = x1_{i} - x2_{i}
  $$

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
      <td>x1</td>
      <td>输入</td>
      <td>待进行sub计算的入参，公式中的x1_i。</td>
      <td>FLOAT、FLOAT16、INT32、INT64、INT8、UINT8、BOOL、COMPLEX32、COMPLEX64、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>待进行sub计算的入参，公式中的x2_i。</td>
      <td>FLOAT、FLOAT16、INT32、INT64、INT8、UINT8、BOOL、COMPLEX32、COMPLEX64、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>待进行sub计算的出参，公式中的y_i。</td>
      <td>FLOAT、FLOAT16、INT32、INT64、INT8、UINT8、BOOL、COMPLEX32、COMPLEX64、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- Atlas训练系列产品、Atlas推理系列产品：不支持BFLOAT16。

## 约束说明

无

## 调用说明

| 调用方式 | 样例代码                                            | 说明                                                           |
|--------------|-------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_sub](./examples/test_aclnn_sub.cpp) | 通过[aclnnSub](./docs/aclnnSub&aclnnInplaceSub.md)接口方式调用Sub算子。 |
| 图模式调用 | [test_geir_sub](./examples/test_geir_sub.cpp) | 通过[算子IR](./op_graph/sub_proto.h)构图方式调用Sub算子。 |
