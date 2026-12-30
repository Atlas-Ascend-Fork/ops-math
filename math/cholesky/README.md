# Cholesky

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                                   |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：计算一个或多个实数对称正定矩阵的Cholesky分解。
- 当upper为false时，out为下三角矩阵，满足：

  $$
  self = out \times out^{H}
  $$

- 当upper为true时，out为上三角矩阵，满足：

  $$
  self = out^{H} \times out
  $$

## 参数说明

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
      <td>self</td>
      <td>输入</td>
      <td>表示传入的tensor，公式中的self。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>表示传出的tensor，公式中的out。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>upper</td>
      <td>属性</td>
      <td>可选属性，默认值false。true表示分解为上三角矩阵，false表示分解为下三角矩阵。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- self的维度必须在[2, 8]范围内，最后两维必须相等构成方阵，最后一维不超过8192。
- self须为实数对称正定矩阵。

## 调用说明

图模式调用仅支持AI CPU实现。

| 调用方式 | 样例代码                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn API | [test_aclnn_linalg_cholesky](./examples/test_aclnn_linalg_cholesky.cpp) | 通过[aclnnLinalgCholesky](./docs/aclnnLinalgCholesky.md)接口方式调用Cholesky算子。    |
