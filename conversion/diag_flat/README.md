# DiagFlat

## 产品支持情况

| 产品                                              | 是否支持 |
|:------------------------------------------------| :------: |
| <term>Ascend 960DT系列产品</term>          |    √     |
| <term>Ascend 950PR&950DT系列产品</term>          |    √     |
| <term>Atlas A3系列产品</term>    |    √     |
| <term>Atlas A2系列产品</term>    |    √     |
| <term>Atlas 200I/500 A2推理产品</term>             |    ×     |
| <term>Atlas推理系列产品</term>                       |    √     |
| <term>Atlas训练系列产品</term>                       |    √     |
| <term>KirinX90处理器系列产品</term> | √ |
| <term>Kirin9030处理器系列产品</term> | √ |

## 功能说明

- 算子功能：生成对角线张量。如果输入self为一维张量，则返回二维张量，self里元素为对角线值；如果输入self是二维及以上张量，则先进行扁平化（化简为一维张量），再转化为第一种场景处理。

## 参数说明

<table style="table-layout: fixed; width: 1043px"><colgroup>
<col style="width: 139px">
<col style="width: 146px">
<col style="width: 342px">
<col style="width: 320px">
<col style="width: 96px">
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
    <td>输入张量</td>
    <td>表示填充到对角线的向量，最大维度支持8维，支持非连续的Tensor。</td>
    <td>FLOAT、FLOAT16、DOUBLE、INT32、INT64、INT16、INT8、UINT8、BOOL、COMPLEX64、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>diagonal</td>
    <td>可选属性</td>
    <td>指定对角线位置，默认值为0。diagonal = 0表示主对角线，diagonal &gt; 0表示主对角线上方的对角线，diagonal &lt; 0表示主对角线下方的对角线。</td>
    <td>INT64</td>
    <td>-</td>
  </tr>
  <tr>
    <td>out</td>
    <td>输出张量</td>
    <td>输出的对角线张量。</td>
    <td>FLOAT、FLOAT16、DOUBLE、INT32、INT64、INT16、INT8、UINT8、BOOL、COMPLEX64、BFLOAT16</td>
    <td>ND</td>
  </tr>
</tbody>
</table>

- KirinX90处理器系列产品、Kirin9030处理器系列产品：self、out数据类型不支持COMPLEX、BFLOAT16。
- Atlas训练系列产品、Atlas推理系列产品：不支持BFLOAT16。

## 约束说明

- 输入self为一维张量时输出为二维方阵，边长 n = numel(self) + |diagonal|；self为二维及以上张量时先扁平化再按一维处理，输出同样为二维方阵。
- 空Tensor（numel(self) = 0）受支持：|diagonal| > 0时输出为 |diagonal| × |diagonal| 的全零方阵，|diagonal| = 0时输出为 0 × 0。
- diagonal 取值需满足 numel(self) + |diagonal| 不超出 int64 输出尺寸上限；diagonal 为 INT64_MIN 时按参数非法拒绝。

## 调用说明

| 调用方式  | 样例代码                                                    | 说明                                                         |
| --------- | ----------------------------------------------------------- | ------------------------------------------------------------ |
| aclnn API | [test_aclnn_diag_flat](./examples/test_aclnn_diag_flat.cpp) | 通过[aclnnDiagFlat](docs/aclnnDiagFlat.md)接口方式调用DiagFlat算子。 |
| GE图模式 | [test_geir_diag_flat](./examples/test_geir_diag_flat.cpp) | 通过[算子IR](./op_graph/diag_flat_proto.h)构图方式调用DiagFlat算子。 |
