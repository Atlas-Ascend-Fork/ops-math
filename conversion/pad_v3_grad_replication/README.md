# PadV3GradReplication

## 产品支持情况

| 产品                                              | 是否支持 |
|:------------------------------------------------| :------: |
| <term>Ascend 960DT系列产品</term>          |    √     |
| <term>Ascend 950PR&950DT系列产品</term>          |    √     |
| <term>Atlas A3系列产品</term>    |    √     |
| <term>Atlas A2系列产品</term>    |    √     |
| <term>Atlas 200I/500 A2推理产品</term>             |    ×     |
| <term>Atlas推理系列产品</term>                       |    ×     |
| <term>Atlas训练系列产品</term>                       |    ×     |

## 功能说明

- 算子功能：replication_pad3d的反向传播。

## 参数说明

<table class="tg" style="undefined;table-layout: fixed; width: 922px"><colgroup>
<col style="width: 168.333333px">
<col style="width: 116.666666px">
<col style="width: 305.666666px">
<col style="width: 233.666666px">
<col style="width: 97.666666px">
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
    <td>gradOutput</td>
    <td>输入</td>
    <td>replication_pad3d的正向传播，shape支持4维或5维且维度需要与self和gradInput保持一致。</td>
    <td>FLOAT16、FLOAT32、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>self</td>
    <td>输入</td>
    <td>shape支持4维或5维且维度需要与gradOutput和gradInput保持一致，shape与gradInput一致。</td>
    <td>FLOAT16、FLOAT32、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>padding</td>
    <td>输入</td>
    <td>padding长度为6，依次表示三维张量左右、上下、前后需要填充的值（左右对应最后一维，上下对应倒数第二维，前后对应倒数第三维）；数据类型为FLOAT16、FLOAT32、BFLOAT16时，padding各元素须大于等于0。</td>
    <td>INT64</td>
    <td>-</td>
  </tr>
  <tr>
    <td>gradInput</td>
    <td>输出</td>
    <td>shape支持4维或5维，且维度、数据类型与self保持一致。</td>
    <td>FLOAT16、FLOAT32、BFLOAT16</td>
    <td>ND</td>
  </tr>
</tbody></table>


## 约束说明

- gradOutput、self、gradInput 的数据类型需保持一致。
- gradOutput、self、gradInput 的维度仅支持4维或5维。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn调用 | [test_aclnn_pad_v3_grad_replication](examples/test_aclnn_pad_v3_grad_replication.cpp) | 通过[aclnnReplicationPad3dBackward](docs/aclnnReplicationPad3dBackward.md)接口方式调用PadV3GradReplication算子。    |
