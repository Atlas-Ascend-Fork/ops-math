<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# ReduceAny

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :------: |
| Ascend 950PR&950DT系列产品 | √ |

## 功能说明

对于给定维度`dim`中的每一维，如果输入Tensor中该维度对应的任意元素计算为True，则返回True，否则返回False。如果`keepdim`为True，则输出Tensor的维度与输入相同，否则，`dim`维将会被压缩，导致输出Tensor减少`len(dim)`个维度。

例如：输入Tensor的shape是$(A\times B \times C \times D)$，`dim`值为[0, 2]，则输出Tensor的shape是$(B \times D)$，输出Tensor比输入少两维。

## 参数说明

<table style="table-layout: fixed; width: 1494px"><colgroup>
    <col style="width: 154px">
    <col style="width: 125px">
    <col style="width: 259px">
    <col style="width: 334px">
    <col style="width: 124px">
    </colgroup>
    <thead>
      <tr>
        <th>参数名</th>
        <th>输入/输出</th>
        <th>描述</th>
        <th>数据类型</th>
        <th>数据格式</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>self</td>
        <td>输入</td>
        <td>输入Tensor。</td>
        <td>BOOL、INT8、UINT8、INT16、INT32、INT64、BFLOAT16、FLOAT16、FLOAT、DOUBLE</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>dim</td>
        <td>输入</td>
        <td>需要压缩的维度。</td>
        <td>INT64</td>
        <td>-</td>
      </tr>
      <tr>
        <td>keepdim</td>
        <td>输入</td>
        <td>reduce轴的维度是否保留。</td>
        <td>BOOL</td>
        <td>-</td>
      </tr>
      <tr>
        <td>out</td>
        <td>输出</td>
        <td>输出Tensor。</td>
        <td>BOOL、UINT8</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>输出</td>
        <td>返回需要在Device侧申请的workspace大小。</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>输出</td>
        <td>返回op执行器，包含了算子计算流程。</td>
        <td>-</td>
        <td>-</td>
      </tr>
    </tbody>
    </table>

## 约束说明

无

## 调用说明

| 调用方式   | 样例代码                                                                         | 说明                                               |
| ---------------- |------------------------------------------------------------------------------|--------------------------------------------------|
| aclnn接口  | [test_aclnn_any.cpp](examples/test_aclnn_any.cpp) | 通过[aclnnAny](docs/aclnnAny.md)接口方式调用ReduceAny算子。 |
| 图模式 | [test_geir_reduce_any.cpp](examples/test_geir_reduce_any.cpp) | 通过 GE 图调用 ReduceAny 算子。 |

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| :--- | :--- | :--- | :--- | :--- |
| 递归智核 | 递归智核 | ReduceAny | 2026/12/28 | 实现并优化 Ascend 950PR&950DT 系列产品 ReduceAny 快速归约调度、AI Core 内核与单元测试。 |
