<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# TriangularSolve

[English](README_en.md) | 简体中文

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |

## 功能说明

TriangularSolve 对广播后的每个批次求解三角线性方程组。矩阵 $B$ 的每一列对应一个右端项。

$$
AX = B
$$

当 `transpose=true` 时，求解 $A^{\mathsf T}X = B$。`upper` 指定转置前使用的三角部分。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| A | 输入 | 系数矩阵，形状为 `(..., m, m)`。 | FLOAT、BF16、DOUBLE、COMPLEX64、COMPLEX128 | ND |
| self | 输入 | 右端项矩阵 $B$，形状为 `(..., m, n)`。 | 与 A 一致 | ND |
| xOut | 输出 | 解矩阵 $X$，广播后形状为 `(..., m, n)`。 | 与 A 一致 | ND |
| mOut | 可选输出 | 广播后的 A 的完整拷贝，保留原始对角线及未参与计算的元素。无需该输出时传入 `nullptr`。 | 与 A 一致 | ND |
| upper | 属性 | 默认为 true，使用上三角部分。为 false 时使用下三角部分。 | BOOL | — |
| transpose | 属性 | 是否对选中的三角部分进行转置，默认为 false。 | BOOL | — |
| unitriangular | 属性 | 是否将主对角线元素视为 1，默认为 false。 | BOOL | — |

## 约束说明

- 张量维数为 2 到 8，批次维度需满足广播规则，支持非连续张量。
- 当 `unitriangular=false` 时，主对角线元素不能为 0。
- AI Core 支持 FLOAT 和 BF16。BF16 使用 FLOAT 精度计算，要求 $m \le 512$ 且 $n \le 536870911$。
- ACLNN 接口通过 AI CPU 支持 DOUBLE、COMPLEX64 和 COMPLEX128，这些类型要求 `unitriangular=false`。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| --- | --- | --- |
| aclnn 接口 | [C++ 调用示例](./examples/test_aclnn_triangular_solve.cpp) | 调用 [aclnnTriangularSolveGetWorkspaceSize](./docs/aclnnTriangularSolve.md) 时依次传入 `self` 和 `A`，按返回值申请工作空间后调用 `aclnnTriangularSolve`。 |

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| --- | --- | --- | --- | --- |
| [递归智核](https://gitcode.com/gcw_DuyTZGvf) | 递归智核 | TriangularSolve | 2026/12/28 | 实现并优化 Ascend 950PR 和 950DT 的 Ascend C 内核。 |
