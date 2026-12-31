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

English | [简体中文](README.md)

## Supported Products

| Product | Supported |
| --- | :---: |
| <term>Ascend 950PR & 950DT products</term> | √ |

## Function

TriangularSolve solves a triangular system for each broadcast batch. Each column of $B$ is a separate right-hand side.

$$
AX = B
$$

With `transpose=true`, the system is $A^{\mathsf T}X = B$. The `upper` flag selects the triangle before transposition.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Format |
| --- | --- | --- | --- | --- |
| A | Input | Coefficients of shape `(..., m, m)`. | FLOAT, BF16, DOUBLE, COMPLEX64, COMPLEX128 | ND |
| self | Input | Right-hand sides $B$ of shape `(..., m, n)`. | Same as A | ND |
| xOut | Output | Solution $X$ of shape `(..., m, n)` after broadcasting. | Same as A | ND |
| mOut | Optional output | Broadcast copy of A with its original diagonal and unused triangle. Pass `nullptr` to omit it. | Same as A | ND |
| upper | Attribute | Select the upper triangle if true (default) or the lower triangle if false. | BOOL | — |
| transpose | Attribute | Transpose the selected triangle. Defaults to false. | BOOL | — |
| unitriangular | Attribute | Treat diagonal entries as ones. Defaults to false. | BOOL | — |

## Constraints

- Tensor ranks must be 2 to 8. Batch axes must be broadcastable. Noncontiguous tensors are supported.
- A non-unit diagonal must have no zero entries.
- AI Core supports FLOAT and BF16. BF16 uses FLOAT arithmetic and requires $m \le 512$ and $n \le 536870911$.
- The ACLNN interface uses AI CPU for DOUBLE, COMPLEX64, and COMPLEX128. These types require `unitriangular=false`.

## Calling Instructions

| Interface | Example | Usage |
| --- | --- | --- |
| ACLNN | [C++ example](./examples/test_aclnn_triangular_solve.cpp) | Call [aclnnTriangularSolveGetWorkspaceSize](./docs/aclnnTriangularSolve_en.md) with `self` followed by `A`. Allocate the requested workspace and call `aclnnTriangularSolve`. |

## Contributions

| Contributor | Organization | Operator | Date | Contribution |
| --- | --- | --- | --- | --- |
| [递归智核](https://gitcode.com/gcw_DuyTZGvf) | 递归智核 | TriangularSolve | 2026/12/28 | Implemented and optimized the Ascend C kernel for Ascend 950PR and 950DT. |
