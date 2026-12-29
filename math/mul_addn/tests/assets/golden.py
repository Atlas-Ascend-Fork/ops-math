#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""MulAddn TestSpec: kernel/GEIR (numpy).

语义: x1, x2 为长度 N (N >= 2) 的 DYNAMIC TensorList，形状分别为 [B, M, 1] 与 [B, 1, K]，
      y = sum_{i=0}^{N-1} (x1[i] * x2[i])，形状为 [B, M, K]。

通路注册:
  - Kernel / GEIR: mul_addn / MulAddn -> MulAddnKernelSpec
"""

import numpy as np

try:
    import ml_dtypes  # noqa: F401
except ImportError:  # pragma: no cover
    pass

__spec__ = {
    "mul_addn": "MulAddnKernelSpec",
    "MulAddn": "MulAddnKernelSpec",
}


class MulAddnKernelSpec:
    """Kernel / GEIR 通路 — x1, x2 均为 TensorList(DYNAMIC)。"""

    @staticmethod
    def golden(x1, x2, N=2, **kwargs):
        x1_list = list(x1) if isinstance(x1, (list, tuple)) else [x1]
        x2_list = list(x2) if isinstance(x2, (list, tuple)) else [x2]
        in_dtype = x1_list[0].dtype
        acc = None
        for a, b in zip(x1_list, x2_list):
            prod = a.astype(np.float32) * b.astype(np.float32)
            acc = prod if acc is None else acc + prod
        return [acc.astype(in_dtype, copy=False)]
