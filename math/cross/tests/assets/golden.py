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
"""Cross (LinalgCross) TestSpec: kernel/GEIR (numpy) + aclnn/e2e (torch).

通路注册:
  - Kernel / GEIR: cross / Cross      -> CrossKernelSpec
  - ACLNN:         aclnnLinalgCross   -> AclnnLinalgCrossTestSpec
  - Torch E2E:     torch.linalg.cross -> TorchLinalgCrossTestSpec
"""

import numpy as np
import torch

try:
    import ml_dtypes  # noqa: F401
except ImportError:  # pragma: no cover
    pass

__spec__ = {
    "cross": "CrossKernelSpec",
    "Cross": "CrossKernelSpec",
    "aclnnLinalgCross": "AclnnLinalgCrossTestSpec",
    "torch.linalg.cross": "TorchLinalgCrossTestSpec",
}


def _torch_linalg_cross(a: torch.Tensor, b: torch.Tensor, dim: int) -> torch.Tensor:
    """按输入 dtype 选择计算精度：fp16/bf16 升 fp32，fp32/fp64 原精度，整型按 int64 精确计算。"""
    if a.dtype in (torch.float16, torch.bfloat16):
        calc_dtype = torch.float32
    elif a.dtype in (torch.float32, torch.float64):
        calc_dtype = a.dtype
    else:
        calc_dtype = torch.int64
    return torch.linalg.cross(a.to(calc_dtype), b.to(calc_dtype), dim=int(dim))


class CrossKernelSpec:
    """Kernel / GEIR 通路 — golden 收 numpy.ndarray。"""

    @staticmethod
    def golden(x1, x2, dim=-1, **kwargs):
        in_dtype = x1.dtype
        need_cast = str(in_dtype) in ("float16", "bfloat16")
        a = x1.astype(np.float32) if need_cast else x1
        b = x2.astype(np.float32) if need_cast else x2
        axis = int(dim) % a.ndim
        y = np.cross(a, b, axisa=axis, axisb=axis, axisc=axis)
        if need_cast:
            y = y.astype(in_dtype, copy=False)
        return [y]


class AclnnLinalgCrossTestSpec:
    """ACLNN 通路 — aclnnLinalgCross(self, other, dim, out)（torch.Tensor）。"""

    @staticmethod
    def golden(selfT, other, dim=-1, out=None, **kwargs):
        res = _torch_linalg_cross(selfT, other, int(dim))
        if out is not None:
            out.copy_(res.to(out.dtype))
            return [out]
        return [res.to(selfT.dtype)]


class TorchLinalgCrossTestSpec:
    """Torch E2E 通路 — torch.linalg.cross(input, other, *, dim=-1)。"""

    @staticmethod
    def golden(selfT, other, dim=-1, **kwargs):
        res = _torch_linalg_cross(selfT, other, int(dim))
        return [res.to(selfT.dtype)]
