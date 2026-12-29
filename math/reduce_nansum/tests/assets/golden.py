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
"""ReduceNansum TestSpec: kernel/GEIR (numpy) + aclnn/e2e (torch).

语义: y = nansum(x, axes/dim, keepdims)；kernel 通路 axes 为空且 noop_with_empty_axes=True 时恒等输出。

通路注册:
  - Kernel / GEIR: reduce_nansum / ReduceNansum -> ReduceNansumKernelSpec
  - ACLNN:         aclnnReduceNansum            -> AclnnReduceNansumTestSpec
  - Torch E2E:     torch.ops.aten.nansum.default -> TorchReduceNansumTestSpec
"""

import numpy as np
import torch

try:
    import ml_dtypes  # noqa: F401
except ImportError:  # pragma: no cover
    pass

__spec__ = {
    "reduce_nansum": "ReduceNansumKernelSpec",
    "ReduceNansum": "ReduceNansumKernelSpec",
    "aclnnReduceNansum": "AclnnReduceNansumTestSpec",
    "torch.ops.aten.nansum.default": "TorchReduceNansumTestSpec",
}

_ACL_DTYPE = {0: torch.float32, 1: torch.float16, 27: torch.bfloat16}


class ReduceNansumKernelSpec:
    """Kernel / GEIR 通路 — golden 收 numpy.ndarray。"""

    @staticmethod
    def golden(x, axes, **kwargs):
        keep = bool(kwargs.get("keep_dims", False))
        noop = bool(kwargs.get("noop_with_empty_axes", True))
        axis = (
            () if axes is None else tuple(int(v) for v in np.asarray(axes).reshape(-1))
        )
        if axis == ():
            if noop:
                return [x.copy()]
            y = np.nansum(
                x.astype(np.float32), axis=tuple(range(x.ndim)), keepdims=keep
            )
        else:
            y = np.nansum(x.astype(np.float32), axis=axis, keepdims=keep)
        return [y.astype(x.dtype, copy=False)]


class AclnnReduceNansumTestSpec:
    """ACLNN 通路 — aclnnReduceNansum(self, dim, keepDim, dtype, out)（torch.Tensor）。"""

    @staticmethod
    def golden(selfT, dim, keepDim=False, dtype=0, out=None, **kwargs):
        ax = tuple(int(a) for a in dim) if dim else None
        res = torch.nansum(selfT.float(), dim=ax, keepdim=bool(keepDim))
        target = _ACL_DTYPE.get(int(dtype), selfT.dtype)
        res = res.to(target)
        if out is not None:
            out.copy_(res)
            return [out]
        return [res]


class TorchReduceNansumTestSpec:
    """Torch E2E 通路 — torch.ops.aten.nansum.default(self, dim=None, keepdim=False, *, dtype=None)。"""

    @staticmethod
    def golden(selfT, dim=None, keepdim=False, dtype=None, **kwargs):
        target = dtype if dtype is not None else selfT.dtype
        x = selfT.float() if selfT.dtype in (torch.float16, torch.bfloat16) else selfT
        if dim is None:
            res = torch.nansum(x)
            if bool(keepdim):
                res = res.reshape([1] * selfT.dim())
        else:
            res = torch.nansum(x, dim=dim, keepdim=bool(keepdim))
        return [res.to(target)]
