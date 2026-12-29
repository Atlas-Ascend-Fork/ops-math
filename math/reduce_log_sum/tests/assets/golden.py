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
"""ReduceLogSum TestSpec: kernel/GEIR (numpy) + aclnn (torch).

语义: y = log(sum(x, axes, keepdims))；axes 为空且 noop_with_empty_axes=True 时恒等输出。

通路注册:
  - Kernel / GEIR: reduce_log_sum / ReduceLogSum -> ReduceLogSumKernelSpec
  - ACLNN:         aclnnReduceLogSum             -> AclnnReduceLogSumTestSpec
"""

import numpy as np
import torch

try:
    import ml_dtypes  # noqa: F401
except ImportError:  # pragma: no cover
    pass

__spec__ = {
    "reduce_log_sum": "ReduceLogSumKernelSpec",
    "ReduceLogSum": "ReduceLogSumKernelSpec",
    "aclnnReduceLogSum": "AclnnReduceLogSumTestSpec",
}


class ReduceLogSumKernelSpec:
    """Kernel / GEIR 通路 — golden 收 numpy.ndarray。"""

    @staticmethod
    def golden(x, axes, **kwargs):
        keep = bool(kwargs.get("keep_dims", False))
        noop = bool(kwargs.get("noop_with_empty_axes", True))
        axis = (
            () if axes is None else tuple(int(v) for v in np.asarray(axes).reshape(-1))
        )
        x_f = x.astype(np.float32) if x.dtype != np.float32 else x
        if axis == ():
            if noop:
                y = x_f
            else:
                y = np.log(np.sum(x_f, axis=None, keepdims=keep))
        else:
            y = np.log(np.sum(x_f, axis=axis, keepdims=keep))
        return [y.astype(x.dtype, copy=False)]


class AclnnReduceLogSumTestSpec:
    """ACLNN 通路 — aclnnReduceLogSum(data, axes, keepDims, noopWithEmptyAxes, reduce)（torch.Tensor）。"""

    @staticmethod
    def golden(
        data, axes, keepDims=False, noopWithEmptyAxes=False, reduce=None, **kwargs
    ):
        dtypes = kwargs.get("tensor_dtypes") or ()
        out_dtype = dtypes[1] if len(dtypes) > 1 else data.dtype
        x = data.float()
        ax = [int(a) for a in axes] if axes is not None else []
        keep = bool(keepDims)
        if len(ax) == 0:
            if bool(noopWithEmptyAxes):
                res = x
            else:
                res = torch.log(torch.sum(x))
                if keep:
                    res = res.reshape([1] * x.dim())
        else:
            res = torch.log(torch.sum(x, dim=tuple(ax), keepdim=keep))
        if reduce is not None:
            res = res.to(reduce.dtype)
            reduce.copy_(res)
            return [reduce]
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        if str(out_dtype) in dtype_map:
            res = res.to(dtype_map[str(out_dtype)])
        return [res]
