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
"""ReduceMeanWithCount TestSpec: kernel/GEIR (numpy).

语义: y = reduce_sum(x * count / count_sum, axes, keep_dims)

通路注册:
  - Kernel / GEIR: reduce_mean_with_count / ReduceMeanWithCount -> ReduceMeanWithCountKernelSpec
"""

import numpy as np

try:
    import ml_dtypes  # noqa: F401
except ImportError:  # pragma: no cover
    pass

__spec__ = {
    "reduce_mean_with_count": "ReduceMeanWithCountKernelSpec",
    "ReduceMeanWithCount": "ReduceMeanWithCountKernelSpec",
    "torch.ops.aten.batch_norm_gather_stats_with_counts": "TorchBatchNormGatherStatsWithCountsSpec",
}


class ReduceMeanWithCountKernelSpec:
    """Kernel / GEIR 通路 — golden 收 numpy.ndarray。"""

    @staticmethod
    def golden(x, count, count_sum, **kwargs):
        dtype = x.dtype
        x_f = x.astype(np.float32)
        count_f = count.astype(np.float32)
        count_sum_f = count_sum.astype(np.float32)
        keep = bool(kwargs.get("keep_dims", False))
        axes = kwargs.get("axes", None)
        axis = tuple(int(v) for v in axes) if axes is not None else None
        if axis == ():
            axis = None
        tmp = x_f * count_f / count_sum_f
        y = np.sum(tmp, axis=axis, keepdims=keep)
        return [y.astype(dtype, copy=False)]


class TorchBatchNormGatherStatsWithCountsSpec:
    """E2E 通路 — torch.ops.aten.batch_norm_gather_stats_with_counts CPU 参考实现。"""

    @staticmethod
    def golden(
        input,
        mean,
        invstd,
        running_mean=None,
        running_var=None,
        momentum=0.1,
        eps=1e-5,
        counts=None,
        **kwargs,
    ):
        import torch

        mean_f = mean.float()
        invstd_f = invstd.float()
        counts_f = counts.float().unsqueeze(1)
        count_all = counts_f.sum(dim=0)
        mean_all = (mean_f * counts_f).sum(dim=0) / count_all
        var_i = (1.0 / (invstd_f * invstd_f)) - float(eps)
        diff = mean_f - mean_all.unsqueeze(0)
        var_biased = ((var_i + diff * diff) * counts_f).sum(dim=0) / count_all
        invstd_all = torch.rsqrt(var_biased + float(eps))
        return [mean_all.to(mean.dtype), invstd_all.to(invstd.dtype)]
