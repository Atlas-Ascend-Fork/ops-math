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
"""unfold_grad golden：Kernel / GEIR / ACLNN / Torch 多通路参考实现。

功能：Unfold 反向。Unfold 按 dim 以 size/step 滑窗展开输入，反向将 gradOut 的
重叠窗口贡献累加回 inputSizes 指定形状的 gradIn。
"""

__spec__ = {
    "unfold_grad": "UnfoldGradKernelSpec",
    "aclnnUnfoldGrad": "AclnnUnfoldGradSpec",
    "torch.ops.aten.unfold_backward": "TorchUnfoldGradSpec",
}

import numpy as np

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
}


def _to_torch(t):
    import torch

    if torch.is_tensor(t):
        return t
    a = np.asarray(t)
    if str(a.dtype).endswith("bfloat16"):
        import ml_dtypes  # noqa: F401

        return torch.from_numpy(np.ascontiguousarray(a).view(np.int16)).view(
            torch.bfloat16
        )
    return torch.from_numpy(np.ascontiguousarray(a))


def _to_numpy(t):
    import torch

    if not torch.is_tensor(t):
        return t
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        import ml_dtypes

        return t.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return t.numpy()


def _as_shape(input_sizes):
    import torch

    if torch.is_tensor(input_sizes):
        vals = input_sizes.detach().cpu().reshape(-1).tolist()
    elif isinstance(input_sizes, np.ndarray):
        vals = input_sizes.reshape(-1).astype(np.int64).tolist()
    elif isinstance(input_sizes, (list, tuple)):
        vals = []
        for x in input_sizes:
            if torch.is_tensor(x):
                vals.append(int(x.item()))
            elif isinstance(x, np.ndarray):
                vals.extend(int(v) for v in x.reshape(-1).tolist())
            else:
                vals.append(int(x))
    else:
        vals = [int(input_sizes)]
    return tuple(int(v) for v in vals)


def _unfold_backward_torch(grad, input_sizes, dim, size, step):
    import torch

    g = _to_torch(grad)
    sizes = _as_shape(input_sizes)
    return torch.ops.aten.unfold_backward(g, sizes, int(dim), int(size), int(step))


def _unfold_kernel_third_party(
    grad_out, input_sizes, dim=None, size=None, step=None, **kwargs
):
    dim = kwargs.get("dim", dim)
    size = kwargs.get("size", size)
    step = kwargs.get("step", step)
    return [_unfold_backward_torch(grad_out, input_sizes, dim, size, step)]


def _unfold_aclnn_third_party(
    gradOut, inputSizes, dim, size, step, gradIn=None, out=None, **kwargs
):
    return [_unfold_backward_torch(gradOut, inputSizes, dim, size, step)]


def _unfold_torch_third_party(grad_in, input_sizes, dim, size, step, **kwargs):
    return [_unfold_backward_torch(grad_in, input_sizes, dim, size, step)]


class UnfoldGradKernelSpec:
    """Kernel / GEIR golden：grad_out、input_sizes 为 numpy，属性 dim/size/step。"""

    @staticmethod
    def golden(grad_out, input_sizes, dim=None, size=None, step=None, **kwargs):
        dim = kwargs.get("dim", dim)
        size = kwargs.get("size", size)
        step = kwargs.get("step", step)
        res = _unfold_backward_torch(grad_out, input_sizes, dim, size, step)
        return [_to_numpy(res)]

    third_party = {"torch": _unfold_kernel_third_party}
    tolerance = _TOLERANCE


class AclnnUnfoldGradSpec:
    """aclnnUnfoldGrad golden：输入 CPU torch.Tensor；inputSizes 为列表/张量。"""

    @staticmethod
    def golden(gradOut, inputSizes, dim, size, step, gradIn=None, out=None, **kwargs):
        res = _unfold_backward_torch(gradOut, inputSizes, dim, size, step)
        return [res]

    third_party = {"torch": _unfold_aclnn_third_party}
    tolerance = _TOLERANCE


class TorchUnfoldGradSpec:
    """torch.ops.aten.unfold_backward E2E golden。"""

    @staticmethod
    def golden(grad_in, input_sizes, dim, size, step, **kwargs):
        res = _unfold_backward_torch(grad_in, input_sizes, dim, size, step)
        return [res]

    third_party = {"torch": _unfold_torch_third_party}
    tolerance = _TOLERANCE
