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
"""cdist_grad golden：Kernel / GEIR / ACLNN / Torch 多通路参考实现。

公式（aclnnCdistBackward）：grad * diff^(p-1) / cdist^(p-1)，按 R 轴归约。
p=2: grad*diff/(cdist+eps)*(cdist!=0)；
p=1: grad*sign(diff)；p=0: 0；
p=inf / p=-1(兼容哨兵): grad*sign(diff)*mask(|diff|==cdist)；
其余 p: sign*diff_pow*grad/cdist_pow（cdist==0 置 0，p<2 时 diff==0 置 0）。
"""

__spec__ = {
    "cdist_grad": "CdistGradKernelSpec",
    "aclnnCdistBackward": "AclnnCdistBackwardSpec",
    "torch.ops.aten._cdist_backward": "TorchCdistBackwardSpec",
}

import numpy as np
import torch

_EPS = 1e-38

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
    if "bfloat16" in str(a.dtype):
        import ml_dtypes  # noqa: F401

        return (
            torch.from_numpy(np.ascontiguousarray(a).view(np.int16))
            .view(torch.bfloat16)
            .reshape(a.shape)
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


def _orig_dtype(t):
    import torch

    if torch.is_tensor(t):
        return t.dtype
    arr = np.asarray(t)
    if "bfloat16" in str(arr.dtype):
        return torch.bfloat16
    return _to_torch(arr).dtype


def _cdist_kernel_torch(grad, x1, x2, cdist, p):
    import torch

    orig_dtype = _orig_dtype(grad)
    g = _to_torch(grad).to(torch.float32)
    a = _to_torch(x1).to(torch.float32)
    b = _to_torch(x2).to(torch.float32)
    c = _to_torch(cdist).to(torch.float32)
    p = float(p)
    diff = a - b
    abs_diff = torch.abs(diff)
    sign = torch.sign(diff)
    if p == 2.0:
        mask = (c != 0).to(torch.float32)
        term = g * diff / (c + _EPS) * mask
    elif p == 1.0:
        term = g * sign
    elif p == 0.0:
        term = torch.zeros_like(g)
    elif float("inf") == p or p == -1.0:
        mask = (abs_diff - c == 0).to(torch.float32)
        term = g * sign * mask
    else:
        nz_c = torch.where(c == 0, torch.ones_like(c), c)
        if p < 1.0:
            nz_diff = torch.where(abs_diff == 0, torch.ones_like(abs_diff), abs_diff)
            r = nz_c / nz_diff
            log_r = torch.log(
                torch.where(r == float("inf"), torch.full_like(r, float("nan")), r)
            )
            term = sign * g * torch.exp((1.0 - p) * log_r)
        elif p < 2.0:
            term = sign * torch.pow(abs_diff, p - 1.0) * g / torch.pow(nz_c, p - 1.0)
        else:
            nz_diff = torch.where(abs_diff == 0, torch.ones_like(abs_diff), abs_diff)
            r = nz_diff / nz_c
            term = sign * g * torch.exp((p - 1.0) * torch.log(r))
        term = torch.where(c == 0, torch.zeros_like(term), term)
        term = torch.where(abs_diff == 0, torch.zeros_like(term), term)
    out = term.sum(dim=-2)
    return out.to(orig_dtype)


def _cdist_broadcast_torch(grad, x1, x2, cdist, p):
    import torch

    orig_dtype = _orig_dtype(grad)
    g = _to_torch(grad).to(torch.float32).unsqueeze(-1)
    a = _to_torch(x1).to(torch.float32).unsqueeze(-2)
    b = _to_torch(x2).to(torch.float32).unsqueeze(-3)
    c = _to_torch(cdist).to(torch.float32).unsqueeze(-1)
    p = float(p)
    diff = a - b
    abs_diff = torch.abs(diff)
    nz_c = torch.where(c == 0, torch.ones_like(c), c)
    sign = torch.sign(diff)
    if p == 0.0:
        res = torch.zeros_like(diff)
    elif p == 1.0:
        res = g * sign
    elif float("inf") == p or p == -1.0:
        mask = (abs_diff - c == 0).to(diff.dtype)
        res = g * sign * mask
    elif p < 1.0:
        nz_diff = torch.where(abs_diff == 0, torch.ones_like(abs_diff), abs_diff)
        r = nz_c / nz_diff
        log_r = torch.log(
            torch.where(r == float("inf"), torch.full_like(r, float("nan")), r)
        )
        res = sign * g * torch.exp((1.0 - p) * log_r)
        res = torch.where(c == 0, torch.zeros_like(res), res)
    elif p < 2.0:
        res = sign * torch.pow(abs_diff, p - 1.0) * g / torch.pow(nz_c, p - 1.0)
        res = torch.where(c == 0, torch.zeros_like(res), res)
    elif p == 2.0:
        res = g * diff / nz_c
        res = torch.where(c == 0, torch.zeros_like(res), res)
    else:
        nz_diff = torch.where(abs_diff == 0, torch.ones_like(abs_diff), abs_diff)
        r = nz_diff / nz_c
        res = sign * g * torch.exp((p - 1.0) * torch.log(r))
        res = torch.where(c == 0, torch.zeros_like(res), res)
    res = torch.where(c == 0, torch.zeros_like(res), res)
    res = torch.where(abs_diff == 0, torch.zeros_like(res), res)
    return res.sum(dim=-2).to(orig_dtype)


def _cdist_kernel_third_party(grad, x1, x2, cdist, p=2.0, **kwargs):
    if kwargs.get("pValue") is not None:
        p = kwargs["pValue"]
    return [_cdist_kernel_torch(grad, x1, x2, cdist, p)]


def _cdist_aclnn_third_party(grad, x1, x2, cdist, p=2.0, **kwargs):
    if "pValue" in kwargs and kwargs["pValue"] is not None:
        p = kwargs["pValue"]
    return [_cdist_broadcast_torch(grad, x1, x2, cdist, p)]


def _cdist_torch_third_party(grad, x1, x2, p, cdist, **kwargs):
    return [_cdist_broadcast_torch(grad, x1, x2, cdist, p)]


class CdistGradKernelSpec:
    """Kernel / GEIR golden：输入为 L2 物化后的同 shape numpy 张量。"""

    @staticmethod
    def golden(grad, x1, x2, cdist, *args, **kwargs):
        p_attr = kwargs.get("pValue", kwargs.get("p", 2.0))
        p = 2.0 if p_attr is None else float(p_attr)
        res = _cdist_kernel_torch(grad, x1, x2, cdist, p)
        return [_to_numpy(res)]

    third_party = {"torch": _cdist_kernel_third_party}
    tolerance = _TOLERANCE


class AclnnCdistBackwardSpec:
    """aclnnCdistBackward golden：支持广播布局的 CPU torch.Tensor 输入。"""

    @staticmethod
    def golden(grad, x1, x2, cdist, p=2.0, out=None, **kwargs):
        p_attr = kwargs.get("pValue", p)
        p = 2.0 if p_attr is None else float(p_attr)
        res = _cdist_broadcast_torch(grad, x1, x2, cdist, p)
        if out is not None:
            res = res.to(out.dtype)
        return [res]

    third_party = {"torch": _cdist_aclnn_third_party}
    tolerance = _TOLERANCE


class CdistGradGraph(torch.nn.Module):
    """torch.compile E2E 图模式：aten._cdist_backward 直接构图。"""

    def __init__(self, *, p=2.0, **kwargs):
        super().__init__()
        self.p = float(p)

    def forward(self, grad, x1, x2, p=None, cdist=None, **kwargs):
        p_val = self.p if p is None else float(p)
        return torch.ops.aten._cdist_backward(grad, x1, x2, p_val, cdist)


class TorchCdistBackwardSpec:
    """torch.ops.aten._cdist_backward E2E golden。"""

    @staticmethod
    def golden(grad, x1, x2, p, cdist, **kwargs):
        return [_cdist_broadcast_torch(grad, x1, x2, cdist, p)]

    third_party = {"torch": _cdist_torch_third_party}
    torch_graph = CdistGradGraph
    tolerance = _TOLERANCE
