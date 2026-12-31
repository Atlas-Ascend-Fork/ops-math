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
"""polar golden：Kernel / GEIR / ACLNN / Torch 多通路参考实现。

公式（aclnnPolar）：y = abs * cos(angle) + j * abs * sin(angle)
输入 abs/angle 均为 float32（可 broadcast），输出 y 为 complex64。
"""

__spec__ = {
    "polar": "PolarKernelSpec",
    "aclnnPolar": "AclnnPolarSpec",
    "torch.polar": "TorchPolarSpec",
}

import numpy as np

_TOLERANCE = {
    "float32": {"standard": "cross_check", "level": "L1"},
    "complex64": {"standard": "cross_check", "level": "L1"},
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


def _polar_torch(r, theta):
    import torch

    r_t = _to_torch(r).to(torch.float32)
    t_t = _to_torch(theta).to(torch.float32)
    shape = torch.broadcast_shapes(r_t.shape, t_t.shape)
    return torch.polar(r_t.broadcast_to(shape), t_t.broadcast_to(shape)).to(
        torch.complex64
    )


def _polar_third_party_abs(abs, angle, **kwargs):  # noqa: A002
    return [_polar_torch(abs, angle)]


def _polar_third_party_input(input, angle, **kwargs):
    return [_polar_torch(input, angle)]


class PolarKernelSpec:
    """polar Kernel / GEIR golden：numpy 输入 -> complex64 numpy 输出。"""

    @staticmethod
    def golden(abs, angle, *args, **kwargs):  # noqa: A002
        return [_to_numpy(_polar_torch(abs, angle))]

    third_party = {"torch": _polar_third_party_abs}
    tolerance = _TOLERANCE


class AclnnPolarSpec:
    """aclnnPolar golden：CPU torch.Tensor（aclnn 入参名 input/angle）。"""

    @staticmethod
    def golden(input, angle, out=None, **kwargs):
        return [_polar_torch(input, angle)]

    third_party = {"torch": _polar_third_party_input}
    tolerance = _TOLERANCE


class TorchPolarSpec:
    """torch.polar E2E golden（torch 入参名 abs/angle）。"""

    @staticmethod
    def golden(abs, angle, out=None, **kwargs):  # noqa: A002
        return [_polar_torch(abs, angle)]

    third_party = {"torch": _polar_third_party_abs}
    tolerance = _TOLERANCE
