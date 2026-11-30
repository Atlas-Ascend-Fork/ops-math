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
"""tanh_grad 算子测试规范（TTK TestSpec）。

kernel/GEIR = tanh_grad（numpy 入/出）：真值经 numpy_to_torch_tensor 转 torch
计算 torch.ops.aten.tanh_backward(dy, y)（即 dy * (1 - y*y)；fp16/bf16 抬 fp32
中间精度以匹配 PrecisionReduceFlag，混精度输出保持 fp32），再经
torch_to_numpy_tensor 回转 numpy；
aclnn = aclnnTanhBackward（torch 入/出）：gradInput = tanh_backward(gradOutput, output)；
e2e = torch.ops.aten.tanh_backward（torch 入/出）：真值 tanh_backward(grad_output, output)。
"""

import torch

__spec__ = {
    "tanh_grad": "TanhGradTestSpec",
    "aclnnTanhBackward": "AclnnTanhBackwardTestSpec",
    "torch.ops.aten.tanh_backward": "TorchTanhBackwardTestSpec",
}


def _tanh_backward(y, dy):
    """torch tanh 反向：z = dy * (1 - y*y)。fp16/bf16 抬 fp32 计算后回写，混精度保持 fp32。"""
    is_mix = y.dtype != dy.dtype
    yf = y.float() if (is_mix or y.dtype in (torch.float16, torch.bfloat16)) else y
    dyf = dy.float() if (is_mix or dy.dtype in (torch.float16, torch.bfloat16)) else dy
    res = torch.ops.aten.tanh_backward(dyf, yf)
    if is_mix:
        return res
    if y.dtype in (torch.float16, torch.bfloat16):
        return res.to(y.dtype)
    return res


def _third_party_inputs(args, kwargs):
    """按参数名解析 (y=output, dy=gradOutput)，不依赖位置顺序。

    kernel/GEIR 形参为 (y, dy)，aclnn 为 (gradOutput, output)，e2e 为
    (grad_output, output)——三方标杆统一映射到 _tanh_backward(y, dy)。
    """

    def _pick(names):
        for name in names:
            if name in kwargs:
                return kwargs[name]
        return None

    # output（tanh 前向结果，即 y）
    y = _pick(("output", "y"))
    # gradOutput（上游梯度，即 dy）
    dy = _pick(("gradOutput", "grad_output", "dy"))
    if y is None or dy is None:
        raise TypeError(
            "third_party: cannot resolve tanh_grad (output, gradOutput) from "
            "args=%r, kwargs=%r" % (args, sorted(kwargs))
        )
    return y, dy


class ThirdPartyImpl:
    """torch 三方标杆（各模式共用）：按参数名解析 (y, dy) 后统一计算。"""

    def __init__(self, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        y, dy = _third_party_inputs(args, kwargs)
        return [_tanh_backward(y, dy)]


class TanhGradTestSpec:
    """kernel/GEIR 流程：numpy 入/出。"""

    @staticmethod
    def golden(y, dy, **kwargs):
        """kernel/GEIR golden：numpy → torch 计算 → numpy 回转。"""
        from ttk.utilities import numpy_to_torch_tensor, torch_to_numpy_tensor

        y_torch = numpy_to_torch_tensor(y)
        dy_torch = numpy_to_torch_tensor(dy)
        return [torch_to_numpy_tensor(_tanh_backward(y_torch, dy_torch))]

    third_party = {"torch": ThirdPartyImpl}


class AclnnTanhBackwardTestSpec:
    """aclnnTanhBackward 流程：gradInput = tanh_backward(gradOutput, output)。"""

    @staticmethod
    def golden(gradOutput, output, gradInput=None, **kwargs):
        result = _tanh_backward(output, gradOutput)
        if gradInput is not None and result.dtype != gradInput.dtype:
            return [result.to(gradInput.dtype)]
        return [result]

    third_party = {"torch": ThirdPartyImpl}


class TorchTanhBackwardTestSpec:
    """e2e 流程（torch.ops.aten.tanh_backward）：torch 入/出。"""

    def golden(grad_output, output, **kwargs):
        return [_tanh_backward(output, grad_output)]

    third_party = {"torch": ThirdPartyImpl}
