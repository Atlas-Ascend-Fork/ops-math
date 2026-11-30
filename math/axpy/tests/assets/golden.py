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
"""Axpy 算子测试规范（TTK TestSpec）。

kernel/GEIR = axpy（numpy 入/出）：out = x1 + alpha * x2（alpha 为 Float 标量属性）。
float16/bfloat16 抬 fp32 中间精度（匹配 PrecisionReduceFlag），int32 亦走 fp32
中间精度后截断回写，float32 直接 fp32 计算。
无原生 torch.axpy 接口，用 torch.add(x1, x2, alpha) 小算子拼接实现。
"""

import torch

__spec__ = {
    "axpy": "AxpyTestSpec",
    "Axpy": "AxpyTestSpec",
}


def _axpy_torch(x1, x2, alpha):
    """out = x1 + alpha * x2（torch 小算子实现，对齐 kernel 的 fp32 中间精度语义）。"""
    if x1.dtype in (torch.float16, torch.bfloat16):
        res = torch.add(x1.to(torch.float32), x2.to(torch.float32), alpha=float(alpha))
        return res.to(x1.dtype)
    if x1.dtype == torch.int32:
        # 对齐 kernel：int32 走 fp32 中间精度，回写 Cast(fp32->int32, TRUNC) 对溢出做饱和处理
        # （正溢出饱和到 INT32_MAX、负溢出饱和到 INT32_MIN）。torch 的 .to(int32) 溢出行为未定义
        # （表现为 INT32_MIN），故改为 fp64 精确 clamp 后再截断。
        res = torch.add(x1.to(torch.float32), x2.to(torch.float32), alpha=float(alpha))
        iinfo = torch.iinfo(torch.int32)
        return res.double().clamp(iinfo.min, iinfo.max).to(torch.int32)
    # float32：直接 fp32 计算
    return torch.add(x1, x2, alpha=float(alpha))


def _third_party_inputs(args, kwargs):
    """从三方标杆调用参数中提取两个输入张量（位置优先，kwargs 兜底）。"""
    names_1 = ("self", "selfT", "x1")
    names_2 = ("other", "x2")

    def _pick(idx, names):
        if len(args) > idx:
            return args[idx]
        for name in names:
            if name in kwargs:
                return kwargs[name]
        return None

    x1 = _pick(0, names_1)
    x2 = _pick(1, names_2)
    if x1 is None or x2 is None:
        raise TypeError(
            "axpy third_party: input tensors x1/x2 not provided (args=%r, kwargs=%r)"
            % (args, sorted(kwargs))
        )
    return x1, x2


class ThirdPartyImpl:
    """torch 三方标杆：alpha 标量属性绑定，两个输入按位置接收。"""

    def __init__(self, *, alpha=1.0, **kwargs):
        self.alpha = alpha

    def __call__(self, *args, **kwargs):
        x1, x2 = _third_party_inputs(args, kwargs)
        return [_axpy_torch(x1, x2, self.alpha)]


class AxpyTestSpec:
    """kernel/GEIR 流程：numpy 入/出。"""

    @staticmethod
    def golden(x1, x2, alpha, **kwargs):
        """kernel/GEIR golden：numpy → torch 计算 → numpy 回转。"""
        from ttk.utilities import numpy_to_torch_tensor, torch_to_numpy_tensor

        x1_t = numpy_to_torch_tensor(x1)
        x2_t = numpy_to_torch_tensor(x2)
        return [torch_to_numpy_tensor(_axpy_torch(x1_t, x2_t, alpha))]

    third_party = {"torch": ThirdPartyImpl}
