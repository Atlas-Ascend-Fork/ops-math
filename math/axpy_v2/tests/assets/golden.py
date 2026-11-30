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
"""AxpyV2 算子测试规范（TTK TestSpec）。

kernel/GEIR = axpy_v2（numpy 入/出）：out = x1 + alpha * x2（alpha 为逐元素张量，
与 x1/x2 同 dtype）。float16/bfloat16 抬 fp32 中间精度（匹配 PrecisionReduceFlag）；
float32 直接 fp32 融合乘加；int32/int64 走整数乘加；int8/uint8 走 16 位中间
乘加后截断回 8 位；bool 走按位 (x2 & alpha) | x1。
无原生 torch.axpy 接口，用 torch 小算子拼接实现。
"""

import torch

__spec__ = {
    "axpy_v2": "AxpyV2TestSpec",
    "AxpyV2": "AxpyV2TestSpec",
}


def _axpy_v2_torch(x1, x2, alpha):
    """out = x1 + alpha * x2（torch 小算子实现，按 dtype 对齐 kernel 语义）。"""
    if x1.dtype in (torch.float16, torch.bfloat16):
        res = torch.add(
            x1.to(torch.float32),
            torch.mul(x2.to(torch.float32), alpha.to(torch.float32)),
        )
        return res.to(x1.dtype)
    if x1.dtype == torch.int8 or x1.dtype == torch.uint8:
        # 16 位中间乘加后截断回 8 位（低 8 位）
        res = torch.add(
            x1.to(torch.int32), torch.mul(x2.to(torch.int32), alpha.to(torch.int32))
        )
        res = torch.bitwise_and(res, 0xFF)
        return res.to(x1.dtype)
    if x1.dtype == torch.bool:
        return torch.bitwise_or(x1, torch.bitwise_and(x2, alpha))
    # float32 / int32 / int64：原生 dtype 直接计算
    return torch.add(x1, torch.mul(x2, alpha))


def _third_party_inputs(args, kwargs):
    """从三方标杆调用参数中提取三个输入张量（位置优先，kwargs 兜底）。"""
    names_1 = ("self", "selfT", "x1")
    names_2 = ("other", "x2")
    names_3 = ("alpha",)

    def _pick(idx, names):
        if len(args) > idx:
            return args[idx]
        for name in names:
            if name in kwargs:
                return kwargs[name]
        return None

    x1 = _pick(0, names_1)
    x2 = _pick(1, names_2)
    alpha = _pick(2, names_3)
    if x1 is None or x2 is None or alpha is None:
        raise TypeError(
            "axpy_v2 third_party: input tensors x1/x2/alpha not provided (args=%r, kwargs=%r)"
            % (args, sorted(kwargs))
        )
    return x1, x2, alpha


class ThirdPartyImpl:
    """torch 三方标杆（各模式共用）：三个输入按位置接收（alpha 为张量）。"""

    def __call__(self, *args, **kwargs):
        x1, x2, alpha = _third_party_inputs(args, kwargs)
        return [_axpy_v2_torch(x1, x2, alpha)]


class AxpyV2TestSpec:
    """kernel/GEIR 流程：numpy 入/出。"""

    @staticmethod
    def golden(x1, x2, alpha, **kwargs):
        """kernel/GEIR golden：numpy → torch 计算 → numpy 回转。"""
        from ttk.utilities import numpy_to_torch_tensor, torch_to_numpy_tensor

        x1_t = numpy_to_torch_tensor(x1)
        x2_t = numpy_to_torch_tensor(x2)
        alpha_t = numpy_to_torch_tensor(alpha)
        return [torch_to_numpy_tensor(_axpy_v2_torch(x1_t, x2_t, alpha_t))]

    third_party = {"torch": ThirdPartyImpl}
