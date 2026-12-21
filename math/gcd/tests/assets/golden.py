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
"""Gcd 算子测试规范（TTK TestSpec）。

kernel/GEIR = gcd（numpy 入/出）；aclnn = aclnnGcd（torch 入/出）；e2e = torch.gcd。

参考数学统一由 **torch.gcd** 承担：存在合格的直接参考实现时优先直接调用，禁止 NumPy
承担参考数学；NumPy 仅作为 kernel 通路的 ndarray 桥接
（``numpy_to_torch_tensor`` / ``torch_to_numpy_tensor``）。

torch.gcd 的数学真值应为非负 GCD；但 CPU 实现在输入含 INT_MIN 的部分负数组合上
会因内部 abs(INT_MIN) 溢出返回负值（如 int16 gcd(-6, -32768) 返回 -2，而 numpy
真值为 2、设备输出为 2）。`_gcd_torch` 对 torch.gcd 的结果取绝对值归一化，使
可表示的 GCD 结果与 numpy/设备一致；INT_MIN 自身（2^(n-1)）不可表示的正结果
仍按同 dtype 保持 INT_MIN。
"""

import torch

__spec__ = {
    # kernel/GEIR 注册键：CSV op_name 为 "Gcd"（大写），同时保留小写别名，
    # 规避 TTK 按 op_name 精确匹配时的大小写漏配。
    "gcd": "GcdTestSpec",
    "Gcd": "GcdTestSpec",
    "aclnnGcd": "AclnnGcdTestSpec",
    "torch.gcd": "TorchGcdTestSpec",
}


def _to_scalar(v):
    if isinstance(v, torch.Tensor):
        return v.item() if v.numel() == 1 else v
    if hasattr(v, "item"):
        return v.item()
    return v


def _cast_to_out(result, out):
    """按 out 张量的 dtype 回写结果（对齐 NPU 输出 dtype）。"""
    if out is not None and result.dtype != out.dtype:
        return result.to(out.dtype)
    return result


def _gcd_torch(x1, x2):
    """参考计算：torch.gcd 按输入 dtype 计算，并归一化 CPU 的负值符号异常。

    torch.gcd 仍是唯一数学实现。对含最小负数的组合，CPU 会返回负值；有符号
    最小值（对应不可表示的 2^(n-1)）按设备同宽度写回语义保留，不再对其取绝对值，
    避免 abs(INT_MIN) 的有符号溢出；其余负值归一化为非负。
    """
    res = torch.gcd(x1, x2)
    if res.dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
        min_value = torch.iinfo(res.dtype).min
        is_min = res == min_value
        if bool(is_min.any()):
            normalized = res.clone()
            safe = ~is_min
            normalized[safe] = res[safe].abs()
            return normalized
    return res.abs()


def _third_party_inputs(
    args,
    kwargs,
    first_names=("self", "selfT", "x1", "input"),
    second_names=("other", "x2"),
):
    """从三方标杆调用参数中提取两个输入张量（位置优先，kwargs 兜底）。"""

    def _pick(idx, names):
        if len(args) > idx:
            return args[idx]
        for name in names:
            if name in kwargs:
                return kwargs[name]
        return None

    first = _pick(0, first_names)
    second = _pick(1, second_names)
    if first is None or second is None:
        raise TypeError(
            "gcd third_party: two input tensors not provided (args=%r, kwargs=%r)"
            % (args, sorted(kwargs))
        )
    return first, second


class ThirdPartyImpl:
    """torch 三方标杆（各模式共用）：两个输入按位置接收（``self`` 为保留名）。"""

    def __call__(self, *args, **kwargs):
        a, b = _third_party_inputs(args, kwargs)
        return [_gcd_torch(a, b)]


class GcdTestSpec:
    """kernel/GEIR 流程：numpy 入/出。"""

    @staticmethod
    def golden(x1, x2, **kwargs):
        """kernel/GEIR golden：numpy 仅桥接，数学由 torch.gcd 承担。"""
        from ttk.utilities import numpy_to_torch_tensor, torch_to_numpy_tensor

        t1 = numpy_to_torch_tensor(x1)
        t2 = numpy_to_torch_tensor(x2)
        return [torch_to_numpy_tensor(_gcd_torch(t1, t2))]

    third_party = {"torch": ThirdPartyImpl}


class AclnnGcdTestSpec:
    """aclnnGcd 流程：out = gcd(self, other)。"""

    @staticmethod
    def golden(self, other, out=None, **kwargs):
        """参数跟随 aclnnGcd：self、other 张量，out 为可选输出张量。"""
        return [_cast_to_out(_gcd_torch(self, other), out)]

    third_party = {"torch": ThirdPartyImpl}


class TorchGcdTestSpec:
    """e2e 流程：torch 入/出。"""

    @staticmethod
    def golden(input, other, **kwargs):
        """参数跟随 torch.gcd：input/other 位置张量。"""
        return [_gcd_torch(input, other)]

    third_party = {"torch": ThirdPartyImpl}
