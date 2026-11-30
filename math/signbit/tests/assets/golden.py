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
"""signbit 算子测试规范（TTK TestSpec）。

kernel/GEIR = signbit（numpy 入/出）：真值经 numpy_to_torch_tensor 转 torch
计算 torch.signbit（无符号/布尔输入恒为 False），再经 torch_to_numpy_tensor
回转 numpy；
aclnn = aclnnSignbit（torch 入/出）：out = signbit(self)；
e2e = torch.signbit（torch 入/出）：真值 torch.signbit(input)。
"""

import torch

__spec__ = {
    "signbit": "SignbitTestSpec",
    "aclnnSignbit": "AclnnSignbitTestSpec",
    "torch.signbit": "TorchSignbitTestSpec",
}


def _torch_signbit(x):
    """torch.signbit 包装：无符号整型（uint64 等）与布尔型无符号位，恒返回 False。"""
    if x.dtype == torch.bool or not x.dtype.is_signed:
        return torch.zeros_like(x, dtype=torch.bool)
    return torch.signbit(x)


def _cast_to_out(result, out):
    """按 out 张量的 dtype 回写结果（对齐 NPU 输出 dtype）。"""
    if out is not None and result.dtype != out.dtype:
        return result.to(out.dtype)
    return result


class ThirdPartyImpl:
    """torch 三方标杆（各模式共用）：单输入按位置接收。"""

    def __init__(self, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        x = args[0] if args else list(kwargs.values())[0]
        return [_torch_signbit(x)]


class SignbitTestSpec:
    """kernel/GEIR 流程：numpy 入/出。"""

    @staticmethod
    def golden(x, **kwargs):
        """kernel/GEIR golden：numpy → torch 计算 → numpy 回转。"""
        from ttk.utilities import numpy_to_torch_tensor, torch_to_numpy_tensor

        x_torch = numpy_to_torch_tensor(x)
        return [torch_to_numpy_tensor(_torch_signbit(x_torch))]

    third_party = {"torch": ThirdPartyImpl}


class AclnnSignbitTestSpec:
    """aclnnSignbit 流程：out = signbit(self)。"""

    @staticmethod
    def golden(self, out=None, **kwargs):
        return [_cast_to_out(_torch_signbit(self), out)]

    third_party = {"torch": ThirdPartyImpl}


class TorchSignbitTestSpec:
    """e2e 流程（torch.signbit）：torch 入/出。"""

    def golden(input, **kwargs):
        return [_torch_signbit(input)]

    third_party = {"torch": ThirdPartyImpl}
