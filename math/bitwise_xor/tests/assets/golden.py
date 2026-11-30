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
"""bitwise_xor 算子测试规范（TTK TestSpec）。

kernel/GEIR = bitwise_xor（numpy 入/出）：真值经 numpy_to_torch_tensor 转 torch
计算 torch.bitwise_xor，再经 torch_to_numpy_tensor 回转 numpy；
aclnn = aclnnBitwiseXorTensor / aclnnBitwiseXorScalar / aclnnInplaceBitwiseXorTensor /
aclnnInplaceBitwiseXorScalar（torch 入/出）：out = bitwise_xor(self, other)
（Scalar 的 other 为标量；Inplace 写回 selfRef）；
e2e = torch.bitwise_xor（torch 入/出）：真值 torch.bitwise_xor(input, other)。
"""

import torch

__spec__ = {
    "bitwise_xor": "BitwiseXorTestSpec",
    "aclnnBitwiseXorTensor": "AclnnBitwiseXorTensorTestSpec",
    "aclnnBitwiseXorScalar": "AclnnBitwiseXorScalarTestSpec",
    "aclnnInplaceBitwiseXorTensor": "AclnnInplaceBitwiseXorTensorTestSpec",
    "aclnnInplaceBitwiseXorScalar": "AclnnInplaceBitwiseXorScalarTestSpec",
    "torch.bitwise_xor": "TorchBitwiseXorTestSpec",
}


def _cast_to_out(result, out):
    """按 out 张量的 dtype 回写结果（对齐 NPU 输出 dtype）。"""
    if out is not None and result.dtype != out.dtype:
        return result.to(out.dtype)
    return result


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
            "third_party: two input tensors not provided (args=%r, kwargs=%r)"
            % (args, sorted(kwargs))
        )
    return first, second


class ThirdPartyImpl:
    """torch 三方标杆（各模式共用）：两个输入按位置接收。"""

    def __init__(self, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        a, b = _third_party_inputs(args, kwargs)
        return [torch.bitwise_xor(a, b)]


class BitwiseXorTestSpec:
    """kernel/GEIR 流程：numpy 入/出。"""

    @staticmethod
    def golden(x1, x2, **kwargs):
        """kernel/GEIR golden：numpy → torch 计算 → numpy 回转。"""
        from ttk.utilities import numpy_to_torch_tensor, torch_to_numpy_tensor

        x1_torch = numpy_to_torch_tensor(x1)
        x2_torch = numpy_to_torch_tensor(x2)
        return [torch_to_numpy_tensor(torch.bitwise_xor(x1_torch, x2_torch))]

    third_party = {"torch": ThirdPartyImpl}


class AclnnBitwiseXorTensorTestSpec:
    """aclnnBitwiseXorTensor 流程：out = bitwise_xor(self, other)。"""

    @staticmethod
    def golden(self, other, out=None, **kwargs):
        return [_cast_to_out(torch.bitwise_xor(self, other), out)]

    third_party = {"torch": ThirdPartyImpl}


class AclnnBitwiseXorScalarTestSpec:
    """aclnnBitwiseXorScalar 流程：out = bitwise_xor(self, other)，other 为标量。"""

    @staticmethod
    def golden(self, other, out=None, **kwargs):
        return [_cast_to_out(torch.bitwise_xor(self, other), out)]

    third_party = {"torch": ThirdPartyImpl}


class AclnnInplaceBitwiseXorTensorTestSpec:
    """aclnnInplaceBitwiseXorTensor 流程：selfRef = bitwise_xor(selfRef, other)。"""

    def golden(selfRef, other, **kwargs):
        return [torch.bitwise_xor(selfRef, other)]

    third_party = {"torch": ThirdPartyImpl}


class AclnnInplaceBitwiseXorScalarTestSpec:
    """aclnnInplaceBitwiseXorScalar 流程：selfRef = bitwise_xor(selfRef, other)，other 为标量。"""

    def golden(selfRef, other, **kwargs):
        return [torch.bitwise_xor(selfRef, other)]

    third_party = {"torch": ThirdPartyImpl}


class TorchBitwiseXorTestSpec:
    """e2e 流程（torch.bitwise_xor）：torch 入/出。"""

    def golden(input, other, **kwargs):
        return [torch.bitwise_xor(input, other)]

    third_party = {"torch": ThirdPartyImpl}
