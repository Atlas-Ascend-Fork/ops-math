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
"""floor_mod 算子测试规范（TTK TestSpec）。

kernel/GEIR = floor_mod（numpy 入/出）：真值经 numpy_to_torch_tensor 转 torch
计算 torch.remainder（向下取余；整数除零与设备一致回填 -1），再经
torch_to_numpy_tensor 回转 numpy；
aclnn = aclnnRemainderTensorTensor / aclnnRemainderTensorScalar /
aclnnRemainderScalarTensor / aclnnInplaceRemainderTensorTensor /
aclnnInplaceRemainderTensorScalar（torch 入/出）：out = remainder(self, other)
（TensorScalar 的 other 为标量；ScalarTensor 的 self 为标量；Inplace 写回 selfRef）；
e2e = torch.remainder（torch 入/出）：真值 torch.remainder(input, other)。
"""

import numbers

import torch

__spec__ = {
    "tf.raw_ops.FloorMod": "TfFloorModTestSpec",
    "floor_mod": "FloorModTestSpec",
    "FloorMod": "FloorModTestSpec",
    "aclnnRemainderTensorTensor": "AclnnRemainderTensorTensorTestSpec",
    "aclnnRemainderTensorScalar": "AclnnRemainderTensorScalarTestSpec",
    "aclnnRemainderScalarTensor": "AclnnRemainderScalarTensorTestSpec",
    "aclnnInplaceRemainderTensorTensor": "AclnnInplaceRemainderTensorTensorTestSpec",
    "aclnnInplaceRemainderTensorScalar": "AclnnInplaceRemainderTensorScalarTestSpec",
    "torch.remainder": "TorchRemainderTestSpec",
}


def _is_integer_input(t):
    """判断参与计算的输入是否为整型（张量或标量）。"""
    if torch.is_tensor(t):
        return (
            not torch.is_floating_point(t)
            and not torch.is_complex(t)
            and t.dtype != torch.bool
        )
    return isinstance(t, numbers.Integral) and not isinstance(t, bool)


def _torch_remainder(t1, t2):
    """torch.remainder 包装：整数输入除零时按设备语义回填 -1。

    t1/t2 可为张量或标量（TensorScalar 的 other、ScalarTensor 的 self 为标量），
    除数是 other（t2）；只要被除数为整型，且除数为整型时含 0，就回填 -1，
    覆盖 ScalarTensor（self 为标量、other 为整型张量）通路。
    """
    if not _is_integer_input(t1):
        return torch.remainder(t1, t2)
    if torch.is_tensor(t2):
        b1 = t1 if torch.is_tensor(t1) else torch.as_tensor(t1, dtype=t2.dtype)
        b1, b2 = torch.broadcast_tensors(b1, t2)
        if torch.is_floating_point(b2) or torch.is_complex(b2):
            return torch.remainder(b1, b2)
        zero = b2 == 0
        if zero.any():
            b2_safe = b2.clone()
            b2_safe[zero] = 1
            res = torch.remainder(b1, b2_safe)
            res = res.clone()
            res[zero] = -1
            return res
        return torch.remainder(b1, b2)
    if t2 == 0:
        return torch.full_like(t1, -1)
    return torch.remainder(t1, t2)


def _cast_to_out(result, out):
    """按 out 张量的 dtype 回写结果（对齐 NPU 输出 dtype）。"""
    if out is not None and result.dtype != out.dtype:
        return result.to(out.dtype)
    return result


def _third_party_inputs(
    args,
    kwargs,
    first_names=("self", "selfRef", "selfT", "x1", "input"),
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
        return [_torch_remainder(a, b)]


class FloorModTestSpec:
    """kernel/GEIR 流程：numpy 入/出。"""

    @staticmethod
    def golden(x1, x2, **kwargs):
        """kernel/GEIR golden：numpy → torch 计算 → numpy 回转。"""
        from ttk.utilities import numpy_to_torch_tensor, torch_to_numpy_tensor

        x1_torch = numpy_to_torch_tensor(x1)
        x2_torch = numpy_to_torch_tensor(x2)
        return [torch_to_numpy_tensor(_torch_remainder(x1_torch, x2_torch))]

    third_party = {"torch": ThirdPartyImpl}


class AclnnRemainderTensorTensorTestSpec:
    """aclnnRemainderTensorTensor 流程：out = remainder(self, other)。"""

    @staticmethod
    def golden(self, other, out=None, **kwargs):
        return [_cast_to_out(_torch_remainder(self, other), out)]

    third_party = {"torch": ThirdPartyImpl}


class AclnnRemainderTensorScalarTestSpec:
    """aclnnRemainderTensorScalar 流程：out = remainder(self, other)，other 为标量。"""

    @staticmethod
    def golden(self, other, out=None, **kwargs):
        return [_cast_to_out(_torch_remainder(self, other), out)]

    third_party = {"torch": ThirdPartyImpl}


class AclnnRemainderScalarTensorTestSpec:
    """aclnnRemainderScalarTensor 流程：out = remainder(self, other)，self 为标量。"""

    @staticmethod
    def golden(self, other, out=None, **kwargs):
        return [_cast_to_out(_torch_remainder(self, other), out)]

    third_party = {"torch": ThirdPartyImpl}


class AclnnInplaceRemainderTensorTensorTestSpec:
    """aclnnInplaceRemainderTensorTensor 流程：selfRef = remainder(selfRef, other)。"""

    def golden(selfRef, other, **kwargs):
        return [_torch_remainder(selfRef, other)]

    third_party = {"torch": ThirdPartyImpl}


class AclnnInplaceRemainderTensorScalarTestSpec:
    """aclnnInplaceRemainderTensorScalar 流程：selfRef = remainder(selfRef, other)，other 为标量。"""

    def golden(selfRef, other, **kwargs):
        return [_torch_remainder(selfRef, other)]

    third_party = {"torch": ThirdPartyImpl}


class TorchRemainderTestSpec:
    """e2e 流程（torch.remainder）：torch 入/出。"""

    def golden(input, other, **kwargs):
        return [_torch_remainder(input, other)]

    third_party = {"torch": ThirdPartyImpl}


def _tf_floor_mod(x, y):
    import tensorflow as tf

    x = tf.convert_to_tensor(x)
    y = tf.convert_to_tensor(y)
    if not y.dtype.is_integer:
        return tf.raw_ops.FloorMod(x=x, y=y)

    # TF 整数取模遇零会抛错，先替换零除数，再按设备语义回填。
    zero = tf.equal(y, 0)
    result = tf.raw_ops.FloorMod(x=x, y=tf.where(zero, tf.ones_like(y), y))
    fill = y.dtype.max if y.dtype.is_unsigned else -1
    return tf.where(zero, tf.constant(fill, dtype=y.dtype), result)


class TfFloorModRef:
    def __call__(self, x, y, **kwargs):
        return [_tf_floor_mod(x, y)]


class TfFloorModTestSpec:
    """TensorFlow E2E 对应 floor_mod_tf_plugin.cpp 的 FloorMod。"""

    @staticmethod
    def golden(x, y, **kwargs):
        return [_tf_floor_mod(x, y)]

    third_party = {"tf": TfFloorModRef}
