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
"""mod 算子测试规范（TTK TestSpec）。

kernel/GEIR = mod（numpy 入/出）：真值经 numpy_to_torch_tensor 转 torch 计算
torch.fmod（截断取余；整数除零与设备一致回填 -1 / 无符号回绕），再经
torch_to_numpy_tensor 回转 numpy；
aclnn = aclnnFmodTensor / aclnnFmodScalar / aclnnInplaceFmodTensor /
aclnnInplaceFmodScalar（torch 入/出）：out = fmod(self, other)（Scalar 的 other
为标量；Inplace 写回 selfRef）；
e2e = torch.fmod（torch 入/出）：真值 torch.fmod(input, other)。
"""

import torch

__spec__ = {
    "tf.raw_ops.Mod": "TfModTestSpec",
    "mod": "ModTestSpec",
    "Mod": "ModTestSpec",
    "aclnnFmodTensor": "AclnnFmodTensorTestSpec",
    "aclnnFmodScalar": "AclnnFmodScalarTestSpec",
    "aclnnInplaceFmodTensor": "AclnnInplaceFmodTensorTestSpec",
    "aclnnInplaceFmodScalar": "AclnnInplaceFmodScalarTestSpec",
    "torch.fmod": "TorchFmodTestSpec",
}


def _zero_fill_value(dtype):
    """除零回填值：有符号整数回填 -1，无符号整数回填该 dtype 的最大值。"""
    if dtype in (torch.uint8, torch.uint16, torch.uint32, torch.uint64):
        return torch.iinfo(dtype).max
    return -1


def _torch_fmod(t1, t2):
    """torch.fmod 包装：整数输入除零时按设备语义回填（有符号 -1 / 无符号最大值）。

    除零回填仅适用于「两个输入都是整型」的整数 fmod；当 other 为浮点时结果
    提升为浮点，fmod(x, 0.0) 按 IEEE 返回 NaN，与设备一致，不做回填。
    """
    t2_is_int = (
        (torch.is_tensor(t2) and not torch.is_floating_point(t2))
        if torch.is_tensor(t2)
        else (isinstance(t2, int) and not isinstance(t2, bool))
    )
    if torch.is_tensor(t1) and not torch.is_floating_point(t1) and t2_is_int:
        if torch.is_tensor(t2):
            b1, b2 = torch.broadcast_tensors(t1, t2)
            zero = b2 == 0
            if zero.any():
                b2_safe = b2.clone()
                b2_safe[zero] = 1
                res = torch.fmod(b1, b2_safe)
                res = res.clone()
                res[zero] = _zero_fill_value(res.dtype)
                return res
        else:
            if t2 == 0:
                return torch.full_like(t1, _zero_fill_value(t1.dtype))
    return torch.fmod(t1, t2)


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
        return [_torch_fmod(a, b)]


class ModTestSpec:
    """kernel/GEIR 流程：numpy 入/出。"""

    @staticmethod
    def golden(x1, x2, **kwargs):
        """kernel/GEIR golden：numpy → torch 计算 → numpy 回转。"""
        from ttk.utilities import numpy_to_torch_tensor, torch_to_numpy_tensor

        x1_torch = numpy_to_torch_tensor(x1)
        x2_torch = numpy_to_torch_tensor(x2)
        return [torch_to_numpy_tensor(_torch_fmod(x1_torch, x2_torch))]

    third_party = {"torch": ThirdPartyImpl}


class AclnnFmodTensorTestSpec:
    """aclnnFmodTensor 流程：out = fmod(self, other)。"""

    @staticmethod
    def golden(self, other, out=None, **kwargs):
        return [_cast_to_out(_torch_fmod(self, other), out)]

    third_party = {"torch": ThirdPartyImpl}


class AclnnFmodScalarTestSpec:
    """aclnnFmodScalar 流程：out = fmod(self, other)，other 为标量。"""

    @staticmethod
    def golden(self, other, out=None, **kwargs):
        return [_cast_to_out(_torch_fmod(self, other), out)]

    third_party = {"torch": ThirdPartyImpl}


class AclnnInplaceFmodTensorTestSpec:
    """aclnnInplaceFmodTensor 流程：selfRef = fmod(selfRef, other)。"""

    def golden(selfRef, other, **kwargs):
        return [_torch_fmod(selfRef, other)]

    third_party = {"torch": ThirdPartyImpl}


class AclnnInplaceFmodScalarTestSpec:
    """aclnnInplaceFmodScalar 流程：selfRef = fmod(selfRef, other)，other 为标量。"""

    def golden(selfRef, other, **kwargs):
        return [_torch_fmod(selfRef, other)]

    third_party = {"torch": ThirdPartyImpl}


class TorchFmodTestSpec:
    """e2e 流程（torch.fmod）：torch 入/出。"""

    def golden(input, other, **kwargs):
        return [_torch_fmod(input, other)]

    third_party = {"torch": ThirdPartyImpl}


def _tf_mod(x, y):
    import tensorflow as tf

    x, y = tf.convert_to_tensor(x), tf.convert_to_tensor(y)
    if x.dtype != y.dtype:
        raise TypeError("Mod expects matching TensorFlow input dtypes")
    # TF CPU 的 Mod 缺少半精度和 8 位整数内核。用 Mod 保持余数与被除数同号。
    dtype = x.dtype
    if dtype in (tf.float16, tf.bfloat16):
        x, y = tf.cast(x, tf.float32), tf.cast(y, tf.float32)
    elif dtype in (tf.int8, tf.uint8):
        x, y = tf.cast(x, tf.int32), tf.cast(y, tf.int32)
    if x.dtype.is_integer:
        zero = tf.equal(y, 0)
        remainder = tf.raw_ops.Mod(x=x, y=tf.where(zero, tf.ones_like(y), y))
        fill = dtype.max if dtype == tf.uint8 else -1
        return tf.cast(tf.where(zero, tf.cast(fill, x.dtype), remainder), dtype)
    return tf.cast(tf.raw_ops.Mod(x=x, y=y), dtype)


class TfModRef:
    def __call__(self, x, y, **kwargs):
        return [_tf_mod(x, y)]


class TfModTestSpec:
    """TensorFlow E2E 对应 mod_tf_plugin.cpp 的 Mod。"""

    @staticmethod
    def golden(x, y, **kwargs):
        return [_tf_mod(x, y)]

    third_party = {"tf": TfModRef}
