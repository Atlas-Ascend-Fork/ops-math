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
"""Pow 算子测试规范（TTK TestSpec）。

kernel/GEIR = pow（numpy 入/出）：真值 x1 ** x2；
aclnn = aclnnPowTensorScalar / aclnnInplacePowTensorScalar /
aclnnPowScalarTensor / aclnnPowTensorTensor / aclnnInplacePowTensorTensor /
aclnnExp2 / aclnnInplaceExp2（torch 入/出）：out = self ** exponent
（TensorScalar 的 exponent 为标量、ScalarTensor 的 self 为标量；Exp2 为 2**self；
Inplace 写回 selfRef）；
e2e = torch.pow（torch 入/出）：真值 torch.pow(input, exponent)。
"""

import torch

__spec__ = {
    "tf.raw_ops.Pow": "TfPowTestSpec",
    "pow": "PowTestSpec",
    "Pow": "PowTestSpec",
    "aclnnPowTensorScalar": "AclnnPowTensorScalarTestSpec",
    "aclnnInplacePowTensorScalar": "AclnnInplacePowTensorScalarTestSpec",
    "aclnnPowScalarTensor": "AclnnPowScalarTensorTestSpec",
    "aclnnPowTensorTensor": "AclnnPowTensorTensorTestSpec",
    "aclnnInplacePowTensorTensor": "AclnnInplacePowTensorTensorTestSpec",
    "aclnnExp2": "AclnnExp2TestSpec",
    "aclnnInplaceExp2": "AclnnInplaceExp2TestSpec",
    "torch.pow": "TorchPowTestSpec",
}

_DTYPE_STR_TO_TORCH = {
    "float32": torch.float32,
    "float16": torch.float16,
    "float64": torch.float64,
    "double": torch.float64,
    "int32": torch.int32,
    "int64": torch.int64,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "uint16": torch.uint16,
    "uint32": torch.uint32,
    "uint64": torch.uint64,
    "bool": torch.bool,
    "complex64": torch.complex64,
    "complex128": torch.complex128,
    "bfloat16": torch.bfloat16,
}


def _to_scalar(v):
    if isinstance(v, torch.Tensor):
        return v.item() if v.numel() == 1 else v
    return v


def _out_torch_dtype(kwargs, out, output_index=1):
    """tensor_dtypes 只记录张量，缺少输出类型时使用 out 的实际类型。"""
    tensor_dtypes = tuple(kwargs.get("tensor_dtypes") or ())
    if len(tensor_dtypes) > output_index:
        dtype = _DTYPE_STR_TO_TORCH.get(str(tensor_dtypes[output_index]).lower())
        if dtype is not None:
            return dtype
    return getattr(out, "dtype", None)


def _cast_result(result, out_dtype):
    if out_dtype is None or result.dtype == out_dtype:
        return result
    try:
        return result.to(out_dtype)
    except (RuntimeError, TypeError):
        return result


def _pow_tensor_scalar(base, exponent):
    # CPU 缺少低精度复数幂实现，保留标量的虚部并在 complex64 下计算。
    if base.device.type == "cpu" and (
        base.dtype == getattr(torch, "complex32", None)
        or (
            base.dtype in (torch.float16, torch.bfloat16)
            and isinstance(exponent, complex)
        )
    ):
        return torch.pow(base.to(torch.complex64), exponent)
    return torch.pow(base, exponent)


def _cpu_exp2(x):
    """torch CPU exp2 缺少 Half/BFloat16 核；半精度、整型与布尔统一抬 fp32 计算，float32/float64 走原生精度。"""
    if x.dtype in (torch.float32, torch.float64):
        return torch.exp2(x)
    return torch.exp2(x.float())


def _third_party_inputs(
    args,
    kwargs,
    first_names=("self", "selfRef", "selfT", "x1", "input"),
    second_names=("other", "x2"),
):
    """从三方标杆调用参数中提取两个输入张量（位置优先，kwargs 兜底）。

    位置不足时按候选名从 kwargs 回退（兼容关键字喂参如 self=/other=/x1=/x2=）；
    仍缺失时抛含 args/kwargs 的明确异常，避免裸 IndexError。
    """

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
    """torch 三方标杆（各模式共用）：两个输入按位置接收（``self`` 为保留名）。"""

    def __call__(self, *args, **kwargs):
        a, b = _third_party_inputs(
            args, kwargs, second_names=("exponent", "other", "x2")
        )
        if isinstance(a, torch.Tensor) and not isinstance(b, torch.Tensor):
            return [_pow_tensor_scalar(a, b)]
        return [torch.pow(a, b)]


class Exp2ThirdPartyImpl:
    """torch 三方标杆（Exp2 单输入）：out = 2 ** self（Inplace 输入名 selfRef）。"""

    def __call__(self, *args, **kwargs):
        x = (
            args[0]
            if args
            else kwargs.get("self", kwargs.get("input", kwargs.get("selfRef")))
        )
        return [_cpu_exp2(x)]


class PowTestSpec:
    """kernel/GEIR 流程：numpy 入/出。"""

    @staticmethod
    def golden(x1, x2, **kwargs):
        """kernel/GEIR golden：numpy → torch 计算 → numpy 回转。"""
        from ttk.utilities import numpy_to_torch_tensor, torch_to_numpy_tensor

        t1 = numpy_to_torch_tensor(x1)
        t2 = numpy_to_torch_tensor(x2)
        return [torch_to_numpy_tensor(torch.pow(t1, t2))]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
        "int8": {"standard": "binary_equal"},
        "uint8": {"standard": "binary_equal"},
        "int16": {"standard": "binary_equal"},
        "int32": {"standard": "binary_equal"},
    }


class AclnnPowTensorScalarTestSpec:
    """aclnnPowTensorScalar 流程：out = self ** exponent（exponent 标量）。"""

    @staticmethod
    def golden(self, exponent, out, **kwargs):
        """参数跟随 aclnnPowTensorScalar：self 张量、exponent 标量、out 张量。"""
        return [
            _cast_result(
                _pow_tensor_scalar(self, _to_scalar(exponent)),
                _out_torch_dtype(kwargs, out),
            )
        ]

    third_party = {"torch": ThirdPartyImpl}


class AclnnInplacePowTensorScalarTestSpec:
    """aclnnInplacePowTensorScalar 流程：selfRef **= exponent（exponent 标量）。"""

    @staticmethod
    def golden(selfRef, exponent, **kwargs):
        """参数跟随 aclnnInplacePowTensorScalar：selfRef 张量、exponent 标量。"""
        return [
            _cast_result(
                _pow_tensor_scalar(selfRef, _to_scalar(exponent)), selfRef.dtype
            )
        ]

    third_party = {"torch": ThirdPartyImpl}


class AclnnPowScalarTensorTestSpec:
    """aclnnPowScalarTensor 流程：out = self ** exponent（self 标量）。"""

    @staticmethod
    def golden(self, exponent, out, **kwargs):
        """参数跟随 aclnnPowScalarTensor：self 标量、exponent 张量、out 张量。"""
        return [
            _cast_result(
                torch.pow(_to_scalar(self), exponent), _out_torch_dtype(kwargs, out)
            )
        ]

    third_party = {"torch": ThirdPartyImpl}


class AclnnPowTensorTensorTestSpec:
    """aclnnPowTensorTensor 流程：out = self ** exponent（exponent 张量）。"""

    @staticmethod
    def golden(self, exponent, out, **kwargs):
        """参数跟随 aclnnPowTensorTensor：self 张量、exponent 张量、out 张量。"""
        return [
            _cast_result(
                torch.pow(self, exponent), _out_torch_dtype(kwargs, out, output_index=2)
            )
        ]

    third_party = {"torch": ThirdPartyImpl}


class AclnnInplacePowTensorTensorTestSpec:
    """aclnnInplacePowTensorTensor 流程：selfRef **= exponent（exponent 张量）。"""

    @staticmethod
    def golden(selfRef, exponent, **kwargs):
        """参数跟随 aclnnInplacePowTensorTensor：selfRef 张量、exponent 张量。"""
        return [_cast_result(torch.pow(selfRef, exponent), selfRef.dtype)]

    third_party = {"torch": ThirdPartyImpl}


class AclnnExp2TestSpec:
    """aclnnExp2 流程：out = 2 ** self。"""

    @staticmethod
    def golden(self, out, **kwargs):
        """参数跟随 aclnnExp2：self 张量、out 张量。"""
        return [_cast_result(_cpu_exp2(self), _out_torch_dtype(kwargs, out))]

    third_party = {"torch": Exp2ThirdPartyImpl}


class AclnnInplaceExp2TestSpec:
    """aclnnInplaceExp2 流程：selfRef = 2 ** selfRef。"""

    @staticmethod
    def golden(selfRef, **kwargs):
        """参数跟随 aclnnInplaceExp2：selfRef 张量。"""
        return [_cast_result(_cpu_exp2(selfRef), selfRef.dtype)]

    third_party = {"torch": Exp2ThirdPartyImpl}


class TorchPowTestSpec:
    """e2e 流程：torch 入/出。"""

    @staticmethod
    def golden(input, exponent, **kwargs):
        """参数跟随 torch.pow：input/exponent 位置张量。"""
        if not isinstance(exponent, torch.Tensor):
            return [_pow_tensor_scalar(input, exponent)]
        return [torch.pow(input, exponent)]

    third_party = {"torch": ThirdPartyImpl}


def _tf_pow(x, y):
    import tensorflow as tf

    x, y = tf.convert_to_tensor(x), tf.convert_to_tensor(y)
    if x.dtype != y.dtype:
        raise TypeError("Pow expects matching TensorFlow input dtypes")
    if x.dtype == tf.uint8:
        # TF CPU 不支持 UINT8 Pow，整数幂的低 8 位在回转时保留。
        result = tf.raw_ops.Pow(x=tf.cast(x, tf.int32), y=tf.cast(y, tf.int32))
        return tf.cast(result, tf.uint8)
    if not x.dtype.is_integer:
        return tf.raw_ops.Pow(x=x, y=y)

    # PowImpl 的负整数指数规则。先屏蔽负指数，避免 TF 在选择结果前抛错。
    negative = y < 0
    result = tf.raw_ops.Pow(x=x, y=tf.where(negative, tf.zeros_like(y), y))
    odd = tf.not_equal(tf.bitwise.bitwise_and(y, 1), 0)
    unit_power = tf.where(odd, x, tf.ones_like(x))
    is_unit = tf.logical_or(x == 1, x == -1)
    return tf.where(negative, tf.where(is_unit, unit_power, tf.zeros_like(x)), result)


class TfPowRef:
    def __call__(self, x, y, **kwargs):
        return [_tf_pow(x, y)]


class TfPowTestSpec:
    """TensorFlow E2E 对应 pow_tf_plugin.cpp 的 Pow。"""

    @staticmethod
    def golden(x, y, **kwargs):
        return [_tf_pow(x, y)]

    third_party = {"tf": TfPowRef}
