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
"""div 算子测试规范（TTK TestSpec）。

kernel/GEIR = div（numpy 入/出）：真值经 numpy_to_torch_tensor 转 torch 计算
（整数输入按设备语义 floor 除法、浮点/复数为普通除法；complex32 拆实虚部抬
complex64 相除后拼回），再经 torch_to_numpy_tensor 回转 numpy；
aclnn = aclnnDiv / aclnnDivs / aclnnDivMod / aclnnDivMods / aclnnInplaceDiv /
aclnnInplaceDivs / aclnnInplaceDivMod / aclnnInplaceDivMods（torch 入/出）：
out = div(self, other)（Divs/DivMods 的 other 为标量；DivMod 按 mode 0/1/2
取 none/trunc/floor 舍入；Inplace 写回 selfRef）；
e2e = torch.div（torch 入/出）：真值 torch.div(input, other)。
"""

import numpy
import torch

__spec__ = {
    "tf.raw_ops.Div": "TfDivTestSpec",
    "div": "DivTestSpec",
    "Div": "DivTestSpec",
    "aclnnDiv": "AclnnDivTestSpec",
    "aclnnDivs": "AclnnDivsTestSpec",
    "aclnnDivMod": "AclnnDivModTestSpec",
    "aclnnDivMods": "AclnnDivModsTestSpec",
    "aclnnInplaceDiv": "AclnnInplaceDivTestSpec",
    "aclnnInplaceDivs": "AclnnInplaceDivsTestSpec",
    "aclnnInplaceDivMod": "AclnnInplaceDivModTestSpec",
    "aclnnInplaceDivMods": "AclnnInplaceDivModsTestSpec",
    "torch.div": "TorchDivTestSpec",
}

_INT_DTYPES = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
    torch.uint16,
    torch.uint32,
    torch.uint64,
)


def _is_integer(t):
    return torch.is_tensor(t) and t.dtype in _INT_DTYPES


def _integer_div_zero_value(dtype):
    """整数除零时的设备回填值：int32 与无符号整型硬件饱和为 dtype 最大值，其余整型回填 0。"""
    if dtype == torch.int32:
        return torch.iinfo(torch.int32).max
    if dtype in (torch.uint8, torch.uint16, torch.uint32, torch.uint64):
        return torch.iinfo(dtype).max
    return 0


def _torch_div_op(t1, t2):
    """div 算子（kernel/GEIR）真值：整数输入 floor 除法（除零按设备语义回填），其余普通除法。"""
    if _is_integer(t1):
        if torch.is_tensor(t2):
            b1, b2 = torch.broadcast_tensors(t1, t2)
            zero = b2 == 0
            if zero.any():
                b2_safe = b2.clone()
                b2_safe[zero] = 1
                res = torch.div(b1, b2_safe, rounding_mode="floor")
                res = res.clone()
                res[zero] = _integer_div_zero_value(res.dtype)
                return res
            return torch.div(b1, b2, rounding_mode="floor")
        if t2 == 0:
            return torch.full_like(t1, _integer_div_zero_value(t1.dtype))
        return torch.div(t1, t2, rounding_mode="floor")
    return torch.div(t1, t2)


def _torch_div_rounding(t1, t2, rounding_mode):
    """带舍入模式的除法（aclnn DivMod）：rounding_mode 为 None/'trunc'/'floor'。"""
    if rounding_mode is None:
        return torch.div(t1, t2)
    return torch.div(t1, t2, rounding_mode=rounding_mode)


def _mode_to_rounding(mode):
    return {0: None, 1: "trunc", 2: "floor"}.get(int(mode))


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
    """ACLNN 和 torch.div 按 mode 选择真除、截断或向下取整。"""

    def __init__(self, *, mode=None, **kwargs):
        self.mode = mode

    def __call__(self, *args, **kwargs):
        a, b = _third_party_inputs(args, kwargs)
        # DivMod 的第三个位置参数是 mode，普通 Div 的第三个位置参数是 out。
        mode = kwargs.get("mode", self.mode)
        out = kwargs.get("selfRef", kwargs.get("out"))
        if len(args) >= 3:
            if torch.is_tensor(args[2]) or args[2] is None:
                out = args[2]
            else:
                mode = args[2]
                if len(args) >= 4:
                    out = args[3]
        rounding = (
            _mode_to_rounding(mode) if mode is not None else kwargs.get("rounding_mode")
        )
        result = _torch_div_rounding(a, b, rounding)
        output_dtypes = kwargs.get("output_dtypes")
        if out is None and output_dtypes:
            from ttk.utilities import str_to_torch_dtype

            dtype = str_to_torch_dtype(output_dtypes[0])
            if isinstance(dtype, torch.dtype):
                result = result.to(dtype)
        return [_cast_to_out(result, out)]


class InplaceDivRef(ThirdPartyImpl):
    """位置调用也按 selfRef 的 dtype 回写。"""

    def __call__(self, *args, **kwargs):
        if args:
            kwargs["selfRef"] = args[0]
        return super().__call__(*args, **kwargs)


class KernelDivRef:
    """Kernel 的整数输入使用向下取整除法。"""

    def __call__(self, *args, **kwargs):
        a, b = _third_party_inputs(args, kwargs)
        return [_torch_div_op(a, b)]


class DivTestSpec:
    """kernel/GEIR 流程：numpy 入/出。"""

    @staticmethod
    def golden(x1, x2, **kwargs):
        """kernel/GEIR golden：numpy → torch 计算 → numpy 回转。"""
        from ttk.utilities import numpy_to_torch_tensor, torch_to_numpy_tensor

        input_dtypes = tuple(kwargs.get("input_dtypes") or ())
        dtype = str(input_dtypes[0]).lower() if input_dtypes else None

        if dtype == "complex32":
            a = numpy.asarray(x1)
            b = numpy.asarray(x2)
            a_c = torch.complex(
                torch.from_numpy(a[..., 0]).to(torch.float32),
                torch.from_numpy(a[..., 1]).to(torch.float32),
            )
            b_c = torch.complex(
                torch.from_numpy(b[..., 0]).to(torch.float32),
                torch.from_numpy(b[..., 1]).to(torch.float32),
            )
            res = torch.div(a_c, b_c)
            res_torch = torch.stack(
                (res.real.to(torch.float16), res.imag.to(torch.float16)), dim=-1
            )
            return [torch_to_numpy_tensor(res_torch)]

        x1_torch = numpy_to_torch_tensor(x1)
        x2_torch = numpy_to_torch_tensor(x2)
        return [torch_to_numpy_tensor(_torch_div_op(x1_torch, x2_torch))]

    third_party = {"torch": KernelDivRef}


class AclnnDivTestSpec:
    """aclnnDiv 流程：out = div(self, other)。"""

    @staticmethod
    def golden(self, other, out=None, **kwargs):
        return [_cast_to_out(torch.div(self, other), out)]

    third_party = {"torch": ThirdPartyImpl}


class AclnnDivsTestSpec:
    """aclnnDivs 流程：out = div(self, other)，other 为标量。"""

    @staticmethod
    def golden(self, other, out=None, **kwargs):
        return [_cast_to_out(torch.div(self, other), out)]

    third_party = {"torch": ThirdPartyImpl}


class AclnnDivModTestSpec:
    """aclnnDivMod 流程：out = div(self, other, mode)，mode 0/1/2 = none/trunc/floor。"""

    @staticmethod
    def golden(self, other, mode, out=None, **kwargs):
        return [
            _cast_to_out(_torch_div_rounding(self, other, _mode_to_rounding(mode)), out)
        ]

    third_party = {"torch": ThirdPartyImpl}


class AclnnDivModsTestSpec:
    """aclnnDivMods 流程：out = div(self, other, mode)，other 为标量。"""

    @staticmethod
    def golden(self, other, mode, out=None, **kwargs):
        return [
            _cast_to_out(_torch_div_rounding(self, other, _mode_to_rounding(mode)), out)
        ]

    third_party = {"torch": ThirdPartyImpl}


class AclnnInplaceDivTestSpec:
    """aclnnInplaceDiv 流程：selfRef = div(selfRef, other)。"""

    def golden(selfRef, other, **kwargs):
        return [_cast_to_out(torch.div(selfRef, other), selfRef)]

    third_party = {"torch": InplaceDivRef}


class AclnnInplaceDivsTestSpec:
    """aclnnInplaceDivs 流程：selfRef = div(selfRef, other)，other 为标量。"""

    def golden(selfRef, other, **kwargs):
        return [_cast_to_out(torch.div(selfRef, other), selfRef)]

    third_party = {"torch": InplaceDivRef}


class AclnnInplaceDivModTestSpec:
    """aclnnInplaceDivMod 流程：selfRef = div(selfRef, other, mode)。"""

    def golden(selfRef, other, mode, **kwargs):
        return [
            _cast_to_out(
                _torch_div_rounding(selfRef, other, _mode_to_rounding(mode)), selfRef
            )
        ]

    third_party = {"torch": InplaceDivRef}


class AclnnInplaceDivModsTestSpec:
    """aclnnInplaceDivMods 流程：selfRef = div(selfRef, other, mode)，other 为标量。"""

    def golden(selfRef, other, mode, **kwargs):
        return [
            _cast_to_out(
                _torch_div_rounding(selfRef, other, _mode_to_rounding(mode)), selfRef
            )
        ]

    third_party = {"torch": InplaceDivRef}


class TorchDivTestSpec:
    """e2e 流程（torch.div）：torch 入/出。"""

    def golden(input, other, **kwargs):
        return [torch.div(input, other, rounding_mode=kwargs.get("rounding_mode"))]

    third_party = {"torch": ThirdPartyImpl}


def _tf_div(x, y):
    import tensorflow as tf

    x, y = tf.convert_to_tensor(x), tf.convert_to_tensor(y)
    if x.dtype != y.dtype:
        raise TypeError("Div expects matching TensorFlow input dtypes")
    if not x.dtype.is_integer:
        return tf.raw_ops.Div(x=x, y=y)

    # 参照 _torch_div_op：设备整数除法向下取整，先屏蔽零除数。
    dtype = x.dtype
    if dtype in (tf.int8, tf.uint8, tf.int16):
        x, y = tf.cast(x, tf.int32), tf.cast(y, tf.int32)
    zero = tf.equal(y, 0)
    quotient = tf.math.floordiv(x, tf.where(zero, tf.ones_like(y), y))
    fill = dtype.max if dtype == tf.int32 else 0
    return tf.cast(tf.where(zero, tf.cast(fill, x.dtype), quotient), dtype)


class TfDivRef:
    def __call__(self, x, y, **kwargs):
        return [_tf_div(x, y)]


class TfDivTestSpec:
    """TensorFlow E2E 对应 div_tf_plugin.cpp 的 Div。"""

    @staticmethod
    def golden(x, y, **kwargs):
        return [_tf_div(x, y)]

    third_party = {"tf": TfDivRef}
