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
"""muls 算子测试规范（TTK TestSpec）。

kernel/GEIR = muls（numpy 入/出）：真值经 numpy_to_torch_tensor 转 torch 计算
torch.mul（整数输入按设备语义：浮点相乘后 int16/int32 截断、int64 四舍五入回写；
complex32 拆实虚部抬 complex64 相乘后拼回），再经 torch_to_numpy_tensor 回转 numpy；
aclnn = aclnnMuls / aclnnInplaceMuls（torch 入/出）：out = mul(self, other)（other 为标量；
Inplace 写回 selfRef）；
e2e = torch.mul（torch 入/出）：真值 torch.mul(input, other)，other 为标量。
"""

import numpy
import torch

__spec__ = {
    "muls": "MulsTestSpec",
    "aclnnMuls": "AclnnMulsTestSpec",
    "aclnnInplaceMuls": "AclnnInplaceMulsTestSpec",
    "torch.mul": "TorchMulTestSpec",
}


def _scalar_value(value):
    """把 value 归一为 python 标量（兼容 numpy 标量 / 0 维张量 / 复数）。"""
    if torch.is_tensor(value):
        value = value.item()
    if isinstance(value, complex):
        return value
    if hasattr(value, "item"):
        return value.item()
    return value


_INT_DTYPES = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
    torch.bool,
)


def _int_mul(x, value):
    """整型乘标量：float 相乘后按位宽回写（int64 取整、其余截断）。"""
    v = float(_scalar_value(value))
    res = x.float() * v
    if x.dtype == torch.int64:
        return res.round().to(x.dtype)
    return res.trunc().to(x.dtype)


def _torch_muls(x, value):
    """torch.mul 包装：整型走 _int_mul，其余保持 torch.mul 的自然类型提升。"""
    if torch.is_tensor(x) and x.dtype in _INT_DTYPES:
        return _int_mul(x, value)
    return torch.mul(x, _scalar_value(value))


_TORCH_DTYPE = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float64": torch.float64,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "uint8": torch.uint8,
    "bool": torch.bool,
    # complex32 在 torch < 2.3 不存在，取不到时置 None 并从映射中剔除，
    # 避免模块导入阶段因缺失属性失败。
    "complex32": getattr(torch, "complex32", None),
    "complex64": torch.complex64,
    "complex128": torch.complex128,
}
_TORCH_DTYPE = {k: v for k, v in _TORCH_DTYPE.items() if v is not None}
_COMPLEX32 = getattr(torch, "complex32", None)

_MULS_TOLERANCE = {
    "float16": {"standard": "mix_tolerance"},
    "bfloat16": {"standard": "mix_tolerance"},
    "float32": {"standard": "mix_tolerance"},
    "float64": {"standard": "stat_rel_err"},
    "complex64": {"standard": "stat_rel_err"},
    "complex128": {"standard": "stat_rel_err"},
    "int8": {"standard": "binary_equal"},
    "int16": {"standard": "binary_equal"},
    "int32": {"standard": "binary_equal"},
    "int64": {"standard": "binary_equal"},
    "uint8": {"standard": "binary_equal"},
    "bool": {"standard": "binary_equal"},
}
if "complex32" in _TORCH_DTYPE:
    _MULS_TOLERANCE["complex32"] = {"standard": "stat_rel_err"}


def _first_dtype_name(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        value = value[0]
    if isinstance(value, torch.dtype):
        return str(value).split(".")[-1].lower()
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return name.lower()
    return str(value).lower().strip().strip("'\"() ").split(".")[-1]


def _resolve_out_dtype(kwargs, fallback=None):
    """输出 dtype：output_dtypes -> tensor_dtypes 末位 -> 回退值。

    显式声明但无法归一化/不在支持表时抛 ValueError，避免静默回退到输入 dtype。
    """
    for key in ("output_dtypes", "output_dtype", "out_dtypes", "out_dtype"):
        raw = kwargs.get(key)
        name = _first_dtype_name(raw)
        if name is None:
            continue
        if name in _TORCH_DTYPE:
            return _TORCH_DTYPE[name]
        raise ValueError("muls golden: unsupported declared output dtype %r" % (raw,))
    declared = kwargs.get("tensor_dtypes")
    if declared:
        if isinstance(declared, (list, tuple)) and declared:
            raw = declared[-1]
        else:
            raw = declared
        name = _first_dtype_name(raw)
        if name in _TORCH_DTYPE:
            return _TORCH_DTYPE[name]
        if name is not None:
            raise ValueError(
                "muls golden: unsupported declared tensor dtype %r" % (raw,)
            )
    return fallback


def _complex32_mul(x, value):
    """complex32(BComplex32) 无 CPU 核：拆实虚部按 fp32 相乘，重组 complex64。"""
    real, imag = torch.view_as_real(x).unbind(-1)
    real = real.float()
    imag = imag.float()
    value = _scalar_value(value)
    if isinstance(value, complex):
        vr, vi = float(value.real), float(value.imag)
        out_real = real * vr - imag * vi
        out_imag = real * vi + imag * vr
    else:
        v = float(value)
        out_real = real * v
        out_imag = imag * v
    return torch.complex(out_real, out_imag)


def _aclnn_mul(x, value, out_dtype):
    """aclnn 参考：complex32 走拆解路径；其余按 torch.mul 自然提升后按 out 回写。

    出参为浮点时，整型输入先按 promote 结果做浮点乘法再 cast（如 int32×f32→bf16），
    不能提前走 _int_mul 的整型取整；出参为整型时由 out 的 cast 完成回写。kernel/GEIR
    的整型输出语义仍由 _torch_muls/_int_mul 处理。
    """
    value = _scalar_value(value)
    if torch.is_tensor(x) and _COMPLEX32 is not None and x.dtype == _COMPLEX32:
        result = _complex32_mul(x, value)
    else:
        result = torch.mul(x, value)
    target = out_dtype
    if target is None:
        target = x.dtype if torch.is_tensor(x) else None
    if target is not None and result.dtype != target:
        result = result.to(target)
    return result


class ThirdPartyImpl:
    """torch 三方标杆（各模式共用）：标量乘数经属性（value/other）绑定。"""

    def __init__(self, *, value=None, other=None, **kwargs):
        self.factor = value if value is not None else other

    def __call__(self, *args, **kwargs):
        x = args[0] if args else list(kwargs.values())[0]
        return [_torch_muls(x, self.factor)]


class MulsTestSpec:
    """kernel/GEIR 流程：numpy 入/出。"""

    @staticmethod
    def golden(x, value=1.0, **kwargs):
        """kernel/GEIR golden：numpy → torch 计算 → numpy 回转。"""
        from ttk.utilities import numpy_to_torch_tensor, torch_to_numpy_tensor

        input_dtypes = tuple(kwargs.get("input_dtypes") or ())
        dtype = str(input_dtypes[0]).lower() if input_dtypes else None

        if dtype == "complex32":
            real = torch.from_numpy(numpy.asarray(x)[..., 0]).to(torch.float32)
            imag = torch.from_numpy(numpy.asarray(x)[..., 1]).to(torch.float32)
            v = _scalar_value(value)
            res_torch = torch.stack(
                (
                    torch.mul(real, v).to(torch.float16),
                    torch.mul(imag, v).to(torch.float16),
                ),
                dim=-1,
            )
            return [torch_to_numpy_tensor(res_torch)]

        x_torch = numpy_to_torch_tensor(x)
        return [torch_to_numpy_tensor(_torch_muls(x_torch, value))]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = _MULS_TOLERANCE


class AclnnMulsTestSpec:
    """aclnnMuls 流程：out = mul(self, other)，other 为标量。"""

    @staticmethod
    def golden(self, other, out=None, **kwargs):
        out_dtype = (
            out.dtype
            if torch.is_tensor(out)
            else _resolve_out_dtype(kwargs, self.dtype)
        )
        return [_aclnn_mul(self, other, out_dtype)]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = _MULS_TOLERANCE


class AclnnInplaceMulsTestSpec:
    """aclnnInplaceMuls 流程：selfRef = mul(selfRef, other)，other 为标量。"""

    @staticmethod
    def golden(selfRef, other, **kwargs):
        out_dtype = _resolve_out_dtype(kwargs, selfRef.dtype)
        return [_aclnn_mul(selfRef, other, out_dtype)]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = _MULS_TOLERANCE


class TorchMulTestSpec:
    """e2e 流程（torch.mul）：torch 入/出，other 为标量。"""

    @staticmethod
    def golden(input, other, **kwargs):
        """complex32 回写输入 dtype；其余按 torch.mul 自然类型提升。"""
        value = _scalar_value(other)
        if (
            torch.is_tensor(input)
            and _COMPLEX32 is not None
            and input.dtype == _COMPLEX32
        ):
            return [_complex32_mul(input, value).to(input.dtype)]
        return [torch.mul(input, value)]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = _MULS_TOLERANCE
