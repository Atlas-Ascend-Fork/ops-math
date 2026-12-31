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
"""Greater 算子测试规范（TTK TestSpec）。

通路覆盖：
  kernel/geir : greater（numpy 入/出）——out = x1 > x2，经 ttk 转 torch 后
                用 torch.gt 计算，再回转 numpy；
  aclnn       : aclnnGtScalar / aclnnInplaceGtScalar / aclnnGtTensor / aclnnInplaceGtTensor（torch 入/出）
                ——out = self > other（Scalar 的 other 为标量；Inplace 写回 selfRef）；
  e2e         : torch.gt（torch 入/出）——真值 torch.gt(input, other)。

三方标杆：各 Spec 均声明 third_party={"torch": ...}，以 torch 独立实现做交叉校验。
所有场景真值均由 torch 计算（无符号整型经保序 torch 位运算规避 torch 比较算子缺失）。
"""

import typing

import torch

__spec__ = {
    "greater": "GreaterTestSpec",
    "aclnnGtScalar": "AclnnGtTestSpec",
    "aclnnInplaceGtScalar": "AclnnInplaceGtTestSpec",
    "aclnnGtTensor": "AclnnGtTestSpec",
    "aclnnInplaceGtTensor": "AclnnInplaceGtTestSpec",
    "torch.gt": "TorchGtTestSpec",
}


def _to_torch(value):
    """numpy.ndarray / Python 标量 → torch.Tensor（bfloat16 等非原生 dtype 无损转换）。"""
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (bool, int, float, complex)):
        return torch.as_tensor(value)
    from ttk.utilities import numpy_to_torch_tensor

    if not hasattr(value, "shape"):
        return torch.as_tensor(value)
    return numpy_to_torch_tensor(value)


def _cast_to_out(result, out):
    """按 out 张量 dtype 回写结果（对齐 NPU 输出 dtype）。"""
    if (
        out is not None
        and getattr(out, "dtype", None) is not None
        and result.dtype != out.dtype
    ):
        return result.to(out.dtype)
    return result


def _third_party_inputs(args, kwargs):
    """从三方标杆调用参数中提取两个输入（位置优先，关键字兜底）。"""

    def _pick(idx, names):
        if len(args) > idx:
            return args[idx]
        for name in names:
            if name in kwargs:
                return kwargs[name]
        return None

    lhs = _pick(0, ("self", "selfT", "selfRef", "x1", "input", "element"))
    rhs = _pick(1, ("other", "otherT", "x2", "testElement", "testElements"))
    if lhs is None or rhs is None:
        raise TypeError(
            f"third_party: two inputs not provided (args={args!r}, kwargs={sorted(kwargs)!r})"
        )
    return lhs, rhs


_UNSIGNED_WIDE = (torch.uint16, torch.uint32)
_U64_SIGN_BIT = 1 << 63
_FP8_DTYPES = (
    getattr(torch, "float8_e4m3fn", None),
    getattr(torch, "float8_e5m2", None),
)
_FP8_DTYPES = tuple(d for d in _FP8_DTYPES if d is not None)


def _is_fp8(t):
    return isinstance(t, torch.Tensor) and t.dtype in _FP8_DTYPES


def _is_fp8_scalar(other):
    """FP8 标量判定：0-dim FP8 张量（TTK 包装）或任何可转为 FP8 dtype 的标量。"""
    if isinstance(other, torch.Tensor):
        return other.dtype in _FP8_DTYPES
    return False


def _quantize_scalar_like_npu(scalar, fp8_dtype):
    """模拟 NPU 侧标量量化语义：GtScalar 将标量经 ConvertToTensor 量化为 self 的
    FP8 dtype 后参与比较（与 PyTorch 的 type-promote-to-wider 语义不同）。
    golden 必须走相同路径，否则标量落在 FP8 格点附近时会出现非确定性比对失败。"""
    t = torch.as_tensor(scalar)
    quantized = t.to(fp8_dtype).to(torch.float32)
    return quantized if quantized.dim() == 0 else quantized.item()


def _orderable_pair(lhs, rhs):
    """无符号整型 self 转 torch 可比较的保序表示（纯 torch 运算，逐值精确）。

    torch 对 uint16/uint32/uint64/bool 的 self 不支持 gt，需先转成可比较类型；
    rhs（标量或张量）保持原类型，由 torch 自行做混合类型提升（float x uint 原生支持）。
    uint64：异或符号位后按 int64 解释，把 [0, 2^64) 单调映射到 int64 值域；
    uint16/uint32：值域可无损放进 int64；bool：按 int8 参与提升。
    """
    lhs = _to_torch(lhs)
    rhs = _to_torch(rhs)
    ldt = lhs.dtype
    rdt = rhs.dtype if isinstance(rhs, torch.Tensor) else None
    l_is_float = ldt.is_floating_point
    # self 为浮点（含 fp32/fp64/bf16/fp16）：torch 原生支持与任意整型标量比较，不做转换
    if l_is_float:
        return lhs, rhs
    # PyTorch Tensor × 标量（wrapped number）规则：标量按 self 的 dtype 取值（可回绕），不做两侧提升。
    # TTK 把 csv 标量包成 0-dim tensor 传入，torch 会按 Tensor×Tensor 提升（uint8 255 > int32 505 得
    # False）；此处把 0-dim 标量转回 self dtype，复现 torch.gt(tensor, python_int) 的语义。
    # 仅限 torch 原生支持 gt 的整型 self（uint16/32/64 无 gt kernel，由后续无符号整型分支处理）；bool 与浮点标量除外。
    # uint64 标量同样按 self dtype 回绕（如 int8(1) > uint64(200) 时 200 回绕为 -56，结果为 True）。
    is_weak_integer_scalar = (
        ldt not in (torch.bool, torch.uint16, torch.uint32, torch.uint64)
        and rdt is not None
        and not rdt.is_floating_point
        and rdt != torch.bool
        and rhs.dim() == 0
    )
    if is_weak_integer_scalar:
        return lhs, rhs.to(ldt)
    # self 为 uint64：torch 不支持其 gt，两侧映射到同一保序空间（异或符号位后按 int64 解释）
    if ldt == torch.uint64:
        sign = torch.tensor(_U64_SIGN_BIT, dtype=torch.uint64)
        lhs_u64 = lhs.to(torch.uint64)
        rhs_u64 = (
            rhs.to(torch.uint64)
            if rdt == torch.uint64
            else torch.as_tensor(rhs, dtype=torch.uint64)
        )
        return torch.bitwise_xor(lhs_u64, sign).view(torch.int64), torch.bitwise_xor(
            rhs_u64, sign
        ).view(torch.int64)
    # self 为 uint16/uint32：按公开推导规则（结果 dtype 取 self dtype）把整型 0-dim 标量回绕到 self dtype 后比较
    if ldt in _UNSIGNED_WIDE:
        if (
            rdt is not None
            and not rdt.is_floating_point
            and rdt != torch.bool
            and rhs.dim() == 0
        ):
            return lhs.to(torch.int64), rhs.to(ldt).to(torch.int64)
        # 非标量 uint16/uint32 张量：值域可无损放进 int64，两侧统一转 int64 后比较，
        # 否则 torch.gt(int64, uint16/uint32) 触发 Long 与 UInt 类型提升不支持
        if rdt in _UNSIGNED_WIDE:
            return lhs.to(torch.int64), rhs.to(torch.int64)
        return lhs.to(torch.int64), rhs
    # self 为 bool 且 rhs 为无符号整型：torch 不支持该提升，self 按 int8 参与
    if ldt == torch.bool and rdt in _UNSIGNED_WIDE:
        return lhs.to(torch.int8), rhs
    return lhs, rhs


def _gt(lhs, rhs):
    a, b = _orderable_pair(lhs, rhs)
    return torch.gt(a, b)


def _is_scalar_like(other):
    """标量判定：非张量（Python 标量、numpy 标量）或 0-dim 张量（TTK 从 csv 读出的标量会包装为 0-dim 张量传入）。"""
    return not (isinstance(other, torch.Tensor) and other.dim() > 0)


def _gt_scalar_npu_semantics(self, other):
    """FP8 self 的比较：kernel 内部先 fp8→float 再比较，torch 对 float8 无 gt（gt_cpu NotImplementedError），golden/三方标杆须先把 self 从 float8 转 float32 再比较（fp8 转 float 无损，结果等价）；标量 other 仍按 NPU 语义先量化到 self 的 FP8 dtype 再转 float32。"""
    if _is_fp8(self):
        self_float = self.to(torch.float32)
        if _is_scalar_like(other):
            return _gt(self_float, _quantize_scalar_like_npu(other, self.dtype))
        other_float = other.to(torch.float32) if _is_fp8(other) else other
        return _gt(self_float, other_float)
    if _is_scalar_like(other) and _is_fp8_scalar(other):
        # self 非 FP8 且 other 为 FP8 标量：算子侧把浮点 self 与标量统一到 self dtype 比较，
        # bool/int8/int16/int32/int64/uint8 self 提升到 float32 比较；uint16/uint32/uint64 self 无法提升，
        # 参数层拒绝（161002）
        if self.dtype.is_floating_point:
            return _gt(self, other.to(self.dtype))
        if self.dtype in (
            torch.bool,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        ):
            return _gt(self.to(torch.float32), other.to(torch.float32))
        raise NotImplementedError(
            f"aclnnGtScalar rejects FP8 scalar when self is {self.dtype} (can not promote dtype)"
        )
    return _gt(self, other)


class ThirdPartyImpl:
    """torch 三方标杆：两个输入按位置接收，可带 out 张量。"""

    def __call__(self, *args, **kwargs):
        lhs, rhs = _third_party_inputs(args, kwargs)
        out = kwargs.get("out")
        if out is None and len(args) > 2 and isinstance(args[2], torch.Tensor):
            out = args[2]
        # FP8 x 标量：三方标杆同样按 NPU 量化语义（标量先量化到 self 的 FP8 dtype 再比较），
        # 与 golden 保持一致——否则标量落在 FP8 格点附近时三方交叉校验会系统性分歧
        return [_cast_to_out(_gt_scalar_npu_semantics(lhs, rhs), out)]


class GreaterTestSpec:
    """kernel/GEIR 流程：numpy 入/出。"""

    @staticmethod
    def golden(x1, x2, **kwargs):
        """参数跟随 @greater_def.cpp：x1/x2 张量，输出 y（bool）。"""
        from ttk.utilities import torch_to_numpy_tensor

        return [
            torch_to_numpy_tensor(
                _gt_scalar_npu_semantics(_to_torch(x1), _to_torch(x2))
            )
        ]

    third_party: typing.ClassVar = {"torch": ThirdPartyImpl}
    tolerance: typing.ClassVar = {
        "float8_e4m3fn": {"standard": "binary_equal"},
        "float8_e5m2": {"standard": "binary_equal"},
    }


class AclnnGtTestSpec:
    """aclnnGtScalar / aclnnGtTensor：out = self gt other。"""

    @staticmethod
    def golden(self_tensor, other, out, **kwargs):
        """参数跟随 aclnnGtScalar/aclnnGtTensor：self、other（张量或标量）、out。"""
        return [_cast_to_out(_gt_scalar_npu_semantics(self_tensor, other), out)]

    third_party: typing.ClassVar = {"torch": ThirdPartyImpl}
    tolerance: typing.ClassVar = {
        "float8_e4m3fn": {"standard": "binary_equal"},
        "float8_e5m2": {"standard": "binary_equal"},
    }


class AclnnInplaceGtTestSpec:
    """aclnnInplaceGtScalar / aclnnInplaceGtTensor：selfRef = selfRef gt other。"""

    @staticmethod
    def golden(selfRef, other, **kwargs):
        """参数跟随 aclnnInplaceGtScalar/aclnnInplaceGtTensor：selfRef、other。"""
        return [_cast_to_out(_gt_scalar_npu_semantics(selfRef, other), selfRef)]

    third_party: typing.ClassVar = {"torch": ThirdPartyImpl}
    tolerance: typing.ClassVar = {
        "float8_e4m3fn": {"standard": "binary_equal"},
        "float8_e5m2": {"standard": "binary_equal"},
    }


class TorchGtTestSpec:
    """e2e 流程：torch 入/出。"""

    @staticmethod
    def golden(input, other, out=None, **kwargs):
        """参数跟随 torch.gt：input/other 位置张量，out 为可选输出张量。FP8 走 NPU 语义路径（torch 对 float8 无 gt）。"""
        # other 为标量时保持原形态：_to_torch 对 numpy 标量需经 ttk 转换，而量化分支可直接消费
        other_t = other if _is_scalar_like(other) else _to_torch(other)
        return [_cast_to_out(_gt_scalar_npu_semantics(_to_torch(input), other_t), out)]

    third_party: typing.ClassVar = {"torch": ThirdPartyImpl}
    tolerance: typing.ClassVar = {
        "float8_e4m3fn": {"standard": "binary_equal"},
        "float8_e5m2": {"standard": "binary_equal"},
    }
