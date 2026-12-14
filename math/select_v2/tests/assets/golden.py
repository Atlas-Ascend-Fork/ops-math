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
"""SelectV2 算子测试规范（TTK TestSpec）。

kernel/GEIR = select_v2（numpy 入/出）：out = condition ? then : else；
aclnn = aclnnSWhere（torch 入/出）：out = condition ? self : other；
e2e = torch_npu.npu_select_v2 / torch.where（torch 入/出）。
"""

import numpy
import torch

__spec__ = {
    "select_v2": "SelectV2TestSpec",
    "aclnnSWhere": "AclnnSWhereTestSpec",
    "torch.where": "TorchWhereTestSpec",
}


def _to_fp32(t):
    if t.dtype in (torch.bfloat16, torch.float16):
        return t.to(torch.float32)
    return t


def _cast_to_out(result, out):
    """按 out 张量的 dtype 回写结果（对齐 NPU 输出 dtype）。"""
    if out is not None and result.dtype != out.dtype:
        return result.to(out.dtype)
    return result


def _where(condition, x1, x2):
    """torch.where 包装，处理 uint32/uint64 等 torch 不支持的原生类型。

    uint32/uint64 经 int64 中转后回写：uint32 在 int64 内值无损；
    uint64 按位重解释（.to 往返无损），选择结果再 .to 回原 dtype。
    """
    cond_t = (
        condition.to(torch.bool)
        if isinstance(condition, torch.Tensor)
        else torch.as_tensor(numpy.asarray(condition).astype(bool))
    )
    x1_t = x1 if isinstance(x1, torch.Tensor) else torch.as_tensor(numpy.asarray(x1))
    x2_t = x2 if isinstance(x2, torch.Tensor) else torch.as_tensor(numpy.asarray(x2))
    x1_t = x1_t.to(cond_t.device)
    x2_t = x2_t.to(cond_t.device)
    promoted = torch.promote_types(x1_t.dtype, x2_t.dtype)
    x1_t = x1_t.to(promoted)
    x2_t = x2_t.to(promoted)
    if promoted in (torch.uint32, torch.uint64):
        return torch.where(cond_t, x1_t.to(torch.int64), x2_t.to(torch.int64)).to(
            promoted
        )
    return torch.where(cond_t, x1_t, x2_t)


def _third_party_inputs(
    args,
    kwargs,
    first_names=("condition", "cond"),
    second_names=("self", "x1", "input"),
    third_names=("other", "x2"),
):
    """从三方标杆调用参数中提取三个输入张量（位置优先，kwargs 兜底）。"""

    def _pick(idx, names):
        if len(args) > idx:
            return args[idx]
        for name in names:
            if name in kwargs:
                return kwargs[name]
        return None

    first = _pick(0, first_names)
    second = _pick(1, second_names)
    third = _pick(2, third_names)
    missing = [
        n for n, v in (("condition", first), ("x1", second), ("x2", third)) if v is None
    ]
    if missing:
        raise TypeError(
            "select_v2 third_party: input tensors %s not provided (args=%r, kwargs=%r)"
            % (missing, args, sorted(kwargs))
        )
    return first, second, third


class ThirdPartyImpl:
    """torch 三方标杆（各模式共用）：三个输入按位置接收（``self`` 为保留名）。"""

    def __call__(self, *args, **kwargs):
        c, a, b = _third_party_inputs(args, kwargs)
        return [_where(c, a, b)]


_FP8_NUMPY_DTYPE_NAMES = ("float8_e4m3fn", "float8_e5m2")


def _is_fp8_numpy(arr):
    """numpy ndarray dtype name is float8_e4m3fn / float8_e5m2 (ml_dtypes)."""
    return numpy.asarray(arr).dtype.name in _FP8_NUMPY_DTYPE_NAMES


def _select_bytes_numpy(condition, then, else_):
    """FP8 kernel golden: select raw bytes so NaN/Inf/±0 bit patterns are preserved.

    numpy broadcasting is trailing-aligned (matches the kernel and torch.where).
    ascontiguousarray turns 0-d inputs into 1-d, so the result is reshaped back to the broadcast shape.
    """
    cond = numpy.asarray(condition).astype(bool)
    out_shape = numpy.broadcast_shapes(
        cond.shape, numpy.shape(then), numpy.shape(else_)
    )
    a8 = numpy.ascontiguousarray(then).view(numpy.uint8)
    b8 = numpy.ascontiguousarray(else_).view(numpy.uint8)
    res8 = numpy.where(cond, a8, b8)
    return res8.view(then.dtype).reshape(out_shape)


def _case_name(kwargs):
    """Testcase name from harness kwargs; raises when the harness stops providing it.

    Injection and the all_bytes guard both key off this name. A missing name must fail loudly instead of
    silently turning every *_all_bytes / cond_all_* case into a plain random case.
    """
    name = kwargs.get("testcase_name") or getattr(
        kwargs.get("testcase"), "testcase_name", ""
    )
    if not name:
        raise RuntimeError(
            "customize_inputs/guard need the testcase name (kwargs['testcase_name'] or "
            "kwargs['testcase'].testcase_name) but the harness did not provide one"
        )
    return str(name)


def _is_all_bytes_case(kwargs):
    """Only testcases named *_all_bytes get the 256-encoding injection."""
    return _case_name(kwargs).endswith("all_bytes")


def _cond_fill_value(kwargs):
    """cond_all_true / cond_all_false cases get a constant condition; None otherwise."""
    name = _case_name(kwargs)
    if name.endswith("cond_all_true"):
        return True
    if name.endswith("cond_all_false"):
        return False
    return None


def _all256_bytes_u8(n):
    """0x00..0xFF cycled to n elements: every raw FP8 encoding incl. NaN/Inf/±0/subnormal."""
    return numpy.tile(numpy.arange(256, dtype=numpy.uint8), n // 256 + 1)[:n]


def _all256_bytes_like(arr, reverse=False):
    """New array shaped like arr whose uint8 view is the full 256-encoding cycle."""
    flat = numpy.ascontiguousarray(arr).reshape(-1)
    b = _all256_bytes_u8(flat.size)
    if reverse:
        b = b[::-1].copy()
    return b.reshape(flat.shape).view(flat.dtype).reshape(arr.shape)


_ALL256_REQUIRED = {0x7F, 0xFF, 0x00, 0x80, 0x7C, 0xFC, 0x01}


def _assert_all_bytes_injected(kwargs, *fp8_arrays):
    """Guard for *_all_bytes cases: inputs must carry NaN/Inf/±0/subnormal encodings, else the case is vacuous."""
    if not _is_all_bytes_case(kwargs):
        return
    for arr in fp8_arrays:
        present = set(numpy.unique(numpy.asarray(arr).view(numpy.uint8)).tolist())
        missing = _ALL256_REQUIRED - present
        if missing:
            raise AssertionError(
                f"all_bytes case inputs lack special encodings {sorted(hex(m) for m in missing)}; "
                "customize_inputs injection did not take effect"
            )


def _assert_cond_injected(kwargs, condition):
    """Guard for cond_all_true / cond_all_false cases: condition must be the constant the case name promises."""
    fill = _cond_fill_value(kwargs)
    if fill is None:
        return
    if not bool((numpy.asarray(condition).astype(bool) == fill).all()):
        raise AssertionError(
            f"cond_all_{'true' if fill else 'false'} case condition is not constant {fill}; "
            "customize_inputs injection did not take effect"
        )


class SelectV2TestSpec:
    """kernel/GEIR 流程：numpy 入/出。"""

    @staticmethod
    def golden(condition, then, else_, **kwargs):
        """kernel/GEIR golden：numpy → torch 计算 → numpy 回转。

        GEIR 算子 SelectV2 输入为 condition/then/else，else 是 Python
        关键字，故形参名用 else_。TTK 按位置传递全部输入（condition、then、else）。
        """
        if _is_fp8_numpy(then) and _is_fp8_numpy(else_) and then.dtype == else_.dtype:
            _assert_all_bytes_injected(kwargs, then, else_)
            _assert_cond_injected(kwargs, condition)
            return [_select_bytes_numpy(condition, then, else_)]
        from ttk.utilities import numpy_to_torch_tensor, torch_to_numpy_tensor

        input_dtype = numpy.asarray(then).dtype
        then_t = numpy_to_torch_tensor(then)
        else_t = numpy_to_torch_tensor(else_)
        if then_t.dtype not in (torch.uint32, torch.uint64):
            then_t = _to_fp32(then_t)
            else_t = _to_fp32(else_t)
        res = _where(
            torch.as_tensor(numpy.asarray(condition).astype(bool)), then_t, else_t
        )
        return [torch_to_numpy_tensor(res).astype(input_dtype, copy=False)]

    @staticmethod
    def customize_inputs(condition, then, else_, **kwargs):
        """all_bytes: FP8 then/else replaced by the full 256-encoding cycle (return-value mode).
        cond_all_*: constant condition. Returns the full input tuple (kernel mode consumes return value)."""
        fill = _cond_fill_value(kwargs)
        if fill is not None:
            return (numpy.full_like(numpy.asarray(condition), fill), then, else_)
        if _is_all_bytes_case(kwargs) and _is_fp8_numpy(then) and _is_fp8_numpy(else_):
            cond = numpy.arange(numpy.asarray(condition).size) % 2 == 0
            cond = cond.reshape(numpy.asarray(condition).shape)
            return (
                cond,
                _all256_bytes_like(then),
                _all256_bytes_like(else_, reverse=True),
            )
        return (condition, then, else_)

    third_party = {"torch": ThirdPartyImpl}
    # FP8 payload is selected by raw byte: NaN/Inf/±0 encodings cannot be checked by float compare
    tolerance = {
        "float8_e4m3fn": {"standard": "binary_equal"},
        "float8_e5m2": {"standard": "binary_equal"},
    }


class AclnnSWhereTestSpec:
    """aclnnSWhere 流程：out = condition ? self : other。"""

    def golden(condition, self, other, out, **kwargs):
        """参数跟随 aclnnSWhere：condition、self、other 张量，out 张量。"""
        return [_cast_to_out(_where(condition, self, other), out)]

    third_party = {"torch": ThirdPartyImpl}


class TorchWhereTestSpec:
    """e2e 流程：torch 入/出。"""

    def golden(condition, input, other, **kwargs):
        """参数跟随 torch.where：condition/input/other 位置张量。"""
        return [_where(condition, input, other)]

    third_party = {"torch": ThirdPartyImpl}
