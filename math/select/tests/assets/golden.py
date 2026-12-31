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
"""Select 算子测试规范（TTK TestSpec）。

kernel/GEIR = select（numpy 入/出）：out = condition ? x1 : x2；
aclnn = aclnnSWhere（torch 入/出）：out = condition ? self : other；
e2e = torch.where（torch 入/出）；
e2e(tf) = tf.raw_ops.Select（tf.Tensor 入/出）。
"""

import numpy
import torch

__spec__ = {
    "select": "SelectTestSpec",
    "aclnnSWhere": "AclnnSWhereTestSpec",
    "torch.where": "TorchWhereTestSpec",
    "tf.raw_ops.Select": "SelectTensorFlowTestSpec",
}

_FP8_NUMPY_DTYPE_NAMES = ("float8_e4m3fn", "float8_e5m2")


def _is_fp8_numpy(arr):
    """numpy ndarray dtype name is float8_e4m3fn / float8_e5m2 (ml_dtypes)."""
    return arr.dtype.name in _FP8_NUMPY_DTYPE_NAMES


def _select_bytes_numpy(condition, x1, x2):
    """FP8 kernel golden: select raw bytes so NaN/Inf/±0 bit patterns are preserved.

    condition is left-aligned to x1 (trailing 1s appended when cond.ndim < x1.ndim), matching the
    kernel/GEIR contract and the non-FP8 _where_kernel path.
    ascontiguousarray turns 0-d inputs into 1-d, so the result is reshaped back to the broadcast shape.
    """
    cond = numpy.asarray(condition).astype(bool)
    if cond.ndim < numpy.ndim(x1):
        cond = cond.reshape(cond.shape + (1,) * (numpy.ndim(x1) - cond.ndim))
    out_shape = numpy.broadcast_shapes(cond.shape, numpy.shape(x1), numpy.shape(x2))
    a8 = numpy.ascontiguousarray(x1).view(numpy.uint8)
    b8 = numpy.ascontiguousarray(x2).view(numpy.uint8)
    res8 = numpy.where(cond, a8, b8)
    return res8.view(x1.dtype).reshape(out_shape)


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


def _inject_all256_bytes(arr, reverse=False):
    """Overwrite a 1-D FP8 numpy array with the full 256-encoding cycle (uint8 view)."""
    flat = numpy.ascontiguousarray(arr).reshape(-1)
    b = _all256_bytes_u8(flat.size)
    if reverse:
        b = b[::-1].copy()
    flat.view(numpy.uint8)[:] = b
    return arr


_ALL256_REQUIRED = {0x7F, 0xFF, 0x00, 0x80, 0x7C, 0xFC, 0x01}


def _assert_all_bytes_injected(kwargs, *tensors):
    """Guard for *_all_bytes cases: inputs must carry NaN/Inf/±0/subnormal encodings, else the case is vacuous.

    Accepts numpy (uint8 view) or torch (uint8 view) FP8 tensors.
    """
    if not _is_all_bytes_case(kwargs):
        return
    for t in tensors:
        if isinstance(t, torch.Tensor):
            present = set(torch.unique(t.view(torch.uint8)).tolist())
        else:
            present = set(numpy.unique(numpy.asarray(t).view(numpy.uint8)).tolist())
        missing = _ALL256_REQUIRED - present
        if missing:
            raise AssertionError(
                f"all_bytes case inputs lack special encodings {sorted(hex(m) for m in missing)}; "
                "customize_inputs injection did not take effect"
            )


def _assert_cond_injected(kwargs, condition):
    """Guard for cond_all_true / cond_all_false cases: condition must be the constant the case name promises.

    Accepts numpy or torch bool tensors.
    """
    fill = _cond_fill_value(kwargs)
    if fill is None:
        return
    if isinstance(condition, torch.Tensor):
        ok = bool((condition == fill).all())
    else:
        ok = bool((numpy.asarray(condition).astype(bool) == fill).all())
    if not ok:
        raise AssertionError(
            f"cond_all_{'true' if fill else 'false'} case condition is not constant {fill}; "
            "customize_inputs injection did not take effect"
        )


def _to_fp32(t):
    if t.dtype in (torch.bfloat16, torch.float16):
        return t.to(torch.float32)
    return t


def _cast_to_out(result, out):
    """按 out 张量的 dtype 回写结果（对齐 NPU 输出 dtype）。"""
    if out is not None and result.dtype != out.dtype:
        return result.to(out.dtype)
    return result


_UINT_SELECT_TYPES = (torch.uint16, torch.uint32, torch.uint64)


def _where(condition, x, y):
    """torch.where 兜底：where_cpu 未实现 uint16/uint32/uint64，改走 numpy 保持精确。"""
    cond = condition.to(torch.bool)
    if x.dtype in _UINT_SELECT_TYPES or y.dtype in _UINT_SELECT_TYPES:
        return torch.from_numpy(numpy.where(cond.numpy(), x.numpy(), y.numpy())).clone()
    return torch.where(cond, x, y)


def _left_align_cond(condition, x1):
    """左对齐广播：condition 维数少于 x1 时在尾部补 1 维，使 condition 的轴与 x1 的前几轴对齐。"""
    cond = condition.to(torch.bool)
    if cond.dim() < x1.dim():
        cond = cond.reshape(cond.shape + (1,) * (x1.dim() - cond.dim()))
    return cond


def _where_kernel(condition, x1, x2):
    """Select kernel/GEIR 路径：左对齐广播，condition 维数不足时在尾部补 1 维。"""
    cond = _left_align_cond(condition, x1)
    return _where(cond, x1, x2)


def _select_tf(condition, x1, x2):
    """TensorFlow 实现 select（左对齐广播，与 kernel/GEIR 一致）。

    tf.raw_ops.Select 的 condition 仅接受标量 / 首维向量 / 同 shape，无法覆盖
    kernel 的全部左对齐广播情形（如 condition (32, 1) 对 x1 (32, 1, 192)），故先把
    condition 左对齐补齐到 x1 的维数，再 broadcast_to 到 x1 shape，最后调
    tf.raw_ops.Select。
    """
    import tensorflow as tf

    cond = tf.cast(condition, tf.bool)
    x1_t = tf.convert_to_tensor(x1)
    x2_t = tf.convert_to_tensor(x2)
    pad = x1_t.shape.rank - cond.shape.rank
    if pad > 0:
        cond = tf.reshape(
            cond, tf.concat([tf.shape(cond), tf.ones([pad], tf.int32)], axis=0)
        )
    cond = tf.broadcast_to(cond, tf.shape(x1_t))
    return tf.raw_ops.Select(condition=cond, x=x1_t, y=x2_t)


_FP8_DTYPES = (
    getattr(torch, "float8_e4m3fn", None),
    getattr(torch, "float8_e5m2", None),
)
_FP8_DTYPES = tuple(d for d in _FP8_DTYPES if d is not None)


def _is_fp8(t):
    return t.dtype in _FP8_DTYPES


def _select_bytes(condition, a, b):
    """FP8 三元组按原始字节选择（与 NPU SelectV2 字节路径一致，保留位模式）。"""
    av = a.view(torch.uint8)
    bv = b.view(torch.uint8)
    res = torch.where(condition.to(torch.bool), av, bv)
    return res.view(a.dtype)


def _third_party_inputs(
    args,
    kwargs,
    first_names=("condition", "cond"),
    second_names=("self", "selfT", "x1", "input"),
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
            "select third_party: input tensors %s not provided (args=%r, kwargs=%r)"
            % (missing, args, sorted(kwargs))
        )
    return first, second, third


class ThirdPartyImpl:
    """torch 三方标杆（各模式共用）：三个输入按位置接收（``self`` 为保留名）。"""

    def __call__(self, *args, **kwargs):
        c, a, b = _third_party_inputs(args, kwargs)
        if _is_fp8(a) and _is_fp8(b) and a.dtype == b.dtype:
            return [_select_bytes(c, a, b)]
        return [_where(c, a, b)]


class SelectThirdPartyImpl(ThirdPartyImpl):
    """select kernel 三方标杆：左对齐广播（condition 维数不足时尾部补 1），与 SelectTestSpec.golden 同契约。"""

    def __call__(self, *args, **kwargs):
        c, a, b = _third_party_inputs(args, kwargs)
        c = _left_align_cond(c, a)
        if _is_fp8(a) and _is_fp8(b) and a.dtype == b.dtype:
            return [_select_bytes(c, a, b)]
        return [_where_kernel(c, a, b)]


class SelectTfRef:
    """select kernel 三方标杆（TF）：参数名对齐 @select_def.cpp（condition/x1/x2）。"""

    def __call__(self, condition, x1, x2, **kwargs):
        return [_select_tf(condition, x1, x2)]


class SelectTestSpec:
    """kernel/GEIR 流程：numpy 入/出。"""

    @staticmethod
    def golden(condition, x1, x2, **kwargs):
        """kernel/GEIR golden：numpy → torch 计算 → numpy 回转。
        FP8 同格式三元组按原始字节选择（位模式与 NPU 一致，不走 torch 数值路径）。"""
        if _is_fp8_numpy(x1) and _is_fp8_numpy(x2) and x1.dtype == x2.dtype:
            _assert_all_bytes_injected(kwargs, x1, x2)
            _assert_cond_injected(kwargs, condition)
            return [_select_bytes_numpy(condition, x1, x2)]
        from ttk.utilities import numpy_to_torch_tensor, torch_to_numpy_tensor

        cond_t = torch.as_tensor(numpy.asarray(condition))
        x1_orig = numpy_to_torch_tensor(x1)
        x2_orig = numpy_to_torch_tensor(x2)
        x1_t = _to_fp32(x1_orig)
        x2_t = _to_fp32(x2_orig)
        res = _where_kernel(cond_t, x1_t, x2_t)
        if res.dtype != x1_orig.dtype:
            res = res.to(x1_orig.dtype)
        return [torch_to_numpy_tensor(res)]

    @staticmethod
    def customize_inputs(condition, x1, x2, **kwargs):
        """all_bytes: FP8 then/else overwritten with the full 256-encoding cycle; cond_all_*: constant condition.

        TTK maps plugin_type ``input`` to this attribute and requires the (possibly in-place
        modified) arrays to be returned; returning None makes the kernel input generator fail.
        """
        fill = _cond_fill_value(kwargs)
        if fill is not None:
            numpy.asarray(condition).reshape(-1)[:] = fill
            return condition, x1, x2
        if not _is_all_bytes_case(kwargs):
            return condition, x1, x2
        if _is_fp8_numpy(x1) and _is_fp8_numpy(x2):
            cond = numpy.asarray(condition).reshape(-1)
            cond[:] = numpy.arange(cond.size) % 2 == 0
            _inject_all256_bytes(x1)
            _inject_all256_bytes(x2, reverse=True)
        return condition, x1, x2

    third_party = {"torch": SelectThirdPartyImpl, "tf": SelectTfRef}
    # FP8 payload is selected by raw byte: NaN/Inf/±0 encodings cannot be checked by float compare
    tolerance = {
        "float8_e4m3fn": {"standard": "binary_equal"},
        "float8_e5m2": {"standard": "binary_equal"},
    }


class AclnnSWhereTestSpec:
    """aclnnSWhere 流程：out = condition ? self : other。"""

    def golden(condition, selfT, other, out, **kwargs):
        """参数跟随 aclnnSWhere：condition、self、other 张量，out 张量。
        FP8 同格式三元组按原始字节选择（位模式与 NPU 一致）。"""
        if (
            _is_fp8(selfT)
            and _is_fp8(other)
            and out is not None
            and out.dtype == selfT.dtype
        ):
            _assert_all_bytes_injected(kwargs, selfT, other)
            _assert_cond_injected(kwargs, condition)
            return [_select_bytes(condition, selfT, other)]
        return [_cast_to_out(_where(condition, selfT, other), out)]

    @staticmethod
    def customize_inputs(condition, selfT, other, out, **kwargs):
        """all_bytes: FP8 self/other overwritten with the full 256-encoding cycle; cond_all_*: constant condition.

        TTK maps plugin_type ``input`` to this method and writes back the returned sequence
        into the input tensor slots (pure outputs excluded), so the three input tensors
        are returned after in-place injection.
        """
        fill = _cond_fill_value(kwargs)
        if fill is not None:
            condition[:] = fill
            return condition, selfT, other
        if not _is_all_bytes_case(kwargs):
            return condition, selfT, other
        if _is_fp8(selfT) and _is_fp8(other):
            condition[:] = (
                torch.arange(condition.numel(), device=condition.device)
                .remainder(2)
                .eq(0)
                .reshape(condition.shape)
            )
            n = selfT.numel()
            cyc = torch.arange(n, dtype=torch.int64).remainder(256).to(torch.uint8)
            selfT.view(torch.uint8).reshape(-1)[:] = cyc
            other.view(torch.uint8).reshape(-1)[:] = cyc.flip(0)
        return condition, selfT, other

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float8_e4m3fn": {"standard": "binary_equal"},
        "float8_e5m2": {"standard": "binary_equal"},
    }


class TorchWhereTestSpec:
    """e2e 流程：torch 入/出。"""

    def golden(condition, input, other, **kwargs):
        """参数跟随 torch.where：condition/input/other 位置张量。"""
        return [torch.where(condition, input, other)]

    third_party = {"torch": ThirdPartyImpl}


class TfSelectRef:
    """E2E 三方标杆：参数名对齐 tf.raw_ops.Select(condition, x, y)。"""

    def __call__(self, condition, x, y, **kwargs):
        return [_select_tf(condition, x, y)]


class SelectTensorFlowTestSpec:
    """e2e(tf) 流程：tf.raw_ops.Select（tf.Tensor 入/出）。"""

    @staticmethod
    def golden(condition, x, y, **kwargs):
        """参数跟随 tf.raw_ops.Select：condition / x / y 张量（左对齐广播）。"""
        return [_select_tf(condition, x, y)]

    third_party = {"tf": TfSelectRef}
