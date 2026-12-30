#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import numpy as np
import torch
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

# AICore tiling uses 64 as the small-shape limit on the padded H/W.
_SMALL_HW_LIMIT = 64

# IEEE754 binary32 / binary16 field layout used by CAST_ROUND.
_FP32_SIGN_TO_FP16_SHIFT = 16
_FP16_SIGN_MASK = 0x8000
_FP32_EXP_SHIFT = 23
_FP32_EXP_MASK = 0xFF
_FP32_MANTISSA_MASK = 0x7FFFFF
_FP32_EXP_MAX = 255
_FP16_INF = 0x7C00
_FP16_QNAN_BIT = 0x0200
_FP32_HIDDEN_BIT = 0x800000
_FP32_EXP_BIAS = 127
_FP16_EXP_BIAS = 15
_FP16_MAX_UNBIASED_EXP = 15
_FP16_MIN_NORMAL_UNBIASED_EXP = -14
_FP16_MANTISSA_SHIFT = 13
_FP16_MANTISSA_MASK = 0x3FF
_FP32_TO_FP16_DISCARDED_MASK = 0x1FFF
_FP32_ROUND_BIT_SHIFT = 12
_FP16_MANTISSA_OVERFLOW = 0x400
_FP16_EXP_SHIFT = 10
_FP16_MAX_BIASED_EXP = 30
_FP16_SUBNORMAL_SHIFT_BASE = 113
_UINT32_MAX_SHIFT = 31
_UINT32_BIT_WIDTH = 32


def _cast_round_fp16(x):
    """Match Ascend CAST_ROUND: carry when the first discarded bit is 1."""
    arr = np.ascontiguousarray(x.detach().to(torch.float32).cpu().numpy())
    bits = arr.view(np.uint32)
    sign = ((bits >> _FP32_SIGN_TO_FP16_SHIFT) & _FP16_SIGN_MASK).astype(np.uint16)
    exp = ((bits >> _FP32_EXP_SHIFT) & _FP32_EXP_MASK).astype(np.int32)
    mant = (bits & _FP32_MANTISSA_MASK).astype(np.uint32)
    out = sign.copy()

    special = exp == _FP32_EXP_MAX
    out[special] = (
        sign[special]
        | np.uint16(_FP16_INF)
        | np.where(mant[special] != 0, np.uint16(_FP16_QNAN_BIT), np.uint16(0))
    )

    finite = (exp > 0) & (exp < _FP32_EXP_MAX)
    sig = mant | np.uint32(_FP32_HIDDEN_BIT)
    unbiased = exp - _FP32_EXP_BIAS

    overflow = finite & (unbiased > _FP16_MAX_UNBIASED_EXP)
    out[overflow] = sign[overflow] | np.uint16(_FP16_INF)

    normal = (
        finite
        & (unbiased >= _FP16_MIN_NORMAL_UNBIASED_EXP)
        & (unbiased <= _FP16_MAX_UNBIASED_EXP)
    )
    kept = ((mant >> _FP16_MANTISSA_SHIFT) & _FP16_MANTISSA_MASK).astype(np.uint32)
    discarded = mant & np.uint32(_FP32_TO_FP16_DISCARDED_MASK)
    carry = ((discarded >> _FP32_ROUND_BIT_SHIFT) & 1).astype(np.uint32)
    kept_c = kept + carry
    renorm = kept_c == _FP16_MANTISSA_OVERFLOW
    kept_c = np.where(renorm, np.uint32(0), kept_c)
    half_exp = unbiased + _FP16_EXP_BIAS + renorm.astype(np.int32)
    half_bits = (
        sign
        | (half_exp.astype(np.uint16) << _FP16_EXP_SHIFT)
        | kept_c.astype(np.uint16)
    )
    out[normal] = half_bits[normal]
    out[normal & (half_exp > _FP16_MAX_BIASED_EXP)] = sign[
        normal & (half_exp > _FP16_MAX_BIASED_EXP)
    ] | np.uint16(_FP16_INF)

    sub = finite & (unbiased < _FP16_MIN_NORMAL_UNBIASED_EXP)
    extra = _FP16_SUBNORMAL_SHIFT_BASE - exp
    total_drop = extra + _FP16_MANTISSA_SHIFT
    safe_drop = np.clip(total_drop, 1, _UINT32_MAX_SHIFT).astype(np.int32)
    kept_s = (sig >> safe_drop).astype(np.uint32)
    first = ((sig >> (safe_drop - 1)) & 1).astype(np.uint32)
    kept_s = np.where(total_drop >= _UINT32_BIT_WIDTH, np.uint32(0), kept_s + first)
    out[sub] = sign[sub] | kept_s[sub].astype(np.uint16)

    return torch.from_numpy(out.view(np.float16).copy())


def _fold_h_fp32(grad_output, pad_top, pad_bottom):
    x = grad_output.to(torch.float32).clone()
    if pad_top:
        acc = x[..., pad_top, :].clone()
        for i in range(pad_top):
            acc = acc + x[..., i, :]
        x[..., pad_top, :] = acc
    if pad_bottom:
        edge = x.shape[-2] - 1 - pad_bottom
        acc = x[..., edge, :].clone()
        for i in range(pad_bottom):
            acc = acc + x[..., x.shape[-2] - 1 - i, :]
        x[..., edge, :] = acc
    return x[..., pad_top : x.shape[-2] - pad_bottom, :]


def _fold_w_fp32(grad_output, pad_left, pad_right):
    x = grad_output.to(torch.float32).clone()
    if pad_left:
        acc = x[..., pad_left].clone()
        for i in range(pad_left):
            acc = acc + x[..., i]
        x[..., pad_left] = acc
    if pad_right:
        edge = x.shape[-1] - 1 - pad_right
        acc = x[..., edge].clone()
        for i in range(pad_right):
            acc = acc + x[..., x.shape[-1] - 1 - i]
        x[..., edge] = acc
    return x[..., pad_left : x.shape[-1] - pad_right]


def _is_fp16_exact(tensor):
    return torch.equal(tensor, tensor.to(torch.float16).to(dtype=tensor.dtype))


def _fp16_golden(grad_output, padding):
    """Reproduce the AICore fp16 path: accumulate in fp32, then cast with the kernel round mode."""
    pad = [int(v) for v in padding]
    pad_left, pad_right, pad_top, pad_bottom = pad
    height, width = int(grad_output.shape[-2]), int(grad_output.shape[-1])
    has_w = pad_left != 0 or pad_right != 0
    has_h = pad_top != 0 or pad_bottom != 0

    # W-only kernel casts the fp32 accumulation back with CAST_ROUND.
    if has_w and not has_h:
        return _cast_round_fp16(_fold_w_fp32(grad_output, pad_left, pad_right))

    large_both = (
        has_h and has_w and (height > _SMALL_HW_LIMIT or width > _SMALL_HW_LIMIT)
    )
    if large_both:
        out_height = height - pad_top - pad_bottom
        # outHeight==1 keeps H and W accumulation in fp32. Border columns use CAST_ROUND,
        # the copied body uses CAST_RINT.
        if height > _SMALL_HW_LIMIT and width > _SMALL_HW_LIMIT and out_height == 1:
            acc = _fold_w_fp32(
                _fold_h_fp32(grad_output, pad_top, pad_bottom), pad_left, pad_right
            )
            out = acc.to(torch.float16)
            if pad_left != 0:
                out[..., 0] = _cast_round_fp16(acc[..., 0])
            if pad_right != 0:
                out[..., -1] = _cast_round_fp16(acc[..., -1])
            return out
        # Other large kernels fold H in fp32, cast to fp16, then fold W in fp32 and cast again.
        mid = _fold_h_fp32(grad_output, pad_top, pad_bottom).to(torch.float16)
        return _fold_w_fp32(mid, pad_left, pad_right).to(torch.float16)

    # Mini shape folds H then W in fp32 and casts once. H-only only folds H.
    acc = (
        _fold_h_fp32(grad_output, pad_top, pad_bottom)
        if has_h
        else grad_output.to(torch.float32)
    )
    if has_w:
        acc = _fold_w_fp32(acc, pad_left, pad_right)
    return acc.to(torch.float16)


@register("ascend_function_replication_pad2d_backward")
class ReplicationPad3dBackward(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        gradOutput = input_data.kwargs["gradOutput"]
        input_self = input_data.kwargs["self"]
        padding = input_data.kwargs["padding"]
        if gradOutput.dtype == torch.float16:
            return _fp16_golden(gradOutput, padding)
        # ATK single_bm also feeds the fp16 case to the CPU benchmark after upcasting to fp32.
        if (
            gradOutput.dtype == torch.float32
            and _is_fp16_exact(gradOutput)
            and _is_fp16_exact(input_self)
        ):
            golden = _fp16_golden(gradOutput.to(torch.float16), padding)
            return golden.to(torch.float32)
        gradinput = torch.ops.aten.replication_pad2d_backward(
            gradOutput, input_self, padding
        )
        return gradinput
