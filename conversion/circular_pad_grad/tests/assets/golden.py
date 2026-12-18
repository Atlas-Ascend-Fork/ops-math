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

import numpy as np


__golden__ = {"kernel": {"circular_pad_grad": "circular_pad_grad_golden"}}

__spec__ = {
    "circular_pad_grad": "CircularPadGradTestSpec",
    "aclnnCircularPad2dBackward": "AclnnCircularPad2dBackwardSpec",
    "aclnnCircularPad3dBackward": "AclnnCircularPad3dBackwardSpec",
}

# aclnn 接口 padding 的元素个数：2d 为 [left, right, top, bottom]，3d 另含 [front, back]
ACLNN_PAD_NUM_2D = 4
ACLNN_PAD_NUM_3D = 6

# torch 的 circular 模式只支持 1~3 个尾随填充维，且输入维数只能是“填充维数 + 1”或“填充维数 + 2”
_TORCH_CIRCULAR_PAD_DIMS = (1, 2, 3)


def _numpy_bfloat16():
    try:
        from ml_dtypes import bfloat16
    except ModuleNotFoundError:
        try:
            import tensorflow

            bfloat16 = tensorflow.bfloat16.as_numpy_dtype
        except ModuleNotFoundError:
            raise RuntimeError(
                "ml-dtypes or tensorflow is needed to support bfloat16 dtype!!! "
                "Please install with `pip3 install ml-dtypes` or `pip3 install tensorflow`"
            )
    return bfloat16


def _numpy_to_torch_tensor(np_array):
    import torch

    if np_array is None:
        return None
    np_dtype = np_array.dtype.name
    if "bfloat16" in np_dtype:
        np_int16 = np_array.view(dtype=np.int16)
        t_int16 = torch.from_numpy(np_int16)
        return t_int16.view(torch.bfloat16)
    else:
        return torch.from_numpy(np_array)


def _torch_to_numpy_tensor(torch_tensor):
    if torch_tensor is None:
        return None
    import torch

    if not isinstance(torch_tensor, torch.Tensor):
        raise RuntimeError(f"Only support torch.Tensor. But got {type(torch_tensor)}")
    torch_dtype = torch_tensor.dtype
    if torch_dtype == torch.bfloat16:
        t_int16 = torch_tensor.view(torch.int16)
        np_int16 = t_int16.numpy()
        return np_int16.view(dtype=_numpy_bfloat16())
    else:
        return torch_tensor.numpy()


def _to_int_list(values):
    """把 torch.Tensor / numpy / 序列统一成 int 列表。"""
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return [int(v) for v in np.asarray(values).reshape(-1)]


def _cal_out_shape(in_shape, paddings):
    out_shape = []
    offset = len(in_shape) - len(paddings)
    for i in range(len(in_shape)):
        if i < len(in_shape) - len(paddings):
            out_shape.append(in_shape[i])
        else:
            out_shape.append(
                in_shape[i] - paddings[i - offset][0] - paddings[i - offset][1]
            )
    return out_shape


def _normalize_paddings(paddings):
    """paddings 统一为 [[front, back], ...]，第 0 对对应第一个填充维（与 _cal_out_shape 的约定一致）。"""
    values = _to_int_list(paddings)
    return [values[i : i + 2] for i in range(0, len(values), 2)]


def _numpy_circular_pad_grad(grad_output, self_shape, pads):
    """numpy 参考：先按负 padding 裁剪，正 padding 在裁剪后的窗口内回绕，与 CircularPad 正向一致。

    pads 为 [[front, back], ...]，不足的维数在前补 [0, 0]。float32 累加，返回 self_shape 形状。
    """
    dim = len(self_shape)
    pads = [[0, 0]] * (dim - len(pads)) + [list(p) for p in pads]
    grad_output = np.asarray(grad_output, dtype=np.float32)
    grad_input = np.zeros(self_shape, dtype=np.float32)
    crop = [max(-front, 0) for front, _ in pads]
    pos = [max(front, 0) for front, _ in pads]
    win = [self_shape[d] - crop[d] - max(-pads[d][1], 0) for d in range(dim)]
    # 裁剪后窗口为空：所有位置的梯度都为 0
    if any(w <= 0 for w in win):
        return grad_input
    for idx_out in np.ndindex(grad_output.shape):
        idx_in = tuple(crop[d] + (idx_out[d] - pos[d]) % win[d] for d in range(dim))
        grad_input[idx_in] += grad_output[idx_out]
    return grad_input


def _torch_circular_pad_grad(grad_output, self_shape, pads):
    """torch autograd 参考：以 self 形状构造输入，F.pad(circular) 后对 grad_output 反向。

    grad_output 为 torch.Tensor；torch 不支持的维数组合返回 None。
    """
    import torch

    pad_dim = len(pads)
    lead_dim = len(self_shape) - pad_dim
    if pad_dim not in _TORCH_CIRCULAR_PAD_DIMS or lead_dim < 0 or lead_dim > 2:
        return None
    # torch 至少要求 2 维输入，维数不足时在前面补 1
    expand = 0 if lead_dim >= 1 else 1
    pad = tuple(v for pair in reversed(pads) for v in pair)
    x = torch.zeros(
        (1,) * expand + tuple(self_shape),
        dtype=grad_output.dtype,
        device=grad_output.device,
        requires_grad=True,
    )
    out = torch.nn.functional.pad(x, pad, mode="circular")
    (
        grad_output.reshape((1,) * expand + tuple(grad_output.shape)) * out
    ).sum().backward()
    return x.grad.reshape(tuple(self_shape))


def _circular_pad_grad(grad_output, self_shape, pads):
    """输入输出均为 torch.Tensor：优先 torch，torch 不支持的维数组合回退 numpy 参考（两者语义一致）。"""
    import torch

    grad = _torch_circular_pad_grad(grad_output, self_shape, pads)
    if grad is None:
        grad = torch.from_numpy(
            _numpy_circular_pad_grad(
                grad_output.detach().cpu().numpy(), self_shape, pads
            )
        ).to(grad_output.device)
    return grad


def _circular_pad_grad_reference(grad_output, pads, out_dtype=None):
    """通用入口：grad_output 为 torch.Tensor 或 numpy.ndarray，返回类型和 dtype 与入参一致。"""
    import torch

    is_torch = isinstance(grad_output, torch.Tensor)
    go = (
        grad_output
        if is_torch
        else _numpy_to_torch_tensor(np.ascontiguousarray(grad_output))
    )
    origin_dtype = out_dtype if out_dtype is not None else go.dtype
    # 与算子一致：float16/bfloat16 的梯度用 float32 累加，最后转回原 dtype
    # (out_dtype 为低精度而输入已提升到 fp32 时，go.float() 恒等，仍为 fp32 累加)
    is_low_precision = origin_dtype in (torch.float16, torch.bfloat16)
    grad = _circular_pad_grad(
        go.float() if is_low_precision else go,
        _cal_out_shape(tuple(go.shape), pads),
        pads,
    )
    grad = grad.to(origin_dtype)
    return grad if is_torch else _torch_to_numpy_tensor(grad)


def circular_pad_grad_golden(x, paddings, **kwargs):
    """
    Kernel golden for circular_pad_grad.
    All the parameters follow @circular_pad_grad_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes,
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        input_dtypes, output_dtypes.
    """
    import torch

    grad_output = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x
    pads = _normalize_paddings(paddings)
    if len(pads) > grad_output.ndim:
        raise ValueError("paddings must not have more dim pairs than the input rank")
    y_shape = _cal_out_shape(grad_output.shape, pads)
    if any(size <= 0 for size in y_shape):
        raise ValueError("paddings must leave a positive size in every input dimension")
    return _circular_pad_grad_reference(grad_output, pads)


def _aclnn_inputs_valid(grad_output_shape, self_shape, padding, pad_num):
    """与接口约束一致：padding 长度为 pad_num；padding 各值不超过对应的 self 维度；
    gradOutput 的前导维与 self 一致、填充维等于 self 加 padding；
    负 padding 裁剪后维度大于 0；每侧正 padding 不超过裁剪后的维度大小。"""
    pad_dim = pad_num // 2
    rank = len(self_shape)
    if (
        len(padding) != pad_num
        or rank not in (pad_dim + 1, pad_dim + 2)
        or len(grad_output_shape) != rank
    ):
        return False
    # padding[0,1] 作用于 self 的最后一维，padding[2,3] 作用于倒数第二维，依此类推
    for j in range(pad_dim):
        front, back = padding[2 * j], padding[2 * j + 1]
        size = self_shape[rank - 1 - j]
        effective = size - max(-front, 0) - max(-back, 0)
        if front > size or back > size:
            return False
        if effective <= 0 or max(front, 0) > effective or max(back, 0) > effective:
            return False
        if grad_output_shape[rank - 1 - j] != size + front + back:
            return False
    return all(grad_output_shape[i] == self_shape[i] for i in range(rank - pad_dim))


def _aclnn_zero_fallback(grad_input):
    """非法输入（expected_error 用例）或空 tensor：算子报错或返回全零，golden 返回与输出
    容器同 shape/dtype 的零参考，由算子侧校验给出结论。"""
    import torch

    if isinstance(grad_input, torch.Tensor):
        return torch.zeros(grad_input.shape, dtype=grad_input.dtype)
    return np.zeros(grad_input.shape, dtype=grad_input.dtype)


def _declared_output_torch_dtype(grad_input):
    import torch

    if isinstance(grad_input, torch.Tensor):
        return grad_input.dtype
    if isinstance(grad_input, np.ndarray):
        name = grad_input.dtype.name
        if "bfloat16" in name:
            return torch.bfloat16
        if name == "float16":
            return torch.float16
        if name == "float32":
            return torch.float32
        if name == "float64":
            return torch.float64
    return None


def _aclnn_circular_pad_grad_golden(grad_output, self_t, padding, pad_num, grad_input):
    """ACLNN 反向 golden：以 self 形状构造 circular 正向的输入，torch autograd 取反向。

    padding 为扁平序列，[0,1] 作用于 self 最后一维、[2,3] 倒数第二维、[4,5] 倒数第三维。
    入参类型与返回类型一致：torch 原生 dtype 传 torch.Tensor（CPU host 侧），bfloat16 传 numpy 视图。
    输入合法时直接计算，golden 自身的错误正常抛出；只有空 tensor 或非法输入才返回全零。
    """
    padding = _to_int_list(padding)
    self_shape = tuple(int(s) for s in self_t.shape)
    grad_output_shape = tuple(int(s) for s in grad_output.shape)
    if (
        0 in self_shape
        or 0 in grad_output_shape
        or not _aclnn_inputs_valid(grad_output_shape, self_shape, padding, pad_num)
    ):
        return _aclnn_zero_fallback(grad_input)
    # aclnn 的 padding 末维在前，转成首个填充维在前
    pad_dim = pad_num // 2
    pads = [padding[2 * j : 2 * j + 2] for j in range(pad_dim - 1, -1, -1)]
    return _circular_pad_grad_reference(
        grad_output, pads, _declared_output_torch_dtype(grad_input)
    )


class CircularPadGradTorchImpl:
    """third_party torch 实现：F.pad(circular) + autograd 反向（本算子无同名第三方算子）。

    同时适配两种入参命名：kernel/geir 通路为 (x, paddings)，aclnn 通路为 (gradOutput, padding)。
    """

    def __init__(self, paddings=None, **kwargs):
        del kwargs
        self.paddings = paddings

    def __call__(self, x=None, paddings=None, gradOutput=None, padding=None, **kwargs):
        del kwargs
        if gradOutput is not None:
            # aclnn 通路：padding 为扁平 [left,right,top,bottom,...]（末维在前），转成首个填充维在前
            flat = _to_int_list(padding)
            pads = [flat[i : i + 2] for i in range(len(flat) - 2, -1, -2)]
            return [_circular_pad_grad_reference(gradOutput, pads)]
        # kernel/geir 通路：(x, paddings)，pair 序已与 _cal_out_shape 一致
        pads = _normalize_paddings(paddings if paddings is not None else self.paddings)
        return [_circular_pad_grad_reference(x, pads)]


class CircularPadGradTestSpec:
    def golden(x, paddings, **kwargs):
        return [circular_pad_grad_golden(x, paddings, **kwargs)]

    third_party = {"torch": CircularPadGradTorchImpl}

    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }


class AclnnCircularPad2dBackwardSpec:
    def golden(gradOutput, self, padding, gradInput, **kwargs):
        return [
            _aclnn_circular_pad_grad_golden(
                gradOutput, self, padding, ACLNN_PAD_NUM_2D, gradInput
            )
        ]

    third_party = {"torch": CircularPadGradTorchImpl}

    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }


class AclnnCircularPad3dBackwardSpec:
    def golden(gradOutput, self, padding, gradInput, **kwargs):
        return [
            _aclnn_circular_pad_grad_golden(
                gradOutput, self, padding, ACLNN_PAD_NUM_3D, gradInput
            )
        ]

    third_party = {"torch": CircularPadGradTorchImpl}

    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }
