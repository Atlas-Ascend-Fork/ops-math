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

"""BiasAdd 算子测试规范（TTK TestSpec）。

kernel/GEIR = bias_add（numpy 入/出）：真值用 numpy channel 广播加法实现。
    语义与内核一致——bias（1D，channel 维）广播加到 x 的 channel 维：
    x 为固定格式（NCHW/NCDHW/NHWC/NDHWC）时由 ``x.format`` 决定 channel 位置
    （NCHW/NCDHW 为 axis 1，NHWC/NDHWC 为末轴），``data_format`` 不参与；
    x 为 ND 时由 ``data_format`` 指定 channel 位置。
    内核先把 bias 广播到 channel 维再做 elementwise 加法（``Vec::Add<T>``），
    fp16/bf16 不抬中间精度，故 golden 直接用 numpy 加法。
e2e = tf.raw_ops.BiasAdd（tf.Tensor 入/出）：真值同为 TF。

计算公式：
    y = x + bias（bias 广播到 channel 维；固定格式看 x.format，ND 看 data_format）
"""

import numpy as np

__spec__ = {
    "bias_add": "BiasAddTestSpec",  # Kernel / GEIR
    "tf.raw_ops.BiasAdd": "TfBiasAddTestSpec",  # E2E
}


def _bias_add_tf(x, bias, data_format="NHWC"):
    """TensorFlow 实现偏置加（x/bias 为 tf.Tensor，同 dtype），返回 tf.Tensor。"""
    import tensorflow as tf

    return tf.raw_ops.BiasAdd(value=x, bias=bias, data_format=data_format)


def _as_tf_tensor(x):
    """numpy / tf.Tensor → tf.Tensor（保留感知 dtype）。"""
    import tensorflow as tf

    if isinstance(x, tf.Tensor):
        return x
    return tf.convert_to_tensor(x)


_FIXED_FORMAT_C_AXIS = {"NCHW": 1, "NCDHW": 1, "NHWC": -1, "NDHWC": -1}


def _fmt_name(value, default=None):
    """格式对象（字符串/枚举）归一化为大写名称。"""
    name = getattr(value, "name", value)
    if name is None:
        name = default
    return str(name).upper() if name is not None else ""


def _c_axis(x_format, data_format):
    """按 proto 语义解析 bias 的 C 轴：固定格式以 x.format 为准，ND 才用 data_format。"""
    fmt = _fmt_name(x_format, "ND")
    if fmt in _FIXED_FORMAT_C_AXIS:
        return _FIXED_FORMAT_C_AXIS[fmt]
    if fmt != "ND":
        raise ValueError("bias_add golden: unsupported input format %r" % (x_format,))
    data_fmt = _fmt_name(data_format, "NHWC")
    if data_fmt not in _FIXED_FORMAT_C_AXIS:
        raise ValueError("bias_add golden: unsupported data_format %r" % (data_format,))
    return _FIXED_FORMAT_C_AXIS[data_fmt]


def _bias_add_numpy(x, bias, data_format="NHWC", x_format="ND"):
    """numpy 入/出，按内核 InferBiasShape 语义做 channel 广播加法。

    bias（1D，长度为 C）广播到 x 的 channel 维；固定格式 x 的 channel 位置由
    ``x.format`` 决定（NCHW/NCDHW 为 axis 1，NHWC/NDHWC 为末轴），ND 时由
    ``data_format`` 决定。之后做标准 elementwise 加法（``Vec::Add``）。numpy
    直接按该 shape 广播相加，且 numpy 加法对 fp16/bf16 不抬中间精度、NaN 按
    IEEE 传播，与内核一致。
    """
    x_np = np.asarray(x)
    b_np = np.asarray(bias)
    axis = _c_axis(x_format, data_format)
    resolved_axis = axis if axis >= 0 else x_np.ndim + axis
    if resolved_axis < 0 or resolved_axis >= x_np.ndim:
        raise ValueError(
            "bias_add golden: input rank %d cannot use C axis %d (format=%r, data_format=%r)"
            % (x_np.ndim, axis, x_format, data_format)
        )
    bshape = [1] * x_np.ndim
    bshape[resolved_axis] = x_np.shape[resolved_axis]
    b_b = b_np.reshape(bshape)
    y = x_np + b_b
    return y.astype(x_np.dtype, copy=False)


class BiasAddTfRef:
    """TensorFlow 三方标杆（cross_check）：输入为 XPU server 端 tf.Tensor。

    参数按名绑定（x / bias 张量，data_format 属性，与 def.cpp 一致）。
    """

    def __call__(self, x, bias, data_format="NHWC", **kwargs):
        return [_bias_add_tf(x, bias, data_format)]


class BiasAddTestSpec:
    """kernel / GEIR 流程：numpy 入/出，用 TensorFlow 实现。"""

    @staticmethod
    def golden(x, bias, data_format="NHWC", **kwargs):
        """numpy 入/出，返回 [y]。

        入参为 numpy 数组（kernel 契约）；data_format 为算子属性，x 的格式由
        kwargs.input_formats 传入。固定格式下 C 轴按 x.format 解析，ND 才用
        data_format。按内核 channel 广播语义用 numpy 相加（fp16/bf16/fp32/int32/int64 无损）。
        """
        formats = kwargs.get("input_formats") or ()
        x_format = formats[0] if len(formats) > 0 else "ND"
        return [_bias_add_numpy(x, bias, data_format, x_format)]

    third_party = {"tf": BiasAddTfRef}


class TfBiasAddRef:
    """E2E 三方标杆：参数名对齐 tf.raw_ops.BiasAdd(value, bias, data_format)。"""

    def __call__(self, value, bias, data_format="NHWC", **kwargs):
        return [_bias_add_tf(value, bias, data_format)]


class TfBiasAddTestSpec:
    """E2E 流程：tf.raw_ops.BiasAdd（tf.Tensor 入/出）。"""

    @staticmethod
    def golden(value, bias, data_format="NHWC", **kwargs):
        """参数跟随 tf.raw_ops.BiasAdd：value / bias 张量，data_format 属性。"""
        x_t = _as_tf_tensor(value)
        b_t = _as_tf_tensor(bias)
        return [_bias_add_tf(x_t, b_t, data_format)]

    third_party = {"tf": TfBiasAddRef}
