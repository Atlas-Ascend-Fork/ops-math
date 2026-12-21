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

"""SquaredDifference 算子测试规范（TTK TestSpec）。

kernel/GEIR = squared_difference（numpy 入/出）：真值用 numpy 广播 + 各 dtype 语义实现。
    浮点半精度档（fp16/bf16）与内核一致先抬 float32 中间精度（对应内核
    ``SquaredDifferenceCast`` 的 float32 提升 + 回转）；其余 dtype（fp32/int32/
    int64）直接按原生精度差平方。
e2e = tf.raw_ops.SquaredDifference（tf.Tensor 入/出）：真值同为 TF。

计算公式：
    y = (x1 - x2) ** 2
"""

import numpy as np

__spec__ = {
    "squared_difference": "SquaredDifferenceTestSpec",  # Kernel / GEIR
    "SquaredDifference": "SquaredDifferenceTestSpec",  # Kernel / GEIR（Harness CSV op_name）
    "tf.raw_ops.SquaredDifference": "TfSquaredDifferenceTestSpec",  # E2E
    "tf.math.squared_difference": "TfSquaredDifferenceTestSpec",  # E2E（TF Python API 别名）
}


def _squared_difference_tf(x1, x2):
    """TensorFlow 实现差平方（x1/x2 为 tf.Tensor，同 dtype），返回 tf.Tensor。"""
    import tensorflow as tf

    return tf.raw_ops.SquaredDifference(x=x1, y=x2)


def _promote_to_float32(t):
    """fp16/bf16 抬 float32（对齐内核 float32 中间精度），其余原样返回。"""
    import tensorflow as tf

    if t.dtype in (tf.float16, tf.bfloat16):
        return tf.cast(t, tf.float32)
    return t


def _as_tf_tensor(x):
    """numpy / tf.Tensor → tf.Tensor（保留感知 dtype）。"""
    import tensorflow as tf

    if isinstance(x, tf.Tensor):
        return x
    return tf.convert_to_tensor(x)


def _squared_difference_numpy(x1, x2):
    """numpy 入/出，按内核各 dtype 语义逐元素差平方（``y = (x1 - x2) ** 2``）。

    用 numpy 广播实现，规避 TF SquaredDifference / 二元算子对高维广播的
    ``not supported yet`` 限制，并与内核各 dtype 语义对齐：

    - float16/bf16：抬 float32 计算后按 nearest-even 回转（``SquaredDifferenceCast``）。
    - float32（及 Promote 抬档的 float64）：直接 IEEE 差平方（``SquaredDifference<float>``）。
    - int32/int64：原生整型差平方（``SquaredDifference<T>``，溢出与硬件一致回绕）。
    """
    a = np.asarray(x1)
    b = np.asarray(x2)
    src = a.dtype
    name = src.name

    if name in ("float16", "bfloat16"):
        af = a.astype(np.float32)
        bf = b.astype(np.float32)
        d = af - bf
        return (d * d).astype(src, copy=False)

    if name in ("float32", "float64"):
        d = a - b
        return (d * d).astype(src, copy=False)

    if name in ("int32", "int64"):
        with np.errstate(over="ignore", invalid="ignore"):
            d = a - b
            return (d * d).astype(src, copy=False)

    raise TypeError(f"unsupported dtype for squared_difference golden: {name}")


class SquaredDifferenceTfRef:
    """TensorFlow 三方标杆（cross_check）：输入为 XPU server 端 tf.Tensor。

    参数按名绑定（x1 / x2 张量，与 def.cpp 一致）。
    """

    def __call__(self, x1, x2, **kwargs):
        return [_squared_difference_tf(x1, x2)]


class SquaredDifferenceTestSpec:
    """kernel / GEIR 流程：numpy 入/出，用 TensorFlow 实现。"""

    @staticmethod
    def golden(x1, x2, **kwargs):
        """numpy 入/出，返回 [y]。

        入参为 numpy 数组（kernel 契约），按内核各 dtype 语义（fp16/bf16 抬
        float32）用 numpy 广播计算。
        """
        return [_squared_difference_numpy(x1, x2)]

    third_party = {"tf": SquaredDifferenceTfRef}


class TfSquaredDifferenceRef:
    """E2E 三方标杆：参数名对齐 tf.raw_ops.SquaredDifference(x, y)。"""

    def __call__(self, x, y, **kwargs):
        return [_squared_difference_tf(x, y)]


class TfSquaredDifferenceTestSpec:
    """E2E 流程：tf.raw_ops.SquaredDifference（tf.Tensor 入/出）。"""

    @staticmethod
    def golden(x, y, **kwargs):
        """参数跟随 tf.raw_ops.SquaredDifference：x / y 张量。

        fp16/bf16 抬 float32 后再回转，对齐内核 float32 中间精度；
        其余 dtype 直走 SquaredDifference。
        """
        import tensorflow as tf

        x_t = _as_tf_tensor(x)
        y_t = _as_tf_tensor(y)
        tf_src = x_t.dtype
        x_t = _promote_to_float32(x_t)
        y_t = _promote_to_float32(y_t)
        out = _squared_difference_tf(x_t, y_t)
        if out.dtype != tf_src:
            out = tf.cast(out, tf_src)
        return [out]

    third_party = {"tf": TfSquaredDifferenceRef}
