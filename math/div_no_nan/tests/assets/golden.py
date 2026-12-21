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

"""DivNoNan 算子测试规范（TTK TestSpec）。

kernel/GEIR = div_no_nan（numpy 入/出）：真值用 numpy 广播 + 各 dtype 语义实现。
    浮点档（fp16/bf16）与算子内核一致先抬 float32 中间精度（对应内核
    ``DivNoNanFloatCast`` 的 float32 提升 + nearest-even 回转）；float32 直接 IEEE 除法。
    整型档（int8/uint8/int32）按内核中间精度（int8→int16、uint8→uint16）做向零
    截断整除，并对分母为 0 的位置置 0，复刻安全除法语义。
e2e = tf.raw_ops.DivNoNan（tf.Tensor 入/出）：真值同为 TF。

计算公式：
    y = x1 / x2   （x2 != 0）
    y = 0         （x2 == 0）
"""

import numpy as np

__spec__ = {
    "div_no_nan": "DivNoNanTestSpec",  # Kernel / GEIR
    "DivNoNan": "DivNoNanTestSpec",
    "tf.raw_ops.DivNoNan": "TfDivNoNanTestSpec",  # E2E
}


def _div_no_nan_tf(x1, x2):
    """TensorFlow 实现安全除法（x1/x2 为 tf.Tensor，同 dtype）。

    浮点走 ``tf.raw_ops.DivNoNan``；整型用 ``tf.raw_ops.Div``（向零截断整除）
    + 分母为 0 置 0 复刻语义。返回同 dtype 的 tf.Tensor。
    """
    import tensorflow as tf

    if x1.dtype.is_floating:
        return tf.raw_ops.DivNoNan(x=x1, y=x2)
    zero = tf.zeros_like(x1)
    # 整型除法避零（TF 整型 Div 会在分母为 0 时直接抛错，此处先替换分母再掩码）
    safe_x2 = tf.where(tf.equal(x2, zero), tf.ones_like(x1), x2)
    div = tf.raw_ops.Div(x=x1, y=safe_x2)
    return tf.where(tf.equal(x2, zero), zero, div)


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


def _div_no_nan_numpy(x1, x2):
    """numpy 入/出，按内核各 dtype 语义逐元素安全除法（``y = x1/x2, x2!=0 否则 0``）。

    用 numpy 广播 + 显式 dtype 路径实现，规避 TF BroadcastTo / 二元算子对高维
    广播的 ``not supported yet`` 限制，并与内核各 dtype 语义对齐：

    - float16/bf16：抬 float32 做除法，再按 nearest-even 回转（``DivNoNanFloatCast``）。
    - float32：直接 IEEE 除法，``x2==0`` 处取 0（``DivNoNan<float>``）。
    - int8：int16 中间精度做向零截断整除后裁剪到 int8 范围（内核 int16→half→
      RINT→int8 对越界结果饱和到 [-128,127]）。
    - uint8：uint16 中间精度向零截断整除（``DivNoNanU8Cast``）。
    - int32：向零截断整除（``DivNoNan<int32>``），``x2==0`` 处取 0。
    """
    a = np.asarray(x1)
    b = np.asarray(x2)
    src = a.dtype
    name = src.name

    if name in ("float16", "bfloat16"):
        af = a.astype(np.float32)
        bf = b.astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            r = np.where(bf != 0, af / bf, 0.0)
        return r.astype(src, copy=False)

    if name in ("float32", "float64"):
        # float64 对应 golden Promote 把 float32 抬一档；同样按 IEEE 除法 + 零掩码
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            r = np.where(b != 0, a / b, 0.0)
        return r.astype(src, copy=False)

    if name in ("int8", "uint8", "int32"):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            r = np.trunc(a.astype(np.float64) / b.astype(np.float64))
            r = np.where(b != 0, r, 0.0)
        if name == "int8":
            r = np.clip(r, -128, 127)
        elif name == "uint8":
            r = np.clip(r, 0, 255)
        else:
            r = np.clip(r, -2147483648, 2147483647)
        return r.astype(src, copy=False)

    raise TypeError(f"unsupported dtype for div_no_nan golden: {name}")


class DivNoNanTfRef:
    """TensorFlow 三方标杆（cross_check）：输入为 XPU server 端 tf.Tensor。

    参数按名绑定（x1 / x2 张量，与 def.cpp 一致）。
    """

    def __call__(self, x1, x2, **kwargs):
        return [_div_no_nan_tf(x1, x2)]


class DivNoNanTestSpec:
    """kernel / GEIR 流程：numpy 入/出，用 TensorFlow 实现。"""

    @staticmethod
    def golden(x1, x2, **kwargs):
        """numpy 入/出，返回 [y]。

        入参为 numpy 数组（kernel 契约），按内核各 dtype 语义（int8/uint8 中间
        精度、fp16/bf16 抬 float32）用 numpy 广播计算。
        """
        return [_div_no_nan_numpy(x1, x2)]

    # 三方标杆：TF 原生语义（tf.raw_ops.DivNoNan / 整型截断整除复刻）
    third_party = {"tf": DivNoNanTfRef}


class TfDivNoNanRef:
    """E2E 三方标杆：参数名对齐 tf.raw_ops.DivNoNan(x, y)。"""

    def __call__(self, x, y, **kwargs):
        return [_div_no_nan_tf(x, y)]


class TfDivNoNanTestSpec:
    """E2E 流程：tf.raw_ops.DivNoNan（tf.Tensor 入/出）。"""

    @staticmethod
    def golden(x, y, **kwargs):
        """参数跟随 tf.raw_ops.DivNoNan：x / y 张量。

        fp16/bf16 抬 float32 后再回转，对齐内核 float32 中间精度；
        float32 直走 DivNoNan。
        """
        import tensorflow as tf

        x_t = _as_tf_tensor(x)
        y_t = _as_tf_tensor(y)
        tf_src = x_t.dtype
        x_t = _promote_to_float32(x_t)
        y_t = _promote_to_float32(y_t)
        out = _div_no_nan_tf(x_t, y_t)
        if out.dtype != tf_src:
            out = tf.cast(out, tf_src)
        return [out]

    third_party = {"tf": TfDivNoNanRef}
