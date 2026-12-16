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

"""ClipByValue 算子测试规范（TTK TestSpec）。

kernel/GEIR = clip_by_value（numpy 入/出）：真值用 numpy 广播 + minimum/maximum 实现。
    语义与内核一致——先对上限取 min、再对下限取 max（``max(min(x, max), min)``），
    边界 min>max 时取 min；minimum/maximum 按 IEEE 754 传播 NaN，与硬件 Min/Max 一致。
    Min/Max 仅比较与选择、不产生计算舍入，因此 fp16/bf16 不抬中间精度。
    x / clip_value_min / clip_value_max 三个张量按广播语义逐元素裁剪。
e2e = tf.raw_ops.ClipByValue（tf.Tensor 入/出）：真值同为 TF。

计算公式：
    y = min(x, clip_value_max)
    y = max(y, clip_value_min)
"""

import numpy as np

__spec__ = {
    "clip_by_value": "ClipByValueTestSpec",  # Kernel / GEIR
    "tf.raw_ops.ClipByValue": "TfClipByValueTestSpec",  # E2E
}


def _clip_by_value_tf(x, clip_value_min, clip_value_max):
    """TensorFlow 实现裁剪（x/lo/hi 为 tf.Tensor，同 dtype），返回 tf.Tensor。

    TF 的 ClipByValue 仅接受标量或与 x 同 shape 的上下界，不支持广播；内核
    走广播（InferShape4Broadcast），故先按 numpy 广播规则把上下界广播到 x
    的 shape 再调用。
    """
    import tensorflow as tf

    x_shape = tf.shape(x)
    lo = tf.broadcast_to(clip_value_min, x_shape)
    hi = tf.broadcast_to(clip_value_max, x_shape)
    return tf.raw_ops.ClipByValue(t=x, clip_value_min=lo, clip_value_max=hi)


def _as_tf_tensor(x):
    """numpy / tf.Tensor → tf.Tensor（保留感知 dtype）。"""
    import tensorflow as tf

    if isinstance(x, tf.Tensor):
        return x
    return tf.convert_to_tensor(x)


def _clip_by_value_numpy(x, clip_value_min, clip_value_max):
    """numpy 入/出，按内核语义逐元素裁剪。

    内核顺序：``y = min(x, clip_value_max)``；``y = max(y, clip_value_min)``。
    用 numpy 广播 + minimum/maximum 实现：numpy 广播完整支持任意 shape（规避
    TF BroadcastTo / 二元算子对高维广播的 ``not supported yet`` 限制），且
    numpy minimum/maximum 与硬件 Min/Max 一致地传播 NaN（IEEE 754 语义），
    边界 min>max 时结果取 min，与内核一致。fp16/bf16 不抬中间精度。
    """
    x_np = np.asarray(x)
    lo = np.asarray(clip_value_min)
    hi = np.asarray(clip_value_max)
    y = np.minimum(x_np, hi)
    y = np.maximum(y, lo)
    return y.astype(x_np.dtype, copy=False)


class ClipByValueTfRef:
    """TensorFlow 三方标杆（cross_check）：输入为 XPU server 端 tf.Tensor。

    参数按名绑定（x / clip_value_min / clip_value_max 张量，与 def.cpp 一致）。
    """

    def __call__(self, x, clip_value_min, clip_value_max, **kwargs):
        return [_clip_by_value_tf(x, clip_value_min, clip_value_max)]


class ClipByValueTestSpec:
    """kernel / GEIR 流程：numpy 入/出，用 TensorFlow 实现。"""

    @staticmethod
    def golden(x, clip_value_min, clip_value_max, **kwargs):
        """numpy 入/出，返回 [y]。

        入参为 numpy 数组（kernel 契约），按内核 min/max 语义与 numpy 广播计算
        （bf16/fp16/fp32/int32/int64 均无损，NaN 传播与硬件一致）。
        """
        return [_clip_by_value_numpy(x, clip_value_min, clip_value_max)]

    third_party = {"tf": ClipByValueTfRef}


class TfClipByValueRef:
    """E2E 三方标杆：参数名对齐 tf.raw_ops.ClipByValue(t, clip_value_min, clip_value_max)。"""

    def __call__(self, t, clip_value_min, clip_value_max, **kwargs):
        return [_clip_by_value_tf(t, clip_value_min, clip_value_max)]


class TfClipByValueTestSpec:
    """E2E 流程：tf.raw_ops.ClipByValue（tf.Tensor 入/出）。"""

    @staticmethod
    def golden(t, clip_value_min, clip_value_max, **kwargs):
        """参数跟随 tf.raw_ops.ClipByValue：t / clip_value_min / clip_value_max。"""
        x = _as_tf_tensor(t)
        lo = _as_tf_tensor(clip_value_min)
        hi = _as_tf_tensor(clip_value_max)
        return [_clip_by_value_tf(x, lo, hi)]

    third_party = {"tf": TfClipByValueRef}
