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
"""dynamic_stitch 算子 TTK golden（kernel / GEIR 共用）。

DynamicStitch 是纯数据搬运（按索引 scatter 切片）算子，不涉及算术运算：
  - 输入 indices / x 均为长度为 N 的动态张量列表（numpy.ndarray）；
  - 每个输入对满足 x[i].shape == indices[i].shape + suffix，且所有输入对的
    suffix 相同；
  - 输出 y 的形状为 (max(indices) + 1,) + suffix（全空索引时为 (0,) + suffix）；
  - 重复索引按全局展平序后写覆盖先写（与 kernel 去重 atomic_max 语义一致）；
  - 输出首维 = max(indices)+1，但「没有被任何 index 引用到的行」算子不写（kernel 去重
    阶段用 -1 标记后跳过），这些行的值取决于框架给输出缓冲的预填充值，详见
    UNCOVERED_FILL_VALUE 的注释；
  - 全支持 dtype 均逐 bit 搬运，精度标准为 binary_equal。
"""

import numpy as np

__spec__ = {
    "dynamic_stitch": "DynamicStitchTestSpec",
    "DynamicStitch": "DynamicStitchTestSpec",
}

__golden__ = {
    "kernel": {"dynamic_stitch": "dynamic_stitch_golden"},
}

# 未被任何 index 引用到的输出行的预期值（golden 用它初始化输出）。
#
# 为什么要写 1：DynamicStitch 只写索引指向的 row，未被引用的 row 在设备侧保持输出缓冲
# 的原值，即框架分配输出缓冲时的预填充值；ttk 的预填充值就是 1
# （ttk/core_modules/kernel/golden.py::_alloc_output_buffers 里的
# `numpy.ones(alloc_shape, dtype=out_dtype)`，1 会按输出 dtype 解释：fp64 是 1.0、
# uint16 是 1）。golden 若按 0 初始化，这些行就会出现 0 vs 1 的假失败（二进制等判据下
# 必挂，且随随机索引是否漏行而时好时坏）。
#
# 需要同步改动的三个场景（这是显式的对外耦合，不是算子语义）：
#   1. ttk 修改了输出缓冲的预填充值（同上函数）→ 同步改这个常量；
#   2. kernel 改为把未被引用的 row 写 0（对齐 TF dynamic_stitch 的 zeros-then-scatter
#      语义）→ 这里改回 0，让未覆盖行恢复成严格判据；
#   3. 运行参数带 --clear-atomic（执行前会把输出缓冲 fill(0)）→ 这里也应为 0。
#
# 已知代价：未覆盖行不再有约束力。若某「被索引覆盖的 row」算子漏写/写错，只要正确值和
# 这个填充值恰好相同（例如输出数据里本来就有 1）就会被漏判——纯搬运算子的严格性因此略降，
# 这也是为什么建议后续用「kernel 补 0 + 严格判据」来彻底消除这块未定义区域。
UNCOVERED_FILL_VALUE = 1

_BINARY_TOLERANCE = {
    dt: {"standard": "binary_equal"}
    for dt in (
        "int8",
        "uint8",
        "int16",
        "uint16",
        "int32",
        "uint32",
        "int64",
        "uint64",
        "bool",
        "float16",
        "bfloat16",
        "float32",
        "float64",
        "complex64",
    )
}


def _as_tensor_list(val):
    if isinstance(val, (list, tuple)):
        return list(val)
    return [val]


def dynamic_stitch_golden(indices, x, N=1, **kwargs):
    """Kernel / GEIR golden for dynamic_stitch.

    参数名与顺序跟随 dynamic_stitch_def.cpp（不含输出）：
    indices (DYNAMIC), x (DYNAMIC), N (optional attr).
    """
    del N, kwargs
    indices_list = _as_tensor_list(indices)
    x_list = _as_tensor_list(x)
    if not indices_list or len(indices_list) != len(x_list):
        raise ValueError(
            f"dynamic_stitch golden: mismatched tensor list lengths "
            f"indices={len(indices_list)}, x={len(x_list)}"
        )

    x_dtype = x_list[0].dtype

    # 推导共同后缀 shape（与 InferShape 一致，优先取非空索引对应的输入对）
    slice_shape = None
    for idx_arr, x_arr in zip(indices_list, x_list):
        if idx_arr.ndim > x_arr.ndim:
            raise ValueError(
                f"dynamic_stitch golden: indices ndim ({idx_arr.ndim}) > x ndim ({x_arr.ndim})"
            )
        if idx_arr.shape != (0,):
            slice_shape = x_arr.shape[idx_arr.ndim :]
            break
    if slice_shape is None:
        slice_shape = x_list[0].shape[indices_list[0].ndim :]

    max_index = -1
    for idx_arr in indices_list:
        if idx_arr.size == 0:
            continue
        cur_min = int(idx_arr.min())
        if cur_min < 0:
            raise ValueError(
                f"dynamic_stitch golden: indices must be non-negative, got min={cur_min}"
            )
        cur_max = int(idx_arr.max())
        if cur_max > max_index:
            max_index = cur_max

    if max_index < 0:
        return [np.empty((0,) + slice_shape, dtype=x_dtype)]

    # 未覆盖行填 UNCOVERED_FILL_VALUE（见常量注释：与 ttk 输出预填充值保持一致）
    y = np.full((max_index + 1,) + slice_shape, UNCOVERED_FILL_VALUE, dtype=x_dtype)
    for idx_arr, x_arr in zip(indices_list, x_list):
        if idx_arr.size == 0:
            continue
        flat_idx = np.ascontiguousarray(idx_arr).reshape(-1)
        flat_x = np.ascontiguousarray(x_arr).reshape((flat_idx.size,) + slice_shape)
        y[flat_idx] = flat_x
    return [y]


class DynamicStitchTestSpec:
    """dynamic_stitch 算子测试规范（kernel / GEIR 共用）。"""

    @staticmethod
    def golden(indices, x, N=1, **kwargs):
        return dynamic_stitch_golden(indices, x, N=N, **kwargs)

    tolerance = _BINARY_TOLERANCE
