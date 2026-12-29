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
"""CoalesceSparse 测试规范（Kernel / GEIR / ACLNN）。

算子语义：
  - unique_len：rank-1 张量，dim 0 长度 U 为合并后的组数（元素值不参与计算）；
  - unique_indices：rank-1，长度 n，第 i 项为原始条目 i 的输出组号 [0, U)；
  - indices：[n, m] 坐标，new_indices[group] 取该组条目的坐标；
  - values：[n, *tail] 元素值，new_values[group] 为同组 values 的累加和；
  - new_indices：[U, m]，dtype 与 indices 一致；
  - new_values：[U, *tail]，dtype 与 values 一致，调用前需置零。

浮点累加在 float64 中求和后按输入 dtype 单次舍入；third_party 为保持输入设备、
按原生 dtype 直接累加的 torch 小算子拼接实现。

new_values 为 SetAtomicAdd 累加目标，调用前必须为零：
  - ACLNN：由 npu_preprocess 将 newIndicesOut / newValuesOut 预置零；
  - Kernel：运行 TTK 时需加 --clear-atomic（TTK 输出缓冲默认预填充 1）；
  - GEIR：ttk geir 不支持 --clear-atomic；本 golden 约定 GE 图执行分配的输出缓冲
    初始为全零，若运行环境无法保证该初值，需在 GEIR 用例/图执行前显式置零输出。
"""

import numpy

__spec__ = {
    "coalesce_sparse": "CoalesceSparseTestSpec",
    "CoalesceSparse": "CoalesceSparseTestSpec",
    "aclnnCoalesceSparse": "AclnnCoalesceSparseTestSpec",
}

__golden__ = {
    "kernel": {"coalesce_sparse": "coalesce_sparse_golden"},
    "aclnn": {"aclnnCoalesceSparse": "aclnn_coalesce_sparse_golden"},
}

__input__ = {
    "kernel": {"coalesce_sparse": "coalesce_sparse_input"},
}

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "int32": {"standard": "binary_equal"},
    "int64": {"standard": "binary_equal"},
}


def _to_numpy_value(value):
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        return value.detach().cpu().contiguous().numpy()
    return numpy.asarray(value)


def _coalesce_sparse_numpy(unique_len, unique_indices, indices, values):
    ul = _to_numpy_value(unique_len)
    ui = _to_numpy_value(unique_indices)
    idx = _to_numpy_value(indices)
    val = _to_numpy_value(values)

    if ul.ndim < 1:
        raise ValueError("unique_len must be a rank-1 tensor with shape [U]")
    if ui.ndim != 1:
        raise ValueError(f"unique_indices must be rank-1, got shape {ui.shape}")
    if idx.ndim != 2:
        raise ValueError(f"indices must be rank-2 [n, m], got shape {idx.shape}")
    if val.ndim < 1:
        raise ValueError(
            f"values must be rank >= 1 with dim 0 == n, got shape {val.shape}"
        )
    if idx.dtype.kind not in ("i", "u"):
        raise TypeError(f"indices must have integer dtype, got {idx.dtype}")
    if not numpy.issubdtype(val.dtype, numpy.number):
        raise TypeError(f"values must have numeric dtype, got {val.dtype}")

    U = int(ul.shape[0])
    n = int(idx.shape[0])
    m = int(idx.shape[1])
    if int(ui.shape[0]) != n:
        raise ValueError(f"unique_indices length {ui.shape[0]} != indices dim 0 {n}")
    if int(val.shape[0]) != n:
        raise ValueError(f"values dim 0 {val.shape[0]} != indices dim 0 {n}")

    g = ui.astype(numpy.int64, copy=False).reshape(-1)
    if n > 0:
        if U <= 0:
            raise ValueError(
                "unique_len dim 0 must be > 0 when unique_indices is non-empty"
            )
        g_min = int(g.min())
        g_max = int(g.max())
        if g_min < 0 or g_max >= U:
            raise ValueError(
                f"unique_indices values must lie in [0, {U}), got range [{g_min}, {g_max}]"
            )

    new_indices = numpy.zeros((U, m), dtype=idx.dtype)
    if n > 0:
        # 同一组重复条目按原顺序后写覆盖前写；契约保证重复条目坐标相同
        uniq_g, first_rev = numpy.unique(g[::-1], return_index=True)
        last_pos = (n - 1) - first_rev
        new_indices[uniq_g] = idx[last_pos]

    if numpy.issubdtype(val.dtype, numpy.floating):
        acc_dtype = numpy.float64
    elif numpy.issubdtype(val.dtype, numpy.integer):
        acc_dtype = numpy.int64
    else:
        acc_dtype = val.dtype
    new_values = numpy.zeros(
        (U,) + tuple(int(d) for d in val.shape[1:]), dtype=acc_dtype
    )
    if n > 0:
        numpy.add.at(new_values, g, val.astype(acc_dtype, copy=False))
    if acc_dtype != val.dtype:
        new_values = new_values.astype(val.dtype)
    return new_indices, new_values


def _ensure_group_coverage_numpy(g, U):
    n = int(g.shape[0])
    if n < U:
        return g
    uniq_g, first_pos = numpy.unique(g, return_index=True)
    if uniq_g.size >= U:
        return g
    is_first = numpy.zeros(n, dtype=bool)
    is_first[first_pos] = True
    duplicate_positions = numpy.flatnonzero(~is_first)
    missing = numpy.setdiff1d(numpy.arange(U, dtype=numpy.int64), uniq_g)
    count = min(int(missing.size), int(duplicate_positions.size))
    if count == 0:
        return g
    updated = g.copy()
    updated[duplicate_positions[:count]] = missing[:count]
    return updated


def _ensure_group_coverage_torch(torch, g, U):
    n = int(g.numel())
    if n < U:
        return g
    sorted_g, order = torch.sort(g, stable=True)
    first_mask = torch.ones_like(sorted_g, dtype=torch.bool)
    first_mask[1:] = sorted_g[1:] != sorted_g[:-1]
    uniq_g = sorted_g[first_mask]
    if int(uniq_g.numel()) >= U:
        return g
    is_first = torch.zeros(n, dtype=torch.bool, device=g.device)
    is_first[order[first_mask]] = True
    duplicate_positions = torch.nonzero(~is_first, as_tuple=False).reshape(-1)
    present = torch.zeros(U, dtype=torch.bool, device=g.device)
    present[uniq_g] = True
    missing = torch.nonzero(~present, as_tuple=False).reshape(-1)
    count = min(int(missing.numel()), int(duplicate_positions.numel()))
    if count == 0:
        return g
    updated = g.clone()
    updated[duplicate_positions[:count]] = missing[:count]
    return updated


def _sanitize_numpy_inputs(unique_len, unique_indices, indices, values):
    if getattr(unique_len, "ndim", 0) < 1 or getattr(unique_indices, "ndim", 0) < 1:
        return unique_len, unique_indices, indices, values
    U = int(unique_len.shape[0])
    n = int(unique_indices.shape[0])
    if n == 0 or U <= 0:
        return unique_len, unique_indices, indices, values

    g = numpy.asarray(unique_indices).reshape(-1)
    if int(g.min()) < 0 or int(g.max()) >= U:
        g = numpy.mod(g.astype(numpy.int64, copy=False), U).astype(
            unique_indices.dtype, copy=False
        )
        unique_indices = g.reshape(unique_indices.shape)
    g = g.astype(numpy.int64, copy=False)

    covered = _ensure_group_coverage_numpy(g, U)
    if covered is not g:
        g = covered
        unique_indices = g.astype(unique_indices.dtype, copy=False).reshape(
            unique_indices.shape
        )

    if getattr(indices, "ndim", 0) == 2 and indices.shape[0] == n:
        uniq_g, first_pos, inverse = numpy.unique(
            g, return_index=True, return_inverse=True
        )
        if uniq_g.size != n:
            canonical = first_pos[inverse]
            if not numpy.array_equal(canonical, numpy.arange(n)):
                aligned = numpy.ascontiguousarray(indices[canonical])
                if not numpy.array_equal(aligned, indices):
                    indices = aligned
    return unique_len, unique_indices, indices, values


def _sanitize_torch_inputs(unique_len, unique_indices, indices, values):
    import torch

    if unique_len.dim() < 1 or unique_indices.dim() < 1:
        return unique_len, unique_indices, indices, values
    U = int(unique_len.shape[0])
    n = int(unique_indices.shape[0])
    if n == 0 or U <= 0:
        return unique_len, unique_indices, indices, values

    g = unique_indices.reshape(-1).to(torch.int64)
    if bool((g < 0).any().item()) or bool((g >= U).any().item()):
        g = torch.remainder(g, U)
        unique_indices = g.to(unique_indices.dtype).reshape(unique_indices.shape)

    covered = _ensure_group_coverage_torch(torch, g, U)
    if covered is not g:
        g = covered
        unique_indices = g.to(unique_indices.dtype).reshape(unique_indices.shape)

    if indices.dim() == 2 and indices.shape[0] == n and n > 1:
        sorted_g, order = torch.sort(g, stable=True)
        first_mask = torch.ones_like(sorted_g, dtype=torch.bool)
        first_mask[1:] = sorted_g[1:] != sorted_g[:-1]
        if not bool(first_mask.all().item()):
            uniq_g = sorted_g[first_mask]
            first_pos = order[first_mask]
            pos = torch.searchsorted(uniq_g, g)
            canonical = first_pos[pos]
            seq = torch.arange(n, dtype=canonical.dtype, device=canonical.device)
            if not torch.equal(canonical, seq):
                aligned = indices[canonical].contiguous()
                if not torch.equal(aligned, indices):
                    indices = aligned
    return unique_len, unique_indices, indices, values


def coalesce_sparse_input(
    unique_len, unique_indices, indices, values, *outputs, **kwargs
):
    """使随机生成的输入满足组号范围、组覆盖与重复条目坐标一致契约，合法输入原样保留。"""
    del outputs, kwargs
    if hasattr(unique_indices, "detach"):
        return _sanitize_torch_inputs(unique_len, unique_indices, indices, values)
    return _sanitize_numpy_inputs(unique_len, unique_indices, indices, values)


def coalesce_sparse_golden(unique_len, unique_indices, indices, values, **kwargs):
    del kwargs
    new_indices, new_values = _coalesce_sparse_numpy(
        unique_len, unique_indices, indices, values
    )
    return [new_indices, new_values]


def aclnn_coalesce_sparse_golden(
    uniqueLen,
    uniqueIndices,
    indices,
    values,
    newIndicesOut=None,
    newValuesOut=None,
    **kwargs,
):
    del newIndicesOut, newValuesOut, kwargs
    new_indices, new_values = _coalesce_sparse_numpy(
        uniqueLen, uniqueIndices, indices, values
    )
    if hasattr(indices, "detach") and hasattr(indices, "device"):
        import torch

        device = indices.device
        return [
            torch.from_numpy(new_indices).to(device=device),
            torch.from_numpy(new_values).to(device=device),
        ]
    return [new_indices, new_values]


def coalesce_sparse_npu_preprocess(
    uniqueLen,
    uniqueIndices,
    indices,
    values,
    newIndicesOut=None,
    newValuesOut=None,
    **kwargs,
):
    """new_values 累加前需置零，new_indices 未覆盖组保持零行。"""
    del uniqueLen, uniqueIndices, indices, values, kwargs
    for tensor in (newIndicesOut, newValuesOut):
        if tensor is None:
            continue
        if hasattr(tensor, "zero_"):
            tensor.zero_()
        else:
            tensor[...] = 0
    return None


def _pick_torch_inputs(args, kwargs):
    if len(args) == 4:
        return tuple(args)
    if args:
        raise TypeError(
            f"coalesce_sparse third_party expects 4 tensor inputs, got {len(args)} positional args"
        )

    def _pick(names):
        for name in names:
            if kwargs.get(name) is not None:
                return kwargs[name]
        raise ValueError(f"coalesce_sparse third_party missing input {names}")

    return (
        _pick(("unique_len", "uniqueLen")),
        _pick(("unique_indices", "uniqueIndices")),
        _pick(("indices",)),
        _pick(("values",)),
    )


def _coalesce_sparse_torch(unique_len, unique_indices, indices, values):
    import torch

    if unique_len.dim() < 1:
        raise ValueError("unique_len must be a rank-1 tensor with shape [U]")
    if unique_indices.dim() != 1:
        raise ValueError(
            f"unique_indices must be rank-1, got shape {tuple(unique_indices.shape)}"
        )
    if indices.dim() != 2:
        raise ValueError(
            f"indices must be rank-2 [n, m], got shape {tuple(indices.shape)}"
        )
    if values.dim() < 1:
        raise ValueError(
            f"values must be rank >= 1 with dim 0 == n, got shape {tuple(values.shape)}"
        )

    U = int(unique_len.shape[0])
    n = int(indices.shape[0])
    m = int(indices.shape[1])
    if int(unique_indices.shape[0]) != n:
        raise ValueError(
            f"unique_indices length {unique_indices.shape[0]} != indices dim 0 {n}"
        )
    if int(values.shape[0]) != n:
        raise ValueError(f"values dim 0 {values.shape[0]} != indices dim 0 {n}")

    new_indices = torch.zeros((U, m), dtype=indices.dtype, device=indices.device)
    if n > 0:
        g_idx = unique_indices.reshape(-1).to(device=indices.device, dtype=torch.int64)
        new_indices[g_idx] = indices

    tail = tuple(int(d) for d in values.shape[1:])
    if values.is_floating_point():
        compute_dtype = (
            torch.float32
            if values.dtype in (torch.float16, torch.bfloat16)
            else values.dtype
        )
    else:
        compute_dtype = torch.int64
    new_values = torch.zeros((U,) + tail, dtype=compute_dtype, device=values.device)
    if n > 0:
        g_val = unique_indices.reshape(-1).to(device=values.device, dtype=torch.int64)
        new_values.index_add_(0, g_val, values.to(compute_dtype))
    new_values = new_values.to(dtype=values.dtype)
    return new_indices, new_values


class _CoalesceSparseTorchImpl:
    """torch 三方标杆：按组 scatter 坐标 + index_add_ 累加 values，保留输入设备与原生 dtype。"""

    def __init__(self, *args, **kwargs):
        self._args = args
        self._kwargs = kwargs

    def __call__(self, *args, **kwargs):
        if not args and not kwargs:
            args, kwargs = self._args, self._kwargs
        unique_len, unique_indices, indices, values = _pick_torch_inputs(args, kwargs)
        return list(_coalesce_sparse_torch(unique_len, unique_indices, indices, values))


class CoalesceSparseTestSpec:
    golden = staticmethod(coalesce_sparse_golden)
    customize_inputs = staticmethod(coalesce_sparse_input)
    third_party = {"torch": _CoalesceSparseTorchImpl}
    tolerance = _TOLERANCE


class AclnnCoalesceSparseTestSpec:
    golden = staticmethod(aclnn_coalesce_sparse_golden)
    customize_inputs = staticmethod(coalesce_sparse_input)
    npu_preprocess = staticmethod(coalesce_sparse_npu_preprocess)
    third_party = {"torch": _CoalesceSparseTorchImpl}
    tolerance = _TOLERANCE
