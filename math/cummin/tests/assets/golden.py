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
import torch

__spec__ = {
    "cummin": "CumminKernelSpec",
    "Cummin": "CumminKernelSpec",
    "aclnnCummin": "CumminAclnnSpec",
    "torch.cummin": "CumminTorchE2ESpec",
    "torch.Tensor.cummin": "CumminTorchE2ESpec",
}

__golden__ = {
    "kernel": {"cummin": "cummin_golden"},
    "aclnn": {"aclnnCummin": "aclnn_cummin_golden"},
    "e2e": {
        "torch.cummin": "cummin_torch_e2e_golden",
        "torch.Tensor.cummin": "cummin_torch_e2e_golden",
    },
}

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
    "float64": {"standard": "cross_check", "level": "L1"},
    "bool": {"standard": "binary_equal"},
    "int8": {"standard": "binary_equal"},
    "uint8": {"standard": "binary_equal"},
    "int16": {"standard": "binary_equal"},
    "uint16": {"standard": "binary_equal"},
    "int32": {"standard": "binary_equal"},
    "uint32": {"standard": "binary_equal"},
    "int64": {"standard": "binary_equal"},
    "uint64": {"standard": "binary_equal"},
}

_TORCH_TO_NUMPY = {
    "float16": np.float16,
    "float32": np.float32,
    "float64": np.float64,
    "int8": np.int8,
    "uint8": np.uint8,
    "int16": np.int16,
    "int32": np.int32,
    "int64": np.int64,
    "bool": np.bool_,
}


def _bf16_dtype():
    from ml_dtypes import bfloat16

    return np.dtype(bfloat16)


def _as_numpy_dtype(dtype):
    if dtype is None:
        return None
    if isinstance(dtype, np.dtype):
        return dtype
    name = str(dtype).lower()
    if "bfloat" in name or name == "bf16":
        return _bf16_dtype()
    if name.startswith("torch."):
        name = name.split(".", 1)[1]
    try:
        return np.dtype(_TORCH_TO_NUMPY.get(name, name))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"unsupported dtype {dtype!r}") from exc


def _torch_dtype_to_numpy(dtype):
    return _as_numpy_dtype(str(dtype))


def _array_to_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "detach"):
        tensor = x.detach().cpu().contiguous()
        if tensor.dtype == torch.bfloat16:
            return tensor.view(torch.int16).numpy().view(_bf16_dtype())
        return tensor.numpy()
    return np.asarray(x)


def _as_torch(x):
    if isinstance(x, torch.Tensor):
        return x
    return _numpy_to_torch(_array_to_numpy(x))


def _numpy_to_torch(arr, torch_dtype=None):
    arr = np.asarray(arr)
    if arr.dtype.name == "bfloat16":
        flat = np.ascontiguousarray(arr.reshape(1) if arr.ndim == 0 else arr)
        tensor = (
            torch.from_numpy(flat.view(np.int16))
            .view(torch.bfloat16)
            .reshape(arr.shape)
        )
    else:
        contiguous = arr if arr.ndim == 0 else np.ascontiguousarray(arr)
        tensor = torch.from_numpy(contiguous)
    if torch_dtype is not None and tensor.dtype != torch_dtype:
        tensor = tensor.to(torch_dtype)
    return tensor


def _unwrap_dtype(dtype):
    while isinstance(dtype, (list, tuple)):
        if not dtype:
            return None
        dtype = dtype[0]
    return dtype


def _output_dtype(kwargs, index):
    output_dtypes = list(kwargs.get("output_dtypes") or ())
    if (
        len(output_dtypes) == 1
        and isinstance(output_dtypes[0], (list, tuple))
        and len(output_dtypes[0]) > 1
    ):
        output_dtypes = list(output_dtypes[0])
    if index < len(output_dtypes):
        return _as_numpy_dtype(_unwrap_dtype(output_dtypes[index]))
    return None


def _normalize_axis(axis, ndim):
    axis = int(np.asarray(axis).item()) if hasattr(axis, "item") else int(axis)
    if axis < 0:
        axis += ndim
    if axis < 0 or axis >= ndim:
        raise ValueError(f"axis {axis} is out of range for rank {ndim}")
    return axis


def _cummin_compute(x, axis, index_dtype):
    arr = np.asarray(x)
    scalar = arr.ndim == 0
    if scalar:
        axis = int(np.asarray(axis).item()) if hasattr(axis, "item") else int(axis)
        if axis not in (0, -1):
            raise ValueError(f"axis {axis} is out of range for rank 0")
        arr = arr.reshape(1)
        axis = 0
    axis = _normalize_axis(axis, arr.ndim)
    src_dtype = arr.dtype
    low_precision_float = src_dtype.name == "bfloat16" or (
        src_dtype.kind == "f" and src_dtype.itemsize < 4
    )
    compute = arr.astype(np.float32) if low_precision_float else arr
    values = np.minimum.accumulate(compute, axis=axis)
    if compute.dtype.kind == "f":
        is_min = (compute == values) | (np.isnan(compute) & np.isnan(values))
    else:
        is_min = compute == values
    grid_shape = [1] * compute.ndim
    grid_shape[axis] = compute.shape[axis]
    index_grid = np.arange(compute.shape[axis], dtype=np.int64).reshape(grid_shape)
    indices = np.maximum.accumulate(np.where(is_min, index_grid, 0), axis=axis)
    if low_precision_float:
        values = values.astype(src_dtype)
    if scalar:
        values = values.reshape(())
        indices = indices.reshape(())
    return values, indices.astype(index_dtype, copy=False)


class _CumminKernelThirdParty:
    def __init__(self, *, axis=-1, **kwargs):
        del kwargs
        self.axis = int(axis) if axis is not None else -1

    def __call__(self, x=None, *args, **kwargs):
        if x is None and args:
            x = args[0]
        dim = kwargs.get("axis", self.axis)
        values, indices = torch.cummin(_as_torch(x), dim=int(dim))
        output_dtypes = kwargs.get("output_dtypes") or ()
        index_dtype = (
            _unwrap_dtype(output_dtypes[1]) if len(output_dtypes) > 1 else None
        )
        target = (
            torch.int64
            if index_dtype is not None and "int64" in str(index_dtype).lower()
            else torch.int32
        )
        if indices.dtype != target:
            indices = indices.to(target)
        return [values, indices]


class _CumminAclnnThirdParty:
    def __init__(self, *, dim=-1, **kwargs):
        del kwargs
        self.dim = int(dim) if dim is not None else -1

    def __call__(self, *args, **kwargs):
        tensors = [value for value in args if isinstance(value, torch.Tensor)]
        tensor = tensors[0] if tensors else None
        if tensor is None:
            for key in ("self", "input"):
                if isinstance(kwargs.get(key), torch.Tensor):
                    tensor = kwargs[key]
                    break
        if tensor is None:
            raise TypeError("Cummin ACLNN third_party requires a tensor input")
        values_out = kwargs.get("valuesOut")
        if not isinstance(values_out, torch.Tensor) and len(tensors) > 1:
            values_out = tensors[1]
        indices_out = kwargs.get("indicesOut")
        if not isinstance(indices_out, torch.Tensor) and len(tensors) > 2:
            indices_out = tensors[2]
        dim = kwargs.get("dim", self.dim)
        values, indices = torch.cummin(tensor, dim=int(dim))
        if isinstance(values_out, torch.Tensor) and values.dtype != values_out.dtype:
            values = values.to(values_out.dtype)
        if isinstance(indices_out, torch.Tensor) and indices.dtype != indices_out.dtype:
            indices = indices.to(indices_out.dtype)
        return [values, indices]


class _CumminTorchThirdParty:
    def __init__(self, *, dim=0, **kwargs):
        del kwargs
        self.dim = int(dim) if dim is not None else 0

    def __call__(self, input=None, *args, **kwargs):
        if input is None:
            for value in args:
                if isinstance(value, torch.Tensor):
                    input = value
                    break
        if input is None:
            raise TypeError("Cummin torch third_party requires a tensor input")
        dim = kwargs.get("dim", self.dim)
        return list(torch.cummin(_as_torch(input), dim=int(dim)))


def cummin_golden(x, axis=-1, **kwargs):
    index_dtype = _output_dtype(kwargs, 1) or np.dtype(np.int32)
    values, indices = _cummin_compute(x, axis, index_dtype)
    return [values, indices]


def _aclnn_cummin_golden(self, dim=-1, valuesOut=None, indicesOut=None, **kwargs):
    del kwargs
    x = _array_to_numpy(self)
    if hasattr(indicesOut, "dtype"):
        index_dtype = _torch_dtype_to_numpy(indicesOut.dtype)
        index_torch_dtype = (
            indicesOut.dtype if isinstance(indicesOut, torch.Tensor) else None
        )
    else:
        index_dtype = np.dtype(np.int32)
        index_torch_dtype = torch.int32
    values, indices = _cummin_compute(x, dim, index_dtype)
    if hasattr(valuesOut, "dtype"):
        values_dtype = _torch_dtype_to_numpy(valuesOut.dtype)
        if values.dtype != values_dtype:
            values = values.astype(values_dtype)
        values_torch_dtype = (
            valuesOut.dtype if isinstance(valuesOut, torch.Tensor) else None
        )
    else:
        values_torch_dtype = None
    return [
        _numpy_to_torch(values, values_torch_dtype),
        _numpy_to_torch(indices, index_torch_dtype),
    ]


def cummin_torch_e2e_golden(input, dim=0, **kwargs):
    del kwargs
    x = _array_to_numpy(input)
    values, indices = _cummin_compute(x, dim, np.dtype(np.int64))
    return [_numpy_to_torch(values), _numpy_to_torch(indices, torch.int64)]


class CumminKernelSpec:
    golden = staticmethod(cummin_golden)
    third_party = {"torch": _CumminKernelThirdParty}
    tolerance = dict(_TOLERANCE)


class CumminAclnnSpec:
    golden = staticmethod(_aclnn_cummin_golden)
    third_party = {"torch": _CumminAclnnThirdParty}
    tolerance = dict(_TOLERANCE)


class CumminTorchE2ESpec:
    golden = staticmethod(cummin_torch_e2e_golden)
    third_party = {"torch": _CumminTorchThirdParty}
    tolerance = dict(_TOLERANCE)


def aclnn_cummin_golden(self, dim=-1, valuesOut=None, indicesOut=None, **kwargs):
    return _aclnn_cummin_golden(self, dim, valuesOut, indicesOut, **kwargs)
