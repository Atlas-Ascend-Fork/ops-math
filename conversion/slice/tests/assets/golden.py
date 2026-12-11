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

__golden__ = {
    "kernel": {"slice": "slice_golden"},
    "aclnn": {"aclnnSlice": "aclnn_slice_golden"},
}


def slice_golden(x, offsets, size, **kwargs):
    """
    Kernel golden for slice.
    All the parameters follow @slice_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes,
             input_formats, output_formats, input_ori_formats, output_ori_formats,
             input_dtypes, output_dtypes.
    """
    begin = [int(v) for v in np.asarray(offsets).reshape(-1).tolist()]
    sz = [int(v) for v in np.asarray(size).reshape(-1).tolist()]
    slices = []
    for i, (b, s) in enumerate(zip(begin, sz)):
        dim = x.shape[i]
        if b < 0:
            b += dim
        slices.append(slice(b, None if s == -1 else b + s))
    return x[tuple(slices)]


def aclnn_slice_golden(self, dim, start, end, step, out=None, **kwargs):
    """
    Aclnn golden for aclnnSlice.
    Parameters follow @aclnnSliceGetWorkspaceSize without workspaceSize & executor.
    All the input Tensors are torch.Tensor.

    kwargs may contain: tensor_dtypes, tensor_formats, scalar_dtypes,
                        use_torch, short_soc_version, testcase_name.
    """
    dim = int(dim)
    start = int(start)
    end = int(end)
    step = int(step)
    ndim = self.dim()
    dim = dim + ndim if dim < 0 else dim
    n = self.size(dim) if ndim > 0 else 0
    if start < 0:
        start += n
    if start < 0:
        start = 0
    elif start >= n:
        start = n
    if end < 0:
        end += n
    if end < start:
        end = start
    elif end >= n:
        end = n
    idx = [slice(None)] * ndim
    if end <= start:
        idx[dim] = slice(0, 0)
    elif step >= end - start:
        idx[dim] = slice(start, start + 1)
    else:
        idx[dim] = slice(start, end, step)
    return [self[tuple(idx)]]
