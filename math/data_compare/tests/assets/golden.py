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

__golden__ = {"kernel": {"data_compare": "data_compare_golden"}}


def _mismatch(x, y, atol, rtol):
    if not x.is_floating_point():
        # Truncate FP32 attributes without narrowing them to the input bit width.
        atol, rtol = (
            min(float(np.trunc(np.float32(v))), 2.0**63) for v in (atol, rtol)
        )
        if x.dtype == torch.int32:
            # INT32 subtraction wraps before conversion, including at INT_MIN.
            return (x - y).float().abs() > atol + rtol * y.float().abs()
        x, y = x.half(), y.half()
        atol, rtol = (torch.tensor(v, dtype=torch.float16) for v in (atol, rtol))
    elif x.dtype == torch.float16:
        # Round FP32 attributes to FP16 before the separate multiply and add.
        atol, rtol = (x.new_tensor(float(np.float32(v))) for v in (atol, rtol))
    else:
        x, y = x.float(), y.float()
    return (x - y).abs() > atol + rtol * y.abs()


def data_compare_golden(x1, x2, *, atol: float = 1e-5, rtol: float = 1e-3, **kwargs):
    """
    Count elements exceeding the threshold using the input-specific arithmetic.

    All the input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes,
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        input_dtypes, output_dtypes.
    """
    if x1.size == 0:
        return np.array(0.0, dtype=np.float32)

    if "bfloat16" in x1.dtype.name:
        t1 = torch.from_numpy(x1.view(np.int16)).view(torch.bfloat16).float()
    else:
        t1 = torch.from_numpy(np.asarray(x1))

    if "bfloat16" in x2.dtype.name:
        t2 = torch.from_numpy(x2.view(np.int16)).view(torch.bfloat16).float()
    else:
        t2 = torch.from_numpy(np.asarray(x2))

    mismatch = _mismatch(t1, t2, atol, rtol)
    return torch.count_nonzero(mismatch).float().numpy()
