#!/usr/bin/env python3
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
    "kernel": {"cumprod": "cumprod_golden"},
    "aclnn": {
        "aclnnCumprod": "aclnn_cumprod_golden",
        "aclnnInplaceCumprod": "aclnn_inplace_cumprod_golden",
    },
}


def cumprod_golden(x, axis, *, exclusive=False, reverse=False, **kwargs):
    """Kernel and GEIR reference with native-dtype prefix products."""
    dim = int(np.asarray(axis).item())
    shape = x.shape
    if x.ndim == 0:
        if dim not in (0, -1):
            raise ValueError(f"Invalid axis {dim} for a scalar")
        x = x.reshape(1)
    if reverse:
        x = np.flip(x, axis=dim)
    result = np.multiply.accumulate(x, axis=dim, dtype=x.dtype)
    if exclusive and result.size:
        result = np.roll(result, 1, axis=dim)
        first = [slice(None)] * result.ndim
        first[dim] = 0
        result[tuple(first)] = 1
    if reverse:
        result = np.flip(result, axis=dim)
    return result.reshape(shape)


def _aclnn_cumprod(x, dim, dtype):
    import torch

    if dtype is None or dtype == -1:  # ACL_DT_UNDEFINED
        result_dtype = x.dtype
    else:
        result_dtype = {
            0: torch.float32,
            1: torch.float16,
            2: torch.int8,
            3: torch.int32,
            4: torch.uint8,
            6: torch.int16,
            7: torch.uint16,
            8: torch.uint32,
            9: torch.int64,
            10: torch.uint64,
            11: torch.float64,
            27: torch.bfloat16,
        }[dtype]
    x = x.to(result_dtype)
    acc_dtype = (
        torch.float32
        if result_dtype in (torch.float16, torch.bfloat16)
        else result_dtype
    )
    try:
        return torch.cumprod(x, dim=int(dim), dtype=acc_dtype).to(result_dtype)
    except RuntimeError:
        x_np = x.numpy()
        return torch.from_numpy(
            np.multiply.accumulate(x_np, axis=int(dim), dtype=x_np.dtype)
        )


def aclnn_cumprod_golden(input, dim=0, dtype=None, out=None, **kwargs):
    """Cast to the requested dtype before scanning."""
    return _aclnn_cumprod(input, dim, dtype)


def aclnn_inplace_cumprod_golden(input, dim=0, **kwargs):
    """Return the expected result without mutating the test input."""
    return _aclnn_cumprod(input, dim, None)
