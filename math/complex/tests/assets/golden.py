#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np

__golden__ = {"kernel": {"complex": "complex_golden"}}


def complex_golden(real, imag, **kwargs):
    """
    Kernel golden for complex.
    Computes out = complex(real, imag), broadcasting real against imag.
    The real and imaginary parts of out are interleaved per element.

    Args:
        real: real part tensor (numpy.ndarray)
            - float32: float32 type, output is complex64
            - float16: float16 type, output is complex32

        imag: imaginary part tensor (numpy.ndarray)
            - float32: float32 type, output is complex64
            - float16: float16 type, output is complex32

    kwargs may contain: input_dtypes, output_dtypes, short_soc_version, etc.
        input_dtypes is optional; when absent, the output type is derived from real.dtype.

    Returns:
        out (numpy.ndarray): complex tensor built from real and imag.
            - complex64: complex64 type, shape is broadcast(real.shape, imag.shape)
            - complex32: float16 type, shape is broadcast(real.shape, imag.shape) + (2,)
    """
    ori_dtype = kwargs.get("input_dtypes")
    if ori_dtype is None:
        ori_dtype = real.dtype

    out_shape = np.broadcast_shapes(real.shape, imag.shape)
    real_brc = np.broadcast_to(real, out_shape)
    imag_brc = np.broadcast_to(imag, out_shape)
    out = np.stack((real_brc, imag_brc), axis=-1)

    if ori_dtype and "float16" in str(ori_dtype).lower():
        return out.astype(np.float16, copy=False)
    return out.astype(np.float32, copy=False).view(np.complex64).reshape(out_shape)
