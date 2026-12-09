#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# Golden reference for aclnnSnakeBeta: y[b,c,t] = x + inv_beta[c] * sin(alpha[c] * x)^2, computed in fp32
# (fp16 inputs upcast), then rounded to fp16 once. This is the "ideal" single-rounding reference.
#
# Note on inputs: `x` must be the tensor the device actually receives. When the harness keeps an fp32
# source and casts to fp16 before the call, evaluate this golden on the *casted* tensor
# (`x.to(torch.float16).float()`), otherwise the reference is computed from different data than the
# kernel sees and the comparison under-states the real error.
#
# Non-finite outputs: every element must be finite. A NaN comparison is false under any relational
# operator, so a naive `abs(got - golden) > tol` test would report a NaN output as a pass.

import torch


def snake_beta_golden(
    x: torch.Tensor, alpha: torch.Tensor, inv_beta: torch.Tensor
) -> torch.Tensor:
    assert x.dim() == 3, "x must be [B, C, T]"
    c = x.shape[1]
    assert alpha.numel() == c and inv_beta.numel() == c, (
        "alpha/inv_beta length must equal C"
    )
    xf = x.float()
    a = alpha.float().view(1, -1, 1)
    ib = inv_beta.float().view(1, -1, 1)
    y = xf + ib * torch.sin(a * xf).pow(2)
    return y.to(x.dtype)


# Mixed atol/rtol tolerance used for fp16 output (spacing near |y| <= ~50 is at most 0.03125).
def snake_beta_atol_rtol(dtype: torch.dtype):
    if dtype == torch.float16:
        return 6e-3, 2e-3
    if dtype == torch.bfloat16:
        return 6e-3, 2e-3
    return 1e-5, 1e-5


def snake_beta_mismatch_mask(
    got: torch.Tensor, golden: torch.Tensor, atol: float = None, rtol: float = None
) -> torch.Tensor:
    """Boolean mask of elements that must be reported as mismatches.

    Non-finite `got` (NaN, +Inf, -Inf) is always a mismatch, and a non-finite `golden` is too: the
    resulting NaN `err` would otherwise compare false and be silently accepted. Both checks are OR-ed
    ahead of the tolerance test for exactly that reason.
    """
    if atol is None or rtol is None:
        d_atol, d_rtol = snake_beta_atol_rtol(got.dtype)
        atol = d_atol if atol is None else atol
        rtol = d_rtol if rtol is None else rtol
    got_f = got.float()
    golden_f = golden.float()
    err = (got_f - golden_f).abs()
    finite = torch.isfinite(got_f) & torch.isfinite(golden_f)
    over_tol = err > (atol + rtol * golden_f.abs())
    # ~finite covers NaN and Inf on either side; over_tol is only meaningful where both are finite.
    return (~finite) | (finite & over_tol)
