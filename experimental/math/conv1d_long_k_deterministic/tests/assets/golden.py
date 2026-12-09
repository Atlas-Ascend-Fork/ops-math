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

# Golden reference for aclnnConv1dLongKDeterministic: acc[T, C_out] = sum_tap xWindow @ w[tap], fp32.
# The reduction is computed in fp32 (upcast fp16 inputs) so the golden is the ideal fp32 accumulator,
# matching the operator contract. Determinism (fixed tap order) does not change the golden's value.

import torch


def conv1d_longk_deterministic_golden(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, pad: int = 0
) -> torch.Tensor:
    assert x.dim() == 2 and weight.dim() == 2, "x/weight must be 2-D"
    t, c_in = x.shape
    w_rows, c_out = weight.shape
    assert w_rows % c_in == 0, "weight rows must be a multiple of C_in"
    taps = w_rows // c_in
    # Pad symmetrically; add (taps - 1) extra rows on the right so the tap-window
    # slice xp[tap : tap + t] exists for every tap even when pad is 0 (rows beyond
    # the window multiply into nothing because acc only sums the first t rows).
    xp = torch.nn.functional.pad(x.float(), (0, 0, pad, pad + taps - 1))
    acc = torch.zeros((t, c_out), dtype=torch.float32, device=x.device)
    for tap in range(taps):
        acc += xp[tap : tap + t] @ weight[tap * c_in : (tap + 1) * c_in].float()
    # bias is fp32 and the composed epilogue adds it; here we return the raw accumulator only,
    # so the golden intentionally excludes bias (the op's output is the raw fp32 accumulator).
    return acc
