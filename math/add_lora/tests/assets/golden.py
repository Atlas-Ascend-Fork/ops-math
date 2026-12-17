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
"""AddLora 算子测试规范（TTK TestSpec）。

aclnn = aclnnAddLora（torch 入/出）：
真值 t = x · weightA[indices, layerIdx]^T；delta = (t · weightB[indices, layerIdx]^T) * scale；
out[:, yOffset:yOffset+ySliceSize] = y[:, yOffset:yOffset+ySliceSize] + delta。
weightAOptional 为空时跳过第一个矩阵乘（t 取 x 的前 R 列）；indices 越界的行不更新。
"""

import torch

__spec__ = {"aclnnAddLora": "AclnnAddLoraTestSpec"}


class AclnnAddLoraTestSpec:
    tolerance = {
        "float16": {"standard": "mix_tolerance", "rtol": 1.953e-3, "atol": 1.953e-3}
    }

    @staticmethod
    def golden(
        y,
        x,
        weightB,
        indices,
        weightAOptional,
        layerIdx,
        scale,
        yOffset,
        ySliceSize,
        out,
        **kwargs,
    ):
        """参数跟随 aclnnAddLora：y/x/weightB 张量，indices 张量，weightAOptional 可空张量，
        layerIdx/scale/yOffset/ySliceSize 标量，out 张量。矩阵乘内部 fp32 累加。"""
        W, L, H2, R = weightB.shape
        xv = x.reshape(-1, x.shape[-1])
        idx = indices.reshape(-1).to(torch.int64)
        layer = int(layerIdx)
        valid = (idx >= 0) & (idx < W)
        safe = torch.where(valid, idx, torch.zeros_like(idx))
        if weightAOptional is not None:
            wa = weightAOptional.reshape(-1, R, weightAOptional.shape[-1]).to(x.dtype)
            z1 = torch.zeros(xv.shape[0], R, dtype=x.dtype)
            for g in range(W):
                mask = (safe == g) & valid
                if bool(mask.any()):
                    z1[mask] = xv[mask] @ wa[g * L + layer].t()
        else:
            z1 = xv[:, :R]
        wb = weightB.reshape(-1, H2, R).to(x.dtype)
        delta = torch.zeros(xv.shape[0], H2, dtype=x.dtype)
        for g in range(W):
            mask = (safe == g) & valid
            if bool(mask.any()):
                delta[mask] = (z1[mask] @ wb[g * L + layer].t()) * float(scale)
        result = y.clone()
        rv = result.reshape(-1, result.shape[-1])
        s = int(yOffset)
        rv[:, s : s + H2] = rv[:, s : s + H2] + delta
        return [result]
