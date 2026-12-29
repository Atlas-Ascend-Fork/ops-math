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
"""aclnnLogAddExp / aclnnLogAddExp2 的 TTK TestSpec（ACLNN 流程，golden 在 CPU 用 torch 计算）。

接口语义（docs/aclnnLogAddExp.md / docs/aclnnLogAddExp2.md）：
  aclnnLogAddExp : out = log(e^x + e^y) = m + log(1 + e^{-|x-y|}),  m = max(x, y)
  aclnnLogAddExp2: out = log2(2^x + 2^y) = m + log2(1 + 2^{-|x-y|}), m = max(x, y)
算子实现先把 self/other 分别 Cast 成 out 的数据类型再计算（op_api/aclnn_logaddexp*.cpp），
golden 按同样顺序：先把输入舍入到 out dtype，再以 float32 计算_logaddexp，最后转回 out dtype。
"""

__spec__ = {
    "aclnnLogAddExp": "AclnnLogAddExpTestSpec",
    "aclnnLogAddExp2": "AclnnLogAddExp2TestSpec",
}

import torch

_TORCH_DTYPE = {
    "bool": torch.bool,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "uint8": torch.uint8,
    "uint16": torch.uint16,
    "uint32": torch.uint32,
    "uint64": torch.uint64,
}


def _flatten(value):
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _flatten(item)
    else:
        yield value


def _out_dtype(kwargs):
    dtypes = [d for d in _flatten(kwargs.get("tensor_dtypes") or []) if d]
    name = str(dtypes[-1]) if dtypes else "float32"
    return _TORCH_DTYPE[name]


def _compute(selfT, other, out_dtype, op):
    x = selfT.to(out_dtype).float()
    y = other.to(out_dtype).float()
    return op(x, y).to(out_dtype)


class AclnnLogAddExpTestSpec:
    tolerance = {
        "float16": {"standard": "stat_rel_err"},
        "float32": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
    }

    def golden(selfT, other, out=None, **kwargs):
        result = _compute(selfT, other, _out_dtype(kwargs), torch.logaddexp)
        if out is not None:
            out.copy_(result)
            return [out]
        return [result]


class AclnnLogAddExp2TestSpec:
    tolerance = {
        "float16": {"standard": "stat_rel_err"},
        "float32": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
    }

    def golden(selfT, other, out=None, **kwargs):
        result = _compute(selfT, other, _out_dtype(kwargs), torch.logaddexp2)
        if out is not None:
            out.copy_(result)
            return [out]
        return [result]
