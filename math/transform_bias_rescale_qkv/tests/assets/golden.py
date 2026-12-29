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

import numpy as np

__spec__ = {
    "transform_bias_rescale_qkv": "TransformBiasRescaleQkvSpec",
    "aclnnTransformBiasRescaleQkv": "AclnnTransformBiasRescaleQkvSpec",
    "torch._transform_bias_rescale_qkv": "TorchTransformBiasRescaleQkvSpec",
}

__golden__ = {
    "kernel": {"transform_bias_rescale_qkv": "transform_bias_rescale_qkv_golden"},
    "aclnn": {
        "aclnnTransformBiasRescaleQkv": "aclnn_transform_bias_rescale_qkv_golden"
    },
}


def _head_dim(qkv, bias, heads):
    if len(qkv.shape) != 3 or tuple(bias.shape) != (qkv.shape[-1],):
        raise ValueError("Expected qkv [B, T, 3*H*D] and qkv_bias [3*H*D]")
    if heads <= 0 or qkv.shape[-1] <= 0 or qkv.shape[-1] % (3 * heads):
        raise ValueError("qkv width must be a positive multiple of 3 * num_heads")
    return qkv.shape[-1] // (3 * heads)


def transform_bias_rescale_qkv_golden(qkv, qkv_bias, num_heads, **kwargs):
    dim = _head_dim(qkv, qkv_bias, num_heads)
    batch, tokens, _ = qkv.shape
    # Keep the bias sum in FP32 until after scaling Q.
    values = np.add(qkv, qkv_bias, dtype=np.float32)
    q, k, v = values.reshape(batch, tokens, 3, num_heads, dim).transpose(2, 0, 3, 1, 4)
    q *= np.float32(1) / np.sqrt(np.float32(dim))
    return tuple(np.ascontiguousarray(x, dtype=qkv.dtype) for x in (q, k, v))


def torch_golden(qkv, qkv_bias, num_heads, **kwargs):
    dim = _head_dim(qkv, qkv_bias, num_heads)
    batch, tokens, _ = qkv.shape
    values = qkv.float() + qkv_bias.float()
    q, k, v = values.reshape(batch, tokens, 3, num_heads, dim).permute(2, 0, 3, 1, 4)
    return tuple(x.to(qkv.dtype).contiguous() for x in (q * (dim**-0.5), k, v))


def aclnn_transform_bias_rescale_qkv_golden(qkv, qkvBias, numHeads, *outputs, **kwargs):
    return torch_golden(qkv, qkvBias, numHeads)


class TorchReference:
    def __call__(self, qkv, qkv_bias, num_heads, *args, **kwargs):
        import torch

        return torch._transform_bias_rescale_qkv(qkv, qkv_bias, num_heads)


class AclnnTorchReference(TorchReference):
    def __call__(self, qkv, qkvBias, numHeads, *args, **kwargs):
        return super().__call__(qkv, qkvBias, numHeads)


class TransformBiasRescaleQkvSpec:
    golden = staticmethod(transform_bias_rescale_qkv_golden)
    third_party = {"torch": TorchReference}
    tolerance = {
        dtype: {"standard": "stat_rel_err"}
        for dtype in ("float16", "bfloat16", "float32")
    }


class AclnnTransformBiasRescaleQkvSpec(TransformBiasRescaleQkvSpec):
    golden = staticmethod(aclnn_transform_bias_rescale_qkv_golden)
    third_party = {"torch": AclnnTorchReference}


class TorchTransformBiasRescaleQkvSpec(TransformBiasRescaleQkvSpec):
    golden = staticmethod(torch_golden)
