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

__spec__ = {
    "confusion_transpose_d": "ConfusionTransposeKernelSpec",
    "ConfusionTransposeD": "ConfusionTransposeKernelSpec",
    "aclnnConfusionTranspose": "ConfusionTransposeAclnnSpec",
    "torch_npu.npu_confusion_transpose": "ConfusionTransposeTorchSpec",
}

__golden__ = {
    "kernel": {"confusion_transpose_d": "confusion_transpose_golden"},
    "aclnn": {"aclnnConfusionTranspose": "aclnn_confusion_transpose_golden"},
}


def confusion_transpose_golden(x, perm, shape, transpose_first, **kwargs):
    """Compute logical element order in NumPy without converting the input dtype."""
    if transpose_first:
        return x.transpose(tuple(perm)).reshape(tuple(shape))
    return x.reshape(tuple(shape)).transpose(tuple(perm))


def aclnn_confusion_transpose_golden(
    x, perm, shape, transpose_first, out=None, **kwargs
):
    if isinstance(x, np.ndarray):
        return confusion_transpose_golden(x, perm, shape, transpose_first)

    import torch

    # NumPy may have no native bfloat16 dtype. Move its bit patterns as int16.
    cpu = x.detach().cpu()
    array = (
        cpu.view(torch.int16).numpy() if cpu.dtype == torch.bfloat16 else cpu.numpy()
    )
    result = confusion_transpose_golden(array, perm, shape, transpose_first)
    return torch.from_numpy(result).view(x.dtype).to(x.device)


class ConfusionTransposeTorchReference:
    def __call__(self, x, perm, shape, transpose_first, out=None, **kwargs):
        if transpose_first:
            return [x.permute(tuple(perm)).reshape(tuple(shape))]
        return [x.reshape(tuple(shape)).permute(tuple(perm))]


class ConfusionTransposeKernelSpec:
    # Transpose and reshape preserve the representation of every element.
    tolerance = {
        dtype: {"standard": "binary_equal"}
        for dtype in (
            "float16",
            "float32",
            "bfloat16",
            "int8",
            "int16",
            "int32",
            "int64",
            "uint8",
            "uint16",
            "uint32",
            "uint64",
        )
    }
    third_party = {"torch": ConfusionTransposeTorchReference}

    @staticmethod
    def golden(x, perm, shape, transpose_first, **kwargs):
        return [confusion_transpose_golden(x, perm, shape, transpose_first)]


class ConfusionTransposeAclnnSpec(ConfusionTransposeKernelSpec):
    @staticmethod
    def golden(x, perm, shape, transpose_first, out=None, **kwargs):
        return [aclnn_confusion_transpose_golden(x, perm, shape, transpose_first, out)]


class ConfusionTransposeTorchSpec:
    tolerance = ConfusionTransposeKernelSpec.tolerance

    @staticmethod
    def golden(self, perm, shape, transpose_first, **kwargs):
        return [aclnn_confusion_transpose_golden(self, perm, shape, transpose_first)]
