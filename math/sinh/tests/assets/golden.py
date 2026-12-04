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
import torch

__spec__ = {
    "aclnnSinh": "SinhAclnnSpec",
    "aclnnInplaceSinh": "SinhAclnnInplaceSpec",
}


def aclnn_sinh_golden(self, out=None, **kwargs):
    """
    Aclnn golden for aclnnSinh.
    Parameters follow @aclnnSinhGetWorkspaceSize without workspaceSize & executor.
    All the input Tensors are torch.Tensor.
    """
    return [torch.sinh(self)]


def aclnn_sinh_inplace_golden(selfRef, **kwargs):
    """
    Aclnn golden for aclnnInplaceSinh.
    Parameters follow @aclnnInplaceSinhGetWorkspaceSize without workspaceSize & executor.
    The expected content of selfRef after the call is sinh(selfRef); computed on a
    copy so the input tensor used by later execution is not polluted.
    """
    return [selfRef.clone().sinh_()]


class SinhAclnnSpec:
    golden = staticmethod(aclnn_sinh_golden)
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L2"},
        "bfloat16": {"standard": "cross_check", "level": "L2"},
        "float32": {"standard": "cross_check", "level": "L2"},
    }


class SinhAclnnInplaceSpec:
    golden = staticmethod(aclnn_sinh_inplace_golden)
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L2"},
        "bfloat16": {"standard": "cross_check", "level": "L2"},
        "float32": {"standard": "cross_check", "level": "L2"},
    }
