#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import torch
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat


@register("execute_aclnnBitwiseXorTensor")
class BitwiseXorTensorApi(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        _self = input_data.kwargs["self"]
        other = input_data.kwargs["other"]
        if _self.dtype in [torch.uint16, torch.uint32, torch.uint64]:
            _self = _self.to(torch.int64)
        if other.dtype in [torch.uint16, torch.uint32, torch.uint64]:
            other = other.to(torch.int64)

        return torch.bitwise_xor(_self, other)


@register("pyaclnn_bitwise_xor_tensor")
class PyAclnnBitwiseXorTensorApi(AclnnBaseApi):
    def get_format(self, input_data: InputDataset, index=None, name=None):
        """
        :param input_data: 参数列表
        :param index: 参数位置
        :param name: 参数名字
        :return:
        format at this index or name
        """
        if input_data.kwargs.get("format"):
            if input_data.kwargs["format"] == "NZ":
                return AclFormat.ACL_FORMAT_FRACTAL_NZ
            if input_data.kwargs["format"] == "NCL":
                return AclFormat.ACL_FORMAT_NCL

        return AclFormat.ACL_FORMAT_ND

    def get_cpp_func_signature_type(self):
        return "aclnnStatus aclnnBitwiseXorTensorGetWorkspaceSize(const aclTensor *self, const aclTensor *other, aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor)"


@register("execute_aclnnBitwiseXorTensor_abnormal")
class BitwiseXorTensorApiAbnormal(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        return torch.tensor([0], dtype=torch.int16)
