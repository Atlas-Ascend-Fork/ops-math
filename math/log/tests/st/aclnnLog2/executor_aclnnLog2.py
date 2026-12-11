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

import torch
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import (
    AclTensorStruct,
    TensorPtr,
    AclFormat,
)


@register("pyaclnn_log2_abnormal_self_null_pointer")
class AclnnAminAbnormalApi(AclnnBaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        input_args, output_packages = super().init_by_input_data(input_data)
        input_args[0] = TensorPtr()
        return input_args, output_packages


@register("execute_aclnn_log2")
class FunctionLog2Api(BaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        if 2147483649 in input_data.kwargs["input"].shape:
            return

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        if 2147483649 in input_data.kwargs["input"].shape:
            out = torch.log2(torch.zeros([1]).to(input_data.kwargs["input"].dtype))
            return torch.zeros(input_data.kwargs["input"].shape).to(out.dtype)

        input_self = input_data.kwargs["input"]

        output = torch.log2(input_self)

        return output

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
        return "aclnnStatus aclnnLog2GetWorkspaceSize(const aclTensor* self, const aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)"


@register("pyaclnn_log2_special")
class Log2FunctionApi(AclnnBaseApi):
    def after_call(self, output_packages: AclTensorStruct):
        output = super().after_call(output_packages)
        if 2147483649 in output[0].shape:
            return torch.zeros(output[0].shape)
        return output
