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
import ctypes
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclTensor
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat


@register("execute_torchGer_normal")
class executeAclnnGer(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        try:
            output = torch.outer(input_data.kwargs["self"], input_data.kwargs["vec2"])
        except Exception:
            output = torch.tensor(1)
        return output


@register("execute_torchGer_normal_npu")
class aclnnAbsNPUExecutor(AclnnBaseApi):
    # def init_by_input_data(self, input_data: InputDataset):
    #     torch.npu.synchronize()
    #     input_args, output_packages = super().init_by_input_data(input_data)
    #     return input_args, output_packages

    def init_by_input_data(self, input_data: InputDataset):
        input_args, output_packages = super().init_by_input_data(input_data)
        # 异常值处理，输入空 tensor
        if (
            self.task_result.case_config.expected_error_msg == "161001"
            and self.task_result.case_config.id == 0
        ):
            print("None")
            AclTensorPtr = ctypes.POINTER(AclTensor)  # tensor指针类型
            null_void_ptr = ctypes.c_void_p(None)  # 声明一个空指针
            null_tensor_ptr = ctypes.cast(
                null_void_ptr, AclTensorPtr
            )  # 把这个空指针类型转换为tensor指针类型
            input_args[0] = null_tensor_ptr  # 赋值给第1个参数
        return input_args, output_packages

    def after_call(self, output_packages):
        (output,) = super().after_call(output_packages)
        if 2147483649 in output.shape:
            output = torch.zeros_like(output)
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
