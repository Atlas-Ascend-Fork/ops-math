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
import ctypes
from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat, AclTensor


@register("execute_rfft1d")
class rfft1DApi(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        x = input_data.kwargs["self"]
        n = input_data.kwargs["n"]
        dim = input_data.kwargs["dim"]
        norm_int = input_data.kwargs["norm"]
        if norm_int == 1:
            norm = "backward"
        elif norm_int == 2:
            norm = "forward"
        elif norm_int == 3:
            norm = "ortho"
        output = torch.fft.rfft(x, n, dim, norm)
        output = torch.stack([output.real, output.imag], dim=-1)
        return output


@register("execute_aclRfft1D")
class AclRfft1DApi(AclnnBaseApi):
    def __init__(self, task_result: TaskResult, backend):
        super().__init__(task_result, backend)
        self.input_args = None
        self.self_shape = None

    # 默认调用，可省略
    def init_by_input_data(self, input_data):
        input_args, output_packages = super().init_by_input_data(input_data)
        # 异常值，传入的第1个参数tensor设置为null
        if (
            self.task_result.case_config.expected_error_msg == "161001"
            and self.task_result.case_config.id == 0
        ):
            AclTensorPtr = ctypes.POINTER(AclTensor)  # tensor指针类型
            null_void_ptr = ctypes.c_void_p(None)  # 声明一个空指针
            null_tensor_ptr = ctypes.cast(
                null_void_ptr, AclTensorPtr
            )  # 把这个空指针类型转换为tensor指针类型
            input_args[0] = null_tensor_ptr  # 赋值给第1个参数
        if (
            self.task_result.case_config.expected_error_msg == "161001"
            and self.task_result.case_config.id == 1
        ):
            AclTensorPtr = ctypes.POINTER(AclTensor)  # tensor指针类型
            null_void_ptr = ctypes.c_void_p(None)  # 声明一个空指针
            null_tensor_ptr = ctypes.cast(
                null_void_ptr, AclTensorPtr
            )  # 把这个空指针类型转换为tensor指针类型
            input_args[-1] = null_tensor_ptr  # 赋值给第1个参数

        return input_args, output_packages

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
        return "aclnnStatus aclRfft1DGetWorkspaceSize(const aclTensor* self, int64_t n, int64_t dim, int64_t norm, aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)"


@register("execute_rfft1d_abnormal")
class rfft1DApiAbnormal(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        if self.task_result.case_config.id == 3111:
            return torch.ones((1), dtype=torch.uint16)
        elif self.task_result.case_config.id == 4111:
            return torch.ones((1), dtype=torch.int32)
        elif self.task_result.case_config.id == 6111:
            return torch.ones((1, 1, 1, 1, 1, 1, 1, 1, 1), dtype=torch.float64)
        else:
            return torch.ones((1, 2), dtype=torch.float32)
