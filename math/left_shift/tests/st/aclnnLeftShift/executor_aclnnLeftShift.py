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
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat, AclTensor


@register("executor_lshift_tensor")
class FunctionApi(BaseApi):
    # def __init__(self, task_result: TaskResult):
    #     super(FunctionApi, self).__init__(task_result)
    #     self.change_flag = None
    #     # 设置环境变量,影响性能采集
    #     os.environ['PYTORCH_NO_NPU_MEMORY_CACHING'] = '1'
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        if self.device == "cpu":
            _self = input_data.kwargs["self"]
            shiftBits = input_data.kwargs["shiftBits"]
            self_dtype = _self.dtype
            if self_dtype in [torch.uint16, torch.uint32, torch.uint64]:
                _self = _self.to(torch.int64)
                shiftBits = shiftBits.to(torch.int64)
            out = _self.__lshift__(shiftBits)
            if self_dtype in [torch.uint16, torch.uint32, torch.uint64]:
                out = out.to(self_dtype)
            out = out.contiguous()
        elif self.device == "npu":
            import torch_npu

            torch_npu.npu.set_compile_mode(jit_compile=False)
            out = (
                input_data.kwargs["self"]
                .npu()
                .__lshift__(input_data.kwargs["shiftBits"].npu())
            )
        else:
            raise ValueError(f"不支持的 device: {self.device}")
        return out


@register("pyaclnn_leftshift")
class AclnnLeftShiftApi(AclnnBaseApi):
    def init_by_input_data(self, input_data):
        """参数处理"""
        torch.npu.synchronize()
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
            input_args[1] = null_tensor_ptr  # 赋值给第1个参数
        if (
            self.task_result.case_config.expected_error_msg == "161001"
            and self.task_result.case_config.id == 2
        ):
            AclTensorPtr = ctypes.POINTER(AclTensor)  # tensor指针类型
            null_void_ptr = ctypes.c_void_p(None)  # 声明一个空指针
            null_tensor_ptr = ctypes.cast(
                null_void_ptr, AclTensorPtr
            )  # 把这个空指针类型转换为tensor指针类型
            input_args[-1] = null_tensor_ptr  # 赋值给第1个参数
        # else:
        #     output_packages[:] = [input_args[0]]  # 将输出列表设置为输入列表的第一个元素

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
            if (
                input_data.kwargs["format"] == "NZ"
                and self.task_result.case_config.id == 11
                and name == "self"
            ):
                return AclFormat.ACL_FORMAT_FRACTAL_NZ
            elif (
                input_data.kwargs["format"] == "NZ"
                and self.task_result.case_config.id == 12
                and name == "shiftBits"
            ):
                return AclFormat.ACL_FORMAT_FRACTAL_NZ
            elif input_data.kwargs["format"] == "NCL":
                return AclFormat.ACL_FORMAT_NCL

        return AclFormat.ACL_FORMAT_ND

    def get_cpp_func_signature_type(self):
        return "aclnnStatus aclnnLeftShiftGetWorkspaceSize(const aclTensor *self, const aclTensor *shiftBits, aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor)"


@register("executor_lshift_tensor_abnormal")
class AbnormalFunctionApi(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        if self.task_result.case_config.id == 5:
            return torch.ones((1), dtype=torch.float16)
        elif self.task_result.case_config.id == 10:
            return torch.ones((2), dtype=torch.int16)
        else:
            return torch.ones((1), dtype=torch.int16)
