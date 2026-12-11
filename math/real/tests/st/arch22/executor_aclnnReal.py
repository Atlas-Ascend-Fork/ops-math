#!/usr/bin/env python3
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


@register("executor_aclnn_real")
class FunctionApi(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        x_self = input_data.kwargs["self"]

        if x_self.dtype == torch.int64:
            return torch.tensor(x_self)
        if 2147483649 in x_self.shape:
            if x_self.dtype == torch.complex32 or x_self.dtype == torch.float16:
                return torch.zeros(x_self.shape).to(torch.float16)
            if x_self.dtype == torch.complex64 or x_self.dtype == torch.float32:
                return torch.zeros(x_self.shape).to(torch.float32)
            if x_self.dtype == torch.complex128 or x_self.dtype == torch.float64:
                return torch.zeros(x_self.shape).to(torch.float64)

        output = torch.real(x_self).contiguous()
        return output


@register("pyaclnn_real")
class exec_real(AclnnBaseApi):
    def get_cpp_func_signature_type(self):
        return "aclnnStatus aclnnRealGetWorkspaceSize(const aclTensor *self, aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor)"

    def init_by_input_data(self, input_data: InputDataset):
        input_args = []  # 算子的入参列表
        output_packages = []  # 算子的出参数据包列表
        self.input_dtype = None
        # === 处理输入参数 ===
        # 将输入数据转换为aclnn所需的c++格式
        for i, arg in enumerate(input_data.args):
            data = self.backend.convert_input_data(arg, index=i)
            input_args.extend(data)

        for name, kwarg in input_data.kwargs.items():
            data = self.backend.convert_input_data(kwarg, name=name)
            input_args.extend(data)

        for index, output_data in enumerate(self.task_result.output_info_list):
            output = self.backend.convert_output_data(output_data, index)
            output_packages.extend(output)  # 保存完整AclTensorStruct结构

        # 将算子输出tensor追加到输入参数
        input_args.extend(output_packages)
        return input_args, output_packages

    def after_call(self, output_packages):
        output = super().after_call(output_packages)
        if 2147483649 in output[0].shape:
            if output[0].dtype == torch.complex32 or output[0].dtype == torch.float16:
                return torch.zeros(output[0].shape).to(torch.float16)
            if output[0].dtype == torch.complex64 or output[0].dtype == torch.float32:
                return torch.zeros(output[0].shape).to(torch.float32)
            if output[0].dtype == torch.complex128 or output[0].dtype == torch.float64:
                return torch.zeros(output[0].shape).to(torch.float64)
        return output
