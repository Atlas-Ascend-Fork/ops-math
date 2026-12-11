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
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat, TensorPtr
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.dataset.base_dataset import OpsDataset
from atk.configs.results_config import OutputData


@register("excute_aclnncomplex")
class aclnnComplexExecutor(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        real_input = input_data.kwargs["real"]
        imag_input = input_data.kwargs["imag"]
        if real_input.dtype == torch.int16:
            return real_input
        if real_input.dtype == torch.float16:
            output = torch.complex(real_input, imag_input)
            output = output.view(torch.float32)
        else:
            output = torch.complex(real_input, imag_input)
        return output


def get_output_data_from_tensor(t):
    data = OutputData()
    data.dtype = str(t.dtype)
    data.shape = list(t.shape)
    return data


@register("pyaclnn_aclnncomplex")
class AclnnComplexApi(AclnnBaseApi):
    def init_by_input_data(self, input_data):
        """
        作用：将InputDataset处理为input_args（convert_input_data）、构造output_packages（convert_output_data）
            input_args包含除了workspace和executor以外的aclnn参数，其中对象为封装的acl结构，其中输出的部分slice即为output_packages
        时机：调用标杆，并获取参考输出后
        """
        input_args, output_packages = super().init_by_input_data(input_data)
        if input_data.kwargs["real"].dtype == torch.float16:
            output_data = [
                get_output_data_from_tensor(
                    torch.empty(
                        torch.broadcast_shapes(
                            input_data.kwargs["real"].shape,
                            input_data.kwargs["imag"].shape,
                        ),
                        dtype=torch.complex32,
                    )
                ),
            ]
            output_packages = [
                self.backend.convert_output_data(data, i)[0]
                for i, data in enumerate(output_data)
            ]
            input_args = input_args[:2] + output_packages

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
        return "aclnnStatus aclnnComplexGetWorkspaceSize( \
                  const aclTensor*    real, \
                  const aclTensor*    imag, \
                  aclTensor*          out, \
                  uint64_t*           workspaceSize, \
                  aclOpExecutor**     executor)"

    def after_call(self, output_packages):
        """
        作用：将acl类型转成torch类型
        时机：调用pyaclnn后
        """
        outputs = super().after_call(
            output_packages
        )  # 调用父类方法把acl类型转成torch类型
        y = outputs[0]
        if y.dtype == torch.complex32:
            y = y.view(torch.float32)

        return (y,)


@register("excute_aclnnComplex_abnormal")
class ComplexApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super().__init__(task_result)
        OpsDataset.seed_everything()

    def init_by_input_data(self, input_data: InputDataset):
        """
        该接口可实现部门场景下api的初始化需要依赖于当前的输入数据，且不希望计入耗时，
        可以在此接口实现
        :param input_data:
        :return:
        """
        # 信息提取
        self.dtype = input_data.kwargs["real"].dtype

        # 设定路径
        self.func = torch.complex

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        # 异常值测试规避：不支持的数据类型
        return torch.ones((1), dtype=torch.complex64)


@register("pyaclnn_aclnnComplex_abnormal")
class PyaclnnPolar(AclnnBaseApi):
    def init_by_input_data(self, input_data):
        input_args, output_packages = super().init_by_input_data(input_data)
        case_id = self.task_result.case_config.id
        # 输入real是空指针，161001
        if case_id == 5:
            input_args[0] = TensorPtr()
        # 输入imag是空指针，161001
        elif case_id == 6:
            input_args[1] = TensorPtr()
        return input_args, output_packages

    def get_format(self, input_data, index=None, name=None):
        if self.task_result.case_config.id == 2:
            return AclFormat.ACL_FORMAT_FRACTAL_NZ
        return AclFormat.ACL_FORMAT_ND
