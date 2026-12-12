# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import torch
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat


@register("execute_fmodtensor")
class FmodTensorApi(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        _self = input_data.kwargs["self"]
        other = input_data.kwargs["other"]

        return torch.fmod(_self, other)


@register("execute_aclnnFmodTensor")
class AclnnFmodTensorApi(AclnnBaseApi):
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

    def init_by_input_data(self, input_data: InputDataset):
        _self = input_data.kwargs["self"]
        other = input_data.kwargs["other"]
        if _self.dtype == torch.float32:
            input_data.kwargs["self"] = _self.cpu().to(torch.float64).npu()
        if other.dtype == torch.float32:
            input_data.kwargs["other"] = other.cpu().to(torch.float64).npu()
        input_args = []  # 算子的入参列表
        output_packages = []  # 算子的出参数据包列表
        # === 处理输入参数 ===
        # 将输入数据转换为aclnn所需的c++格式
        for i, arg in enumerate(input_data.args):
            data = self.backend.convert_input_data(arg, index=i)
            input_args.extend(data)

        for name, kwarg in input_data.kwargs.items():
            data = self.backend.convert_input_data(kwarg, name=name)
            input_args.extend(data)

        # === 处理标杆输出 ===
        # 收集算子输出，并储存根据输出中的shape和dtype信息生成的AclTensorStruct数据结构
        # 输出数据结构说明：
        for index, output_data in enumerate(self.task_result.output_info_list):
            output = self.backend.convert_output_data(output_data, index)
            output_packages.extend(output)  # 保存完整AclTensorStruct结构
        # 将算子输出tensor追加到输入参数
        input_args.extend(output_packages)
        return input_args, output_packages

    def get_cpp_func_signature_type(self):
        return "aclnnStatus aclnnFmodTensorGetWorkspaceSize(const aclTensor *self, const aclTensor *other, aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor)"


@register("execute_fmodtensor_abnormal")
class FmodTensorApiAbnormal(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        if self.task_result.case_config.id == 4:
            return torch.ones((1), dtype=torch.uint16)
        elif self.task_result.case_config.id == 6:
            return torch.ones((1, 1), dtype=torch.float32)
        else:
            return torch.ones((1), dtype=torch.float32)
