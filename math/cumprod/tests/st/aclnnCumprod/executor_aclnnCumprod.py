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


@register("execute_cumprod")
class CumprodApi(BaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        """
        该接口可实现部门场景下api的初始化需要依赖于当前的输入数据，且不希望计入耗时，
        可以在此接口实现
        :param input_data:
        :return:
        """
        # input_data.kwargs["dtype"] = input_data.kwargs["input"].dtype
        pass

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        input_tensor = input_data.kwargs["input"]
        dim = input_data.kwargs["dim"]
        data_type = input_data.kwargs["dtype"]

        if self.device == "cpu":
            if dim < 0:
                dim += input_tensor.ndim
            return torch.cumprod(input_tensor, dim, dtype=data_type)
        if self.device == "npu":
            return torch.cumprod(input_tensor.npu(), dim, dtype=data_type)
        raise NotImplementedError(
            f"Unsupported Cumprod benchmark device: {self.device}"
        )


@register("execute_aclnnCumprod")
class AclnnCumprodApi(AclnnBaseApi):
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

    # def get_cpp_func_signature_type(self):
    #     return "aclnnStatus aclnnCumprodGetWorkspaceSize(const aclTensor* input, const aclScalar* dim, const aclDataType dtype, aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)"


@register("execute_cumprod_abnormal")
class CumprodApiAbnormal(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        if self.task_result.case_config.id == 3:
            return torch.ones((1, 2), dtype=torch.float32)
        else:
            return torch.ones((1), dtype=torch.float32)
