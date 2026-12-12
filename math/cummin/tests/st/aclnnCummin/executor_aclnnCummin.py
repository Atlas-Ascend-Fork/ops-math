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
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.dataset.base_dataset import OpsDataset
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat


@register("execute_cummin")
class CumminApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(CumminApi, self).__init__(task_result)
        OpsDataset.seed_everything()
        self.change_flag = None

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        self_dtype = input_data.kwargs["self"].dtype
        if self.device == "cpu":
            # cpu不支持Half，需要将fp16转成fp32
            if self_dtype == torch.float16:
                input_data.kwargs["self"] = input_data.kwargs["self"].to(
                    dtype=torch.float32
                )
                output = eval(self.api_name)(
                    input_data.kwargs["self"], input_data.kwargs["dim"]
                )
                return output[0].to(dtype=torch.float16), output[1]  # 将结果转回fp16
            else:
                output = eval(self.api_name)(
                    input_data.kwargs["self"], input_data.kwargs["dim"]
                )
                return output[0], output[1]
        elif self.device == "npu":
            output = eval(self.api_name)(
                input_data.kwargs["self"].npu(), input_data.kwargs["dim"]
            )
            return output[0], output[1]


@register("execute_aclnnCummin")
class AclnnCumminApi(AclnnBaseApi):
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
        return "aclnnStatus aclnnCumminGetWorkspaceSize(const aclTensor* self, int64_t dim, aclTensor* valuesOut, aclTensor* indicesOut, uint64_t* workspaceSize, aclOpExecutor** executor)"


@register("execute_cummin_abnormal")
class CumminApiAbnormal(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        # self、valuesOut、indicesOut的数据类型不在支持的范围内。
        if self.task_result.case_config.id == 0:
            return torch.ones((1), dtype=torch.bfloat16), torch.ones(
                (1), dtype=torch.int64
            )
        elif self.task_result.case_config.id == 1:
            return torch.ones((1), dtype=torch.uint16), torch.ones(
                (1), dtype=torch.int64
            )
        elif self.task_result.case_config.id == 2:
            return torch.ones((1), dtype=torch.bfloat16), torch.ones(
                (1), dtype=torch.float32
            )
        # self、valuesOut、indicesOut的shape不在支持的范围内。
        elif self.task_result.case_config.id == 3:
            return torch.ones((1), dtype=torch.bfloat16), torch.ones(
                (1), dtype=torch.int64
            )
        elif self.task_result.case_config.id == 4:
            return torch.ones(
                (1, 1, 1, 1, 1, 1, 1, 1, 1), dtype=torch.bfloat16
            ), torch.ones((1), dtype=torch.int64)
        elif self.task_result.case_config.id == 5:
            return torch.ones((1), dtype=torch.bfloat16), torch.ones(
                (1, 1, 1, 1, 1, 1, 1, 1, 1), dtype=torch.int64
            )
        elif self.task_result.case_config.id == 6:
            return torch.ones((1), dtype=torch.bfloat16), torch.ones(
                (1), dtype=torch.int64
            )
        elif self.task_result.case_config.id == 7:
            return torch.ones((1), dtype=torch.bfloat16), torch.ones(
                (1), dtype=torch.int64
            )
        else:
            return torch.ones((1), dtype=torch.bfloat16), torch.ones(
                (1), dtype=torch.int64
            )
